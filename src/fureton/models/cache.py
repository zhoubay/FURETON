"""Portable embedding caches: numeric arrays, Unicode IDs and explicit metadata."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from fureton.data.artifacts import sha256_file, verify_file
from fureton.data.artifacts import install_bytes, json_bytes


@dataclass
class EmbeddingCache:
    accessions: tuple[str, ...]
    embeddings: object
    metadata: dict


def numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Embedding cache operations require the optional NumPy dependency") from exc
    return np


def accession_order_sha256(accessions):
    return hashlib.sha256(("\n".join(accessions) + "\n").encode()).hexdigest()


def _arrays(accessions, embeddings):
    np = numpy()
    ids = tuple(accessions)
    if not ids or any(not isinstance(a, str) or not a or any(c.isspace() for c in a) for a in ids):
        raise ValueError("Cache accessions must be nonempty strings without whitespace")
    if len(ids) != len(set(ids)):
        raise ValueError("Cache accessions contain duplicates")
    matrix = np.asarray(embeddings)
    if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] == 0 or matrix.dtype.kind != "f":
        raise ValueError("Embedding matrix must be floating, two-dimensional and aligned with accessions")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains nonfinite values")
    if not np.isfinite(matrix.astype(np.float32, copy=False)).all():
        raise ValueError("Embeddings are not finite in the evaluation float32 dtype")
    if np.any(np.all(matrix == 0, axis=1)):
        raise ValueError("Zero embedding vectors cannot define cosine similarity")
    matrix = np.ascontiguousarray(matrix)
    identity = {"accession_count": len(ids), "accessions_sha256": accession_order_sha256(ids),
                "dimension": matrix.shape[1], "dtype": str(matrix.dtype),
                "embedding_array_sha256": hashlib.sha256(memoryview(matrix).cast("B")).hexdigest()}
    return ids, matrix, identity


def contains_machine_path(value):
    return bool(re.search(r"(?:^|[\s\"'=])(?:[A-Za-z]:[\\/]|~[\\/]|file://|/[^/\s])", value) or "\\" in value)


def _portable(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and not contains_machine_path(k) and _portable(v) for k,v in value.items())
    if isinstance(value, list):
        return all(_portable(v) for v in value)
    if isinstance(value, str):
        return not contains_machine_path(value)
    return value is None or isinstance(value, (int, bool)) or isinstance(value, float) and math.isfinite(value)


def write_cache(cache_path, accessions, embeddings, metadata, *, metadata_path=None):
    """Write a new cache and companion JSON without pickle or overwrites.

    Callers set scientific provenance; this function measures array/file
    identities and supplies explicit unknowns for unrecorded historic details.
    ``accessions_sha256`` fingerprints row order, not just set membership.
    """
    np = numpy()
    path = Path(cache_path)
    meta_path = Path(metadata_path) if metadata_path else path.with_suffix(".metadata.json")
    if path == meta_path or path.exists() or path.is_symlink() or meta_path.exists() or meta_path.is_symlink():
        raise ValueError("Cache and metadata require distinct new output files")
    if (not isinstance(metadata, dict) or any(not isinstance(metadata.get(k), str) or not metadata[k] for k in ("method_id", "pooling"))
            or metadata.get("schema_version", "1.0") != "1.0" or not _portable(metadata)):
        raise ValueError("Portable cache metadata require method_id/pooling and no machine paths")
    ids, matrix, identity = _arrays(accessions, embeddings)
    result = {
        "schema_version": "1.0", "model_revision": "unknown", "generation_commit": "unknown",
        "tokenizer": "unknown", "sequence_source": "unknown", "structure_source": None,
        "normalization": "not_asserted; cosine evaluation normalizes rows",
        "array_hash_encoding": "C-contiguous embedding bytes, original dtype; shape and dtype recorded separately",
        "accession_hash_encoding": "UTF-8 accession IDs in matrix row order, each followed by LF",
        **metadata, **identity,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".embedding-", suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, accs=np.asarray(ids, dtype=str), embeddings=matrix,
                                model=np.asarray(result["method_id"]), dim=np.asarray(matrix.shape[1]),
                                pooling=np.asarray(result["pooling"]))
        result.update(cache_file=path.name, cache_sha256=sha256_file(temporary), size_bytes=temporary.stat().st_size)
        # Validate JSON serialization before making either destination visible.
        encoded = json_bytes(result)
        temporary.chmod(0o644)
        os.link(temporary, path)
        linked = True
        install_bytes(meta_path, encoded)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


def load_cache(cache_path, metadata_path=None, expected_method=None):
    """Validate the complete portable cache before exposing numerical arrays."""
    np = numpy()
    path = Path(cache_path)
    meta_path = Path(metadata_path) if metadata_path else path.with_suffix(".metadata.json")
    if path.is_symlink() or meta_path.is_symlink():
        raise ValueError("Cache and metadata must be materialized files, not symlinks")
    metadata = json.loads(meta_path.read_text())
    required = {"schema_version", "method_id", "pooling", "model_revision", "generation_commit", "tokenizer",
                "sequence_source", "structure_source", "normalization", "cache_file", "cache_sha256", "size_bytes",
                "accession_count", "accessions_sha256", "dimension", "dtype", "embedding_array_sha256"}
    if not isinstance(metadata, dict) or not required <= metadata.keys() or metadata["schema_version"] != "1.0" or not _portable(metadata):
        raise ValueError("Invalid or incomplete portable cache metadata")
    if expected_method is not None and metadata["method_id"] != expected_method:
        raise ValueError("Cache method identity differs from the requested registry entry")
    if metadata["cache_file"] != path.name:
        raise ValueError("Cache filename differs from its sidecar")
    verify_file(path, metadata["cache_sha256"], metadata["size_bytes"])
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"accs", "embeddings", "model", "dim", "pooling"}:
            raise ValueError("Portable cache has an unexpected array schema")
        raw_ids = archive["accs"]
        if raw_ids.ndim != 1 or raw_ids.dtype.kind != "U":
            raise ValueError("Portable cache accessions must be a Unicode array without pickle")
        ids, matrix, identity = _arrays(raw_ids.tolist(), archive["embeddings"])
        if any(metadata[k] != v for k,v in identity.items()):
            raise ValueError("Cache array identities differ from the sidecar")
        if str(archive["model"].item()) != metadata["method_id"] or str(archive["pooling"].item()) != metadata["pooling"] or archive["dim"].item() != identity["dimension"]:
            raise ValueError("Cache scalar metadata disagree with the sidecar")
    return EmbeddingCache(ids, matrix, metadata)
