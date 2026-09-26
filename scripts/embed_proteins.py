#!/usr/bin/env python3
"""Preview local protein embedding; only --execute loads models and writes caches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.models.adapters import FAMILIES, adapter_spec, load_adapter
from fureton.models.pooling import MODES, pooling_identity
from fureton.paths import project_root, repository_path


def _input(root, value):
    value = Path(value).expanduser()
    return value.resolve() if value.is_absolute() else repository_path(root, value.as_posix())


def _identity(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("An embedding input changed while hashing")
    return {"sha256": digest.hexdigest(), "size_bytes": before.st_size}


def _mapping_sha256(mapping, accessions):
    digest = hashlib.sha256()
    for accession in accessions:
        for value in (accession, mapping[accession]):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--family", required=True, choices=FAMILIES)
    result.add_argument("--model", required=True)
    result.add_argument("--model-dir", required=True, help="Explicit local model/checkpoint directory")
    result.add_argument("--checkpoint", help="Explicit contrastive checkpoint for ProtST/ProTrek/ProteinDT")
    result.add_argument("--checkout", help="Explicit external ProTrek or ProtST source checkout")
    result.add_argument("--backbone-dir", help="Explicit native backbone/tokenizer directory")
    result.add_argument("--method-id", help="Cache method identity; pooling/length variants receive a suffix")
    result.add_argument("--model-revision", default="unknown", help="Explicit verified revision, otherwise unknown")
    result.add_argument("--generation-commit", default="unknown", help="Explicit source commit, otherwise unknown")
    result.add_argument("--pooling", choices=(*MODES, "cls_projection_l2", "residue_mean_projection", "pooler_projection"))
    result.add_argument("--max-length", type=int)
    result.add_argument("--dtype", choices=("float16", "float32"))
    result.add_argument("--device", default="cpu")
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--fasta", default="data/inputs/full_pool.fasta")
    result.add_argument("--accessions", default="data/inputs/full_filtered_accessions.txt")
    result.add_argument("--three-di", help="SaProt accession-to-3Di JSON input")
    result.add_argument("--output", default="local/embeddings/proteins.npz", help="New NPZ under local/; a metadata sidecar is required")
    result.add_argument("--project-root", type=Path)
    result.add_argument("--execute", action="store_true")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        root = project_root(args.project_root)
        spec = adapter_spec(args.family, args.model, pooling=args.pooling, max_length=args.max_length)
        if args.batch_size < 1:
            raise ValueError("batch-size must be positive")
        output = repository_path(root, args.output)
        if not args.output.startswith("local/") or output.suffix != ".npz" or output.exists() or output.with_suffix(".metadata.json").exists():
            raise ValueError("Choose a new .npz cache and metadata sidecar under local/")
        if args.family == "saprot" and not args.three_di:
            raise ValueError("SaProt requires an explicit --three-di input")
        if args.family != "saprot" and args.three_di:
            raise ValueError("Only SaProt consumes --three-di")
        method = args.method_id or spec["model_name"]
        if args.family in {"esm2", "esmc", "saprot"}:
            method = pooling_identity(method, spec["pooling"])
            if spec["max_length"] != 1024:
                method += f"_max{spec['max_length']}"
        if not args.execute:
            print(json.dumps({"action": "preview", "will_execute": False, "will_write": False,
                              "method_id": method, "adapter": spec, "output": args.output,
                              "batch_size": args.batch_size, "device": args.device,
                              "requires_explicit_execute": True}, indent=2))
            return 0
        from fureton.data.corpus import iter_fasta
        from fureton.models.cache import write_cache
        import numpy as np

        fasta = _input(root, args.fasta)
        accession_file = _input(root, args.accessions)
        accessions = [line.strip() for line in accession_file.read_text().splitlines() if line.strip()]
        if not accessions or len(accessions) != len(set(accessions)) or any(any(c.isspace() for c in a) for a in accessions):
            raise ValueError("Requested accessions must be nonempty unique identifiers")
        accessions.sort()
        wanted = set(accessions)
        sequences = {}
        for record in iter_fasta(fasta):
            if record.accession in wanted:
                if record.accession in sequences:
                    raise ValueError("Duplicate requested accession in FASTA")
                sequences[record.accession] = record.sequence
        if set(sequences) != wanted:
            raise ValueError(f"FASTA is missing {len(wanted - sequences.keys())} requested proteins")
        structural = None
        inputs = {"fasta": _identity(fasta), "accessions": _identity(accession_file)}
        if args.three_di:
            three_di = _input(root, args.three_di)
            structural = json.loads(three_di.read_text())
            if not isinstance(structural, dict) or not wanted <= structural.keys():
                raise ValueError("3Di map is missing requested accessions")
            from fureton.models.adapters import interleave_saprot
            interleave_saprot([sequences[a] for a in accessions], [structural[a] for a in accessions])
            inputs["foldseek_3di"] = _identity(three_di)
        kwargs = {key: _input(root, value) if value else None for key, value in {
            "model_dir": args.model_dir, "checkpoint": args.checkpoint, "checkout": args.checkout,
            "backbone_dir": args.backbone_dir}.items()}
        adapter = load_adapter(args.family, args.model, **kwargs, device=args.device, pooling=args.pooling,
                               max_length=args.max_length, dtype=args.dtype)
        resources = {label: _identity(path) for label, path in sorted(adapter.source_files.items())}
        if not resources:
            raise ValueError("Model adapter did not record any source weight/config files")
        batches = []
        for offset in range(0, len(accessions), args.batch_size):
            batch = accessions[offset:offset + args.batch_size]
            vectors = adapter.embed_batch([sequences[a] for a in batch],
                                          three_di=[structural[a] for a in batch] if structural is not None else None)
            batches.append(vectors.numpy())
        matrix = np.concatenate(batches, axis=0)
        source_root = Path(__file__).resolve().parents[1]
        code_resources = {name: _identity(source_root / name) for name in (
            "src/fureton/models/adapters.py", "src/fureton/models/pooling.py",
            "src/fureton/models/esmc.py", "scripts/embed_proteins.py")}
        metadata = {**adapter.metadata, "method_id": method, "model_revision": args.model_revision,
                    "generation_commit": args.generation_commit, "inputs": inputs, "model_resources": resources,
                    "code_resources": code_resources,
                    "sequence_source": {"fasta": inputs["fasta"], "accessions": inputs["accessions"],
                                        "sequence_map_sha256": _mapping_sha256(sequences, accessions)},
                    "structure_source": ({"kind": "foldseek_3di", **inputs["foldseek_3di"],
                                          "token_map_sha256": _mapping_sha256(structural, accessions)}
                                         if structural is not None else None),
                    "input_map_hash_encoding": "Sorted accessions; each accession and value is UTF-8, prefixed by its 8-byte big-endian length",
                    "new_inference": True, "historical_cache_reproduction_claimed": False}
        output.parent.mkdir(parents=True, exist_ok=True)
        report = write_cache(output, accessions, matrix, metadata)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
