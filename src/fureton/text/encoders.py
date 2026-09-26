"""Local-only sentence-transformer encoding with explicit paper recipes."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

from fureton.data.artifacts import sha256_file
from fureton.models.cache import numpy
from fureton.paths import repository_path
from .descriptions import audit_descriptions, descriptions_sha256, source_identity, verify_source_identity


def load_text_encoder_recipes(root):
    path = repository_path(Path(root), "configs/text_encoders.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != "1.0" or not isinstance(document.get("encoders"), list):
        raise ValueError("Invalid text encoder recipe schema")
    recipes = {}
    for recipe in document["encoders"]:
        _validate_recipe(recipe)
        if recipe["id"] in recipes:
            raise ValueError("Duplicate text encoder recipe")
        recipes[recipe["id"]] = recipe
    return recipes


def _validate_recipe(recipe):
    for key in ("id", "model_id", "pooling", "special_token_policy", "tokenizer"):
        if not isinstance(recipe.get(key), str) or not recipe[key]:
            raise ValueError(f"Text encoder recipe requires {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", recipe.get("paper_declared_revision", "")):
        raise ValueError("Text encoder recipe must pin the paper model revision")
    for key in ("dimension", "max_seq_length"):
        if type(recipe.get(key)) is not int or recipe[key] <= 0:
            raise ValueError(f"Text encoder recipe requires positive {key}")
    if recipe.get("normalize_embeddings") is not True or recipe.get("score") != "cosine" or recipe.get("prompt") is not None:
        raise ValueError("Text recipes require normalized cosine embeddings without a prompt override")


def inspect_local_encoder(model_dir, recipe):
    """Record local configuration identities without asserting weight provenance.

    Hugging Face download metadata record a source revision, not a historical
    embedding run and not verification of the current weight file bytes.
    Missing metadata are explicit unknowns; conflicting recorded revisions fail.
    """
    _validate_recipe(recipe)
    directory = Path(model_dir)
    if not directory.is_dir():
        raise ValueError("--model-dir must name an existing local model directory")
    metadata_dir = directory / ".cache" / "huggingface" / "download"
    revisions = set()
    download_records = {}
    if metadata_dir.is_dir():
        for path in metadata_dir.rglob("*.metadata"):
            if path.is_symlink():
                continue
            identity = source_identity(path)
            with path.open(encoding="utf-8") as stream:
                commit = stream.readline().strip()
            verify_source_identity(path, identity)
            download_records[path.relative_to(metadata_dir).as_posix()] = identity["sha256"]
            if re.fullmatch(r"[0-9a-f]{40}", commit):
                revisions.add(commit)
    if revisions and revisions != {recipe["paper_declared_revision"]}:
        raise ValueError("Local download metadata disagree with the pinned text encoder revision")
    config_files, config_identities = {}, {}
    for name in ("config.json", "modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
                 "tokenizer_config.json", "1_Pooling/config.json"):
        path = directory / name
        if path.is_file():
            config_identities[name] = source_identity(path)
            config_files[name] = config_identities[name]["sha256"]
    if not config_files:
        raise ValueError("Local text model lacks readable configuration files")
    pooling_path = directory / "1_Pooling/config.json"
    modules_path = directory / "modules.json"
    modules = json.loads(modules_path.read_text(encoding="utf-8")) if modules_path.is_file() else []
    if not isinstance(modules, list) or not all(isinstance(module, dict) for module in modules):
        raise ValueError("Invalid sentence-transformer modules configuration")
    if recipe["pooling"] == "mean":
        pooling_modules = [module for module in modules if module.get("type", "").endswith(".Pooling")]
        if len(pooling_modules) != 1 or pooling_modules[0].get("path") != "1_Pooling":
            raise ValueError("Mean-pooling recipe requires the active modules to use 1_Pooling")
        if not pooling_path.is_file():
            raise ValueError("Mean-pooling text recipe requires a local Pooling configuration")
        pooling = json.loads(pooling_path.read_text(encoding="utf-8"))
        if (pooling.get("pooling_mode_mean_tokens") is not True
                or pooling.get("word_embedding_dimension") != recipe["dimension"]
                or pooling.get("include_prompt", True) is not True
                or any(value is True for key, value in pooling.items()
                       if key.startswith("pooling_mode_") and key != "pooling_mode_mean_tokens")):
            raise ValueError("Local pooling configuration differs from the text encoder recipe")
    elif recipe["pooling"] == "token_compression_masked_mean_projection":
        if not any("JasperTransformer" in module.get("type", "") for module in modules):
            raise ValueError("Jasper recipe requires the native JasperTransformer module")
    length_path = directory / "sentence_bert_config.json"
    if length_path.is_file():
        length = json.loads(length_path.read_text(encoding="utf-8")).get("max_seq_length")
        if length is not None and length != recipe["max_seq_length"]:
            raise ValueError("Local maximum sequence length differs from the text encoder recipe")
    for name, identity in config_identities.items():
        verify_source_identity(directory / name, identity)
    return {"local_download_revision": next(iter(revisions)) if revisions else "unknown",
            "local_download_revision_evidence": "current_download_metadata_only; not weight-byte verification or historical cache execution",
            "local_config_sha256": config_files, "local_download_record_sha256": download_records}


def encode_descriptions(descriptions, recipe, *, model_dir, batch_size=64, device="cpu", model_factory=None):
    """Return sorted accessions, float32 normalized vectors and portable metadata.

    This consumes descriptions only, never GO labels. ``model_factory`` enables
    CPU-only fixture tests without importing model libraries or accessing a hub.
    The caller supplies canonical ``method_id`` when writing the cache.
    """
    _validate_recipe(recipe)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    audit = audit_descriptions(descriptions)
    if not descriptions or not audit["complete"]:
        raise ValueError("Encoding requires a nonempty set of nonempty descriptions")
    evidence = inspect_local_encoder(model_dir, recipe)
    tracked_sources = {Path(model_dir) / name: source_identity(Path(model_dir) / name)
                       for name in evidence["local_config_sha256"]}
    for name, digest in evidence["local_config_sha256"].items():
        if tracked_sources[Path(model_dir) / name]["sha256"] != digest:
            raise ValueError("Local text model configuration changed before model loading")

    def verify_model_sources():
        for path, identity in tracked_sources.items():
            verify_source_identity(path, identity)
        if inspect_local_encoder(model_dir, recipe) != evidence:
            raise ValueError("Local text model configuration changed during encoding or model loading")
    if model_factory is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Local text encoding requires the optional sentence-transformers environment") from exc
        model_factory = SentenceTransformer
    model = model_factory(str(Path(model_dir)), device=device, local_files_only=True,
                          trust_remote_code=recipe.get("trust_remote_code", False),
                          revision=recipe["paper_declared_revision"])
    verify_model_sources()
    # Both primary and sensitivity lengths come from their separate recipes.
    model.max_seq_length = recipe["max_seq_length"]
    if getattr(model, "default_prompt_name", None) is not None:
        raise ValueError("Text model must not inject an unrecorded default prompt")
    accessions = tuple(sorted(descriptions))
    vectors = model.encode([descriptions[acc] for acc in accessions], batch_size=batch_size,
                           show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    verify_model_sources()
    np = numpy()
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(accessions), recipe["dimension"]) or not np.isfinite(matrix).all():
        raise ValueError("Text encoder returned an invalid shape or nonfinite vectors")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("Text encoder returned invalid cosine vectors")
    if not np.allclose(norms, 1, rtol=1e-4, atol=1e-5):
        raise ValueError("Text encoder did not honor normalize_embeddings=True")
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    versions = {}
    for dependency in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[dependency] = importlib.metadata.version(dependency)
        except importlib.metadata.PackageNotFoundError:
            versions[dependency] = "not_installed"
    metadata = {"encoder_id": recipe["id"], "upstream_model_id": recipe["model_id"],
                "model_revision": "unknown", "paper_declared_revision": recipe["paper_declared_revision"],
                "requested_revision": recipe["paper_declared_revision"],
                "model_revision_evidence": "full local weight identity not verified; download evidence recorded separately",
                "historical_cache_execution_revision": "unknown",
                "pooling": recipe["pooling"], "special_token_policy": recipe["special_token_policy"],
                "tokenizer": recipe["tokenizer"], "max_seq_length": recipe["max_seq_length"],
                "length_unit": recipe.get("length_unit", "model_tokens"),
                "normalization": "L2 normalized float32; cosine retrieval",
                "text_source_sha256": descriptions_sha256(descriptions),
                "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "local_files_only": True, "batch_size": batch_size, "dependency_versions": versions, **evidence}
    return accessions, matrix, metadata
