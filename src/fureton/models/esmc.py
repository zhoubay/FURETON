"""The isolated, checkpoint-probed ESMC 300M/600M fixed loader.

Historical provenance checks are pure Python and do not load a model. They
authenticate the recorded structure, not the continued existence of historic
files; portable cache validation must additionally bind the audited file hash.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

FIXED_MODELS = {
    "esmc_300m": {"hidden_size": 960, "num_hidden_layers": 30},
    "esmc_600m": {"hidden_size": 1152, "num_hidden_layers": 36},
}
FIXED_VERSIONS = {"esm": "3.4.1", "torch": "2.11.0+cu126", "transformers": "4.57.6"}
OPTIONAL_ATTENTION = ("xformers", "flash_attn", "transformer_engine")
_REQUIRED = frozenset({
    "schema_version", "model_name", "cache_model", "artifact_kind", "loader_id",
    "tokenizer_class", "special_token_ids", "checkpoint_files", "checkpoint_sha256",
    "checkpoint_fingerprint", "data_files", "sequence_map_sha256", "accessions_sha256",
    "accession_count", "code_files", "esm_version", "torch_version", "transformers_version",
    "compute_dtype", "storage_dtype", "attention_backend", "max_length", "truncation_side",
    "pooling", "special_token_policy", "fingerprint",
})


def canonical_digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_model(model_name):
    normalized = str(model_name).lower().replace("-", "").replace("_", "")
    for key in FIXED_MODELS:
        if key.replace("_", "") == normalized:
            return key
    raise ValueError("Only the fixed esmc_300m and esmc_600m models are supported")


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _fixed_policy(provenance, model_name=None, *, artifact_kind=None, original=True):
    required = _REQUIRED if original else _REQUIRED - {"fingerprint"}
    if not isinstance(provenance, dict) or not required <= provenance.keys():
        missing = sorted(required - provenance.keys()) if isinstance(provenance, dict) else sorted(required)
        raise ValueError(f"Missing ESMC fixed provenance fields: {missing}")
    if type(provenance["schema_version"]) is not int or provenance["schema_version"] != 1:
        raise ValueError("Unsupported ESMC provenance schema")
    key = resolve_model(provenance["model_name"])
    if model_name is not None and key != resolve_model(model_name):
        raise ValueError("ESMC model identity mismatch")
    if provenance["model_name"] != key:
        raise ValueError("ESMC provenance must use the canonical model name")
    expected = {
        "loader_id": "esm.models.esmc.EsmcModel", "esm_version": FIXED_VERSIONS["esm"],
        "torch_version": FIXED_VERSIONS["torch"], "transformers_version": FIXED_VERSIONS["transformers"],
        "compute_dtype": "float32", "storage_dtype": "float32", "attention_backend": "sdpa",
        "max_length": 1024, "pooling": "mean", "truncation_side": "right",
        "special_token_policy": "all_nonpadding_tokens_including_bos_eos",
        "tokenizer_class": "esm.models.esmc.tokenizer.EsmcTokenizer",
        "special_token_ids": {"bos": 0, "cls": 0, "eos": 2, "mask": 32, "pad": 1},
    }
    for field, value in expected.items():
        if provenance[field] != value:
            raise ValueError(f"ESMC fixed policy mismatch: {field}")
    kind = provenance["artifact_kind"]
    if kind not in {"backbone", "projected"} or (artifact_kind is not None and kind != artifact_kind):
        raise ValueError("Unexpected ESMC artifact kind")
    if kind == "backbone" and provenance["cache_model"] != key:
        raise ValueError("ESMC backbone cache model mismatch")
    if not isinstance(provenance["accession_count"], int) or isinstance(provenance["accession_count"], bool) or provenance["accession_count"] <= 0:
        raise ValueError("Invalid ESMC accession count")
    for field in ("checkpoint_sha256", "checkpoint_fingerprint", "sequence_map_sha256", "accessions_sha256") + (("fingerprint",) if original else ()):
        if not _is_sha(provenance[field]):
            raise ValueError(f"Invalid ESMC SHA-256: {field}")
    for group in ("checkpoint_files", "data_files", "code_files"):
        records = provenance[group]
        if not isinstance(records, list) or not records:
            raise ValueError(f"ESMC {group} must contain file identities")
        names = []
        for record in records:
            if (not isinstance(record, dict) or not isinstance(record.get("name"), str) or not record["name"]
                    or not _is_sha(record.get("sha256")) or isinstance(record.get("size"), bool)
                    or not isinstance(record.get("size"), int) or record["size"] < 0):
                raise ValueError(f"Invalid ESMC file identity in {group}")
            names.append(record["name"])
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate ESMC file identity in {group}")
    checkpoint_digest = canonical_digest(provenance["checkpoint_files"])
    if provenance["checkpoint_sha256"] != checkpoint_digest or provenance["checkpoint_fingerprint"] != checkpoint_digest:
        raise ValueError("ESMC checkpoint file fingerprint mismatch")
    if kind == "projected":
        head = provenance.get("head_checkpoint")
        if not _is_sha(provenance.get("parent_backbone_fingerprint")) or not isinstance(head, dict) or not _is_sha(head.get("sha256")):
            raise ValueError("Projected ESMC cache lacks parent/head identity")
    return key, kind, checkpoint_digest


def validate_fixed_provenance(provenance, model_name=None, *, artifact_kind=None):
    """Check unchanged original metadata; no external files, arrays or model run."""
    key, kind, checkpoint_digest = _fixed_policy(provenance, model_name, artifact_kind=artifact_kind)
    if provenance["fingerprint"] != canonical_digest({k: v for k, v in provenance.items() if k != "fingerprint"}):
        raise ValueError("ESMC provenance fingerprint mismatch")
    return {
        "pass": True, "model_name": key, "artifact_kind": kind,
        "fingerprint": provenance["fingerprint"], "checkpoint_fingerprint": checkpoint_digest,
        "accession_count": provenance["accession_count"], "runtime_executed": False,
        "scope": "Recorded fixed provenance integrity and policy; external files and NPZ arrays are separate checks",
    }


def validate_registered_cache(root, cache_path, metadata_path=None, *, model_name=None):
    """Bind a portable fixed backbone cache to repository registrations.

    Original metadata fingerprints identify the source, not this portable copy.
    This verifies stored bytes and policy; it performs no runtime/checkpoint probe.
    """
    from .cache import load_cache
    from .registry import load_registry
    from fureton.data.artifacts import sha256_file, verify_file
    from fureton.paths import project_root, repository_path

    root = project_root(root)
    cache_file = repository_path(root, cache_path)
    methods = [m for m in load_registry(root)["methods"] if m.get("cache_path") == cache_path]
    if len(methods) != 1:
        raise ValueError("Cache must match exactly one registered method")
    method = methods[0]
    if method["family"] != "esmc" or method.get("supervision") != "zero_shot_or_control":
        raise ValueError("Only registered fixed ESMC backbone caches are supported")
    key = resolve_model(method["model_name"])
    if method["model_name"] != key or model_name is not None and resolve_model(model_name) != key:
        raise ValueError("ESMC registry model identity mismatch")
    expected_metadata = method.get("cache_metadata_path")
    if metadata_path is not None and metadata_path != expected_metadata:
        raise ValueError("Metadata path differs from the registry binding")
    metadata_file = repository_path(root, expected_metadata)
    manifest = json.loads(repository_path(root, "MANIFEST.json").read_text())
    bindings, registered = {}, {}
    for name, path in ((cache_path, cache_file), (expected_metadata, metadata_file)):
        entries = [entry for entry in manifest["artifacts"] if entry.get("path") == name]
        if len(entries) != 1 or entries[0].get("availability") != "local":
            raise ValueError("Cache and metadata must be uniquely registered local artifacts")
        entry = entries[0]
        if not _is_sha(entry.get("sha256")) or type(entry.get("size_bytes")) is not int:
            raise ValueError("Cache and metadata need complete MANIFEST byte identities")
        bindings[name] = verify_file(path, entry["sha256"], entry["size_bytes"])
        registered[name] = entry
    # Bind source lineage before reading the much larger numerical payload.
    metadata = json.loads(metadata_file.read_text())
    cache_entry, sidecar_entry = registered[cache_path], registered[expected_metadata]
    source_digest = metadata.get("source_cache_sha256")
    if (not _is_sha(source_digest) or source_digest != cache_entry.get("source_sha256")
            or source_digest != cache_entry.get("source_identity", {}).get("sha256")):
        raise ValueError("ESMC source cache identity differs from MANIFEST lineage")
    registry_digest = sha256_file(repository_path(root, "configs/methods.json"))
    dependencies = metadata.get("benchmark_inputs")
    if (not isinstance(dependencies, dict) or dependencies.get("configs/methods.json") != registry_digest
            or cache_entry.get("source_identity", {}).get("input_sha256") != dependencies
            or sidecar_entry.get("source_identity", {}).get("input_sha256") != {
                **dependencies, cache_path: cache_entry["sha256"]}):
        raise ValueError("ESMC source dependencies differ from MANIFEST or current registry")
    loaded = load_cache(cache_file, metadata_file, expected_method=method["id"])
    metadata = loaded.metadata
    fixed = metadata["esmc_fixed"]
    portable = fixed["portable_provenance"]
    if "fingerprint" in portable:
        raise ValueError("Portable provenance must not carry an original fingerprint as its own digest")
    digest = canonical_digest(portable)
    if fixed["portable_provenance_sha256"] != digest:
        raise ValueError("Portable ESMC provenance digest mismatch")
    _, _, checkpoint_digest = _fixed_policy(portable, key, artifact_kind="backbone", original=False)
    source_validation = fixed["source_validation"]
    if (source_validation.get("pass") is not True or source_validation.get("model_name") != key
            or source_validation.get("artifact_kind") != "backbone" or not _is_sha(source_validation.get("fingerprint"))
            or source_validation.get("checkpoint_fingerprint") != method.get("checkpoint_fingerprint")
            or checkpoint_digest != method.get("checkpoint_fingerprint")
            or portable["checkpoint_files"] != method.get("checkpoint_files")):
        raise ValueError("ESMC source validation/checkpoint identity differs from the registry")
    if (metadata.get("model_name") != key or metadata["pooling"] != method["pooling"]
            or metadata["pooling"] != "mean"
            or metadata.get("special_token_policy") != method.get("special_token_policy")
            or method.get("special_token_policy") != portable["special_token_policy"]
            or portable["accession_count"] != len(loaded.accessions)
            or source_validation.get("accession_count") != len(loaded.accessions)
            or portable["accessions_sha256"] != canonical_digest(sorted(loaded.accessions))
            or metadata["dtype"] != portable["storage_dtype"]
            or metadata["dimension"] != FIXED_MODELS[key]["hidden_size"]):
        raise ValueError("ESMC cache arrays/readout differ from fixed provenance or registry")
    return {
        "pass": True, "model_name": key, "method_id": method["id"],
        "cache_path": cache_path, "metadata_path": expected_metadata, "manifest_bindings": bindings,
        "source_cache_sha256": source_digest, "registry_sha256": registry_digest,
        "accession_count": len(loaded.accessions), "dimension": metadata["dimension"],
        "portable_provenance_sha256": digest, "checkpoint_fingerprint": checkpoint_digest,
        "source_fingerprint": source_validation["fingerprint"],
        "source_fingerprint_role": "Unchanged original source provenance identity, not the portable copy digest",
        "runtime_executed": False, "checkpoint_loaded": False,
        "scope": "Registered current cache bytes, arrays, portable fixed policy and source identity bindings",
    }


def validate_environment(*, require_cuda=False):
    """Check the fixed runtime without allocating weights or running inference."""
    import esm
    import torch
    import transformers

    actual = {"esm": getattr(esm, "__version__", "unknown"), "torch": str(torch.__version__),
              "transformers": transformers.__version__}
    if sys.version_info[:2] != (3, 12) or actual != FIXED_VERSIONS or torch.version.cuda != "12.6":
        raise RuntimeError(f"Use the isolated Python 3.12 ESMC fixed environment; found {actual}, CUDA {torch.version.cuda}")
    present = [name for name in OPTIONAL_ATTENTION if importlib.util.find_spec(name) is not None]
    if present:
        raise RuntimeError(f"ESMC fixed FP32/SDPA forbids optional attention backends: {present}")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is not available in the fixed ESMC environment")
    return {"pass": True, "versions": actual, "cuda_runtime": "12.6", "optional_attention_backends": [], "models_executed": False}


def checkpoint_probes(model, model_dir):
    """Compare exact first/last-layer loaded values with safetensors slices."""
    import torch
    from safetensors import safe_open

    model_dir = Path(model_dir).resolve()
    last = model.config.num_hidden_layers - 1
    probes = [("embed.weight", "esmc.embed.weight", "esmc.embed_tokens.weight"),
              ("transformer.norm.weight", "esmc.transformer.norm.weight", "esmc.norm.weight")]
    for layer in (0, last):
        prefix, native, published = f"transformer.blocks.{layer}.", f"esmc.transformer.blocks.{layer}.", f"esmc.layers.{layer}."
        probes.extend([
            (prefix + "attn.layernorm_qkv.weight", native + "attn.layernorm_qkv.weight", published + "self_attn.q_proj.weight"),
            (prefix + "ffn.fc1_weight", native + "ffn.fc1_weight", published + "mlp.gate_proj.weight"),
            (prefix + "ffn.fc2_weight", native + "ffn.fc2_weight", published + "mlp.down_proj.weight"),
        ])
    index = model_dir / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    state = model.state_dict()
    checked = []
    for model_key, native_key, published_key in probes:
        candidates = (native_key, published_key)
        shard_name = "model.safetensors"
        if weight_map is not None:
            raw_key = next((key for key in candidates if key in weight_map), None)
            if raw_key is None:
                raise ValueError(f"ESMC checkpoint missing probe {model_key}")
            shard_name = weight_map[raw_key]
        if not isinstance(shard_name, str) or Path(shard_name).name != shard_name:
            raise ValueError("ESMC shard index must reference a local basename")
        shard = (model_dir / shard_name).resolve()
        if not shard.is_relative_to(model_dir) or not shard.is_file():
            raise ValueError("ESMC probe shard is missing or outside the checkpoint directory")
        with safe_open(str(shard), framework="pt", device="cpu") as checkpoint:
            raw_key = next((key for key in candidates if key in checkpoint.keys()), None)
            if raw_key is None:
                raise ValueError(f"ESMC checkpoint missing probe {model_key}")
            source = checkpoint.get_slice(raw_key)
            expected = source[0, :16] if len(source.get_shape()) == 2 else source[:16]
        loaded = state[model_key]
        if loaded.is_meta:
            raise ValueError(f"ESMC uninitialized weight: {model_key}")
        actual = loaded[0, :16] if loaded.ndim == 2 else loaded[:16]
        if not torch.equal(actual.cpu(), expected.to(dtype=actual.dtype)):
            raise ValueError(f"ESMC checkpoint probe mismatch: {model_key}")
        checked.append(model_key)
    return {"pass": True, "probe_count": len(checked), "probe_keys": checked}


def load_esmc(model_name, model_dir, device="cpu"):
    """Load only an explicit local fixed checkpoint; never download weights."""
    key = resolve_model(model_name)
    model_dir = Path(model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError("ESMC requires an existing local checkpoint directory")
    environment = validate_environment(require_cuda=str(device).startswith("cuda"))
    import torch
    from esm.models.esmc import EsmcModel, EsmcTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = EsmcModel.from_pretrained(model_dir, device=torch.device(device), dtype=torch.float32,
                                     attn_implementation="sdpa", local_files_only=True)
    for field, expected in FIXED_MODELS[key].items():
        if getattr(model.config, field) != expected:
            raise ValueError(f"ESMC config mismatch: {field}")
    probes = checkpoint_probes(model, model_dir)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.fureton_validation = {"environment": environment, "checkpoint_probes": probes}
    return model, EsmcTokenizer()
