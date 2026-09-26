"""Verify projection lineage for cached evaluation without importing PyTorch."""
import json
from pathlib import Path

from fureton.data.artifacts import sha256_file, verify_file
from fureton.paths import project_root, repository_path
from .registry import get_training_recipe


def validate_projected_cache(root, method, metadata, entries):
    """Bind projected vectors to a verified head and its exact frozen inputs.

    This checks byte identities and sidecar declarations. Loading the projection
    checkpoint validates its tensors before training or projection.
    """
    root = project_root(root)
    config_name = metadata.get("training_config_path", "configs/training.json")
    recipe = get_training_recipe(root, method["id"], config_name)
    base = recipe["backbone"]
    if metadata.get("method_id") != method["id"] or metadata.get("backbone_id") != base["id"]:
        raise ValueError("Projected cache has the wrong adapted/backbone method identity")
    if metadata.get("source_registry_sha256") != sha256_file(root / "configs/methods.json"):
        raise ValueError("Projected cache differs from the current method registry")
    if metadata.get("training_config_sha256") != recipe["config_sha256"]:
        raise ValueError("Projected cache differs from its declared training configuration")
    names = {field: metadata.get(field) for field in (
        "backbone_cache_path", "backbone_cache_metadata_path", "head_checkpoint_path", "head_checkpoint_metadata_path")}
    if names["head_checkpoint_path"] == method["checkpoint_path"] and names["head_checkpoint_metadata_path"] is None:
        names["head_checkpoint_metadata_path"] = recipe["checkpoint_metadata_path"]
    bindings = {}
    for field, name in names.items():
        path = repository_path(root, name)
        entry = entries.get(name)
        if entry is not None:
            if entry.get("availability") != "local":
                raise ValueError(f"Projected cache dependency is unavailable: {name}")
            bindings[name] = verify_file(path, entry["sha256"], entry["size_bytes"])
        else:
            if Path(name).parts[0] != "local":
                raise ValueError(f"Unregistered projection dependency: {name}")
            bindings[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    for key, canonical in (("backbone_cache_path", base["cache_path"]),
                            ("backbone_cache_metadata_path", base["cache_metadata_path"]),
                            ("head_checkpoint_path", method["checkpoint_path"]),
                            ("head_checkpoint_metadata_path", recipe["checkpoint_metadata_path"])):
        if not names[key].startswith("local/") and names[key] != canonical:
            raise ValueError("Projection dependency belongs to a different registered method")
    base_meta = json.loads(repository_path(root, names["backbone_cache_metadata_path"]).read_text())
    head_meta = json.loads(repository_path(root, names["head_checkpoint_metadata_path"]).read_text())
    base_identity = bindings[names["backbone_cache_path"]]
    head_identity = bindings[names["head_checkpoint_path"]]
    if (base_meta.get("method_id") != base["id"]
            or base_meta.get("cache_sha256") != base_identity["sha256"]
            or base_meta.get("size_bytes") != base_identity["size_bytes"]
            or base_meta.get("cache_file") != Path(names["backbone_cache_path"]).name
            or base_meta.get("dimension") != base["embedding_dimension"]
            or base_meta.get("pooling") != base["pooling"]
            or base_meta.get("special_token_policy") != base["special_token_policy"]
            or metadata.get("backbone_pooling") != base["pooling"]
            or metadata.get("backbone_cache_sha256") != base_identity["sha256"]
            or metadata.get("backbone_accessions_sha256") != base_meta.get("accessions_sha256")):
        raise ValueError("Projection lineage differs from its frozen backbone bytes/readout")
    expected_inputs = {"backbone_cache_sha256": base_identity["sha256"],
                       "backbone_accessions_sha256": base_meta["accessions_sha256"]}
    for field in ("benchmark", "split"):
        name = recipe["inputs"][field]
        entry = entries.get(name)
        path = repository_path(root, name)
        if entry is not None:
            if entry.get("availability") != "local":
                raise ValueError("Projection benchmark/split must be materialized")
            identity = verify_file(path, entry["sha256"], entry["size_bytes"])
        else:
            if not name.startswith("local/"):
                raise ValueError("Unregistered projection benchmark/split")
            identity = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        bindings[name] = identity
        expected_inputs[field + "_sha256"] = identity["sha256"]
    if (head_meta.get("method_id") != method["id"] or head_meta.get("backbone_id") != base["id"]
            or head_meta.get("pass") is not True or head_meta.get("artifact_kind") != "projection_checkpoint"
            or head_meta.get("checkpoint_file") != Path(names["head_checkpoint_path"]).name
            or head_meta.get("checkpoint_sha256") != head_identity["sha256"]
            or head_meta.get("size_bytes") != head_identity["size_bytes"]
            or metadata.get("head_checkpoint_sha256") != head_identity["sha256"]
            or any(head_meta.get("input_hashes", {}).get(key) != value for key, value in expected_inputs.items())):
        raise ValueError("Projected cache head differs from its sidecar or frozen input identities")
    if metadata["accessions_sha256"] != base_meta["accessions_sha256"]:
        raise ValueError("Projected cache row identities differ from its frozen backbone")
    return {"pass": True, "method": method["id"], "backbone": base["id"],
            "input_identities": bindings, "checkpoint_inputs": expected_inputs,
            "head_tensors_loaded": False, "backbone_model_loaded": False}
