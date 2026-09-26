#!/usr/bin/env python3
"""Preview or project a complete frozen cache with a registered adaptation head."""
import argparse
import json
import pickle
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.data.artifacts import sha256_file, verify_file
from fureton.paths import project_root, repository_path
from fureton.text.descriptions import local_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--method", required=True, help="Registered adapted method ID")
    parser.add_argument("--config", default="configs/training.json", help="Training recipe matching the projection checkpoint")
    parser.add_argument("--checkpoint", help="Local projection checkpoint override; defaults to the registered head")
    parser.add_argument("--checkpoint-metadata", help="Companion checkpoint metadata override")
    parser.add_argument("--backbone-cache", help="Complete local backbone cache override")
    parser.add_argument("--backbone-metadata", help="Companion backbone metadata override")
    parser.add_argument("--output", required=True, help="New .npz under local/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = local_output(root, args.output)
        if output.suffix != ".npz" or args.batch_size < 1:
            raise ValueError("Projection requires a .npz destination and positive batch size")
        local_output(root, output.with_suffix(".metadata.json").relative_to(root).as_posix())
        from fureton.train.registry import get_training_recipe
        recipe = get_training_recipe(root, args.method, config_name=args.config)
        if args.checkpoint_metadata and not args.checkpoint or args.backbone_metadata and not args.backbone_cache:
            raise ValueError("A metadata override requires its corresponding checkpoint or backbone cache override")
        for name in (args.checkpoint, args.checkpoint_metadata, args.backbone_cache, args.backbone_metadata):
            if name is not None and (Path(name).is_absolute() or not Path(name).parts or Path(name).parts[0] != "local"):
                raise ValueError("Projection overrides must be under local/")
        checkpoint_name = args.checkpoint or recipe["method"]["checkpoint_path"]
        metadata_name = args.checkpoint_metadata or (str(Path(checkpoint_name).with_suffix(".metadata.json")) if args.checkpoint else recipe["checkpoint_metadata_path"])
        checkpoint_path = repository_path(root, checkpoint_name)
        metadata_path = repository_path(root, metadata_name)
        if not args.execute:
            print(json.dumps({"action": "preview", "method": recipe["method"]["id"],
                              "backbone": recipe["backbone"]["id"], "checkpoint": checkpoint_name,
                              "output": args.output, "batch_size": args.batch_size, "device": args.device,
                              "will_read_payloads": False, "will_project": False, "will_write": False}, indent=2))
            return 0
        from fureton.models.cache import write_cache
        from fureton.train.checkpoints import INPUT_HASHES, load_checkpoint
        from fureton.train.data import load_backbone_inputs
        from fureton.train.runner import _device, _restore_model, project_features
        data = load_backbone_inputs(root, recipe["method"]["id"], config_name=args.config, backbone_cache=args.backbone_cache,
                                    backbone_metadata=args.backbone_metadata)
        manifest = json.loads((root / "MANIFEST.json").read_text())
        entries = {entry["path"]: entry for entry in manifest["artifacts"]}
        for name, path in ((checkpoint_name, checkpoint_path), (metadata_name, metadata_path)):
            if args.checkpoint is None:
                entry = entries.get(name)
                if entry is None or entry.get("availability") != "local":
                    raise ValueError("Registered projection checkpoint is unavailable")
                verify_file(path, entry["sha256"], entry["size_bytes"])
        head_identity = {"checkpoint_sha256": sha256_file(checkpoint_path), "metadata_sha256": sha256_file(metadata_path)}
        expected = {key: data["identities"][key] for key in INPUT_HASHES}
        payload = load_checkpoint(checkpoint_path, metadata_path=metadata_path,
                                  expected_method=recipe["method"]["id"], expected_backbone=recipe["backbone"]["id"],
                                  expected_inputs=expected)
        if payload["metadata"].get("training_config_sha256") != recipe["config_sha256"]:
            raise ValueError("Projection checkpoint differs from the declared training configuration")
        recorded_config = payload["metadata"]["input_hashes"].get("training_config_sha256")
        if recorded_config is not None and recorded_config != recipe["config_sha256"]:
            raise ValueError("Checkpoint input binding differs from the training configuration")
        registry_identity = data["identities"]["method_registry_sha256"]
        recorded_registries = (payload["metadata"]["input_hashes"].get("method_registry_sha256"),
                               payload["metadata"].get("source_registry_sha256"))
        if any(value is not None and value != registry_identity for value in recorded_registries):
            raise ValueError("Projection checkpoint differs from the current method registry")
        device = _device(args.device)
        model = _restore_model(payload, device)
        ids, matrix = project_features(model, data["cache"], batch_size=args.batch_size, device=device)
        data["verify_inputs"]()
        if head_identity != {"checkpoint_sha256": sha256_file(checkpoint_path), "metadata_sha256": sha256_file(metadata_path)}:
            raise ValueError("Projection checkpoint changed during execution")
        method = recipe["method"]
        backbone_name = args.backbone_cache or recipe["backbone"]["cache_path"]
        backbone_metadata_name = (args.backbone_metadata or str(Path(backbone_name).with_suffix(".metadata.json"))) if args.backbone_cache else recipe["backbone"]["cache_metadata_path"]
        bindings = {backbone_name: data["identities"]["backbone_cache_sha256"],
                    backbone_metadata_name: sha256_file(repository_path(root, backbone_metadata_name)),
                    checkpoint_name: head_identity["checkpoint_sha256"], metadata_name: head_identity["metadata_sha256"],
                    "configs/methods.json": data["identities"]["method_registry_sha256"],
                    args.config: data["identities"]["training_config_sha256"],
                    recipe["inputs"]["benchmark"]: data["identities"]["benchmark_sha256"],
                    recipe["inputs"]["split"]: data["identities"]["split_sha256"]}
        metadata = {"method_id": method["id"], "pooling": method["pooling"],
                    "special_token_policy": method.get("special_token_policy"),
                    "normalization": "L2_normalized_projection", "backbone_id": recipe["backbone"]["id"],
                    "head_checkpoint_path": checkpoint_name, "head_checkpoint_sha256": head_identity["checkpoint_sha256"],
                    "head_checkpoint_metadata_path": metadata_name,
                    "head_checkpoint_metadata_sha256": head_identity["metadata_sha256"],
                    "backbone_cache_path": backbone_name, "backbone_cache_metadata_path": backbone_metadata_name,
                    "backbone_cache_sha256": data["identities"]["backbone_cache_sha256"],
                    "backbone_accessions_sha256": data["identities"]["backbone_accessions_sha256"],
                    "backbone_pooling": recipe["backbone"]["pooling"], "benchmark_inputs": bindings,
                    "training_config_path": args.config, "training_config_sha256": data["identities"]["training_config_sha256"],
                    "projection_architecture": payload["metadata"]["architecture"],
                    "projection_training_parameters": payload["metadata"]["training_parameters"],
                    "selected_checkpoint_epoch": payload["epoch"], "input_hashes": data["identities"],
                    "checkpoint_input_hashes": payload["metadata"]["input_hashes"],
                    "source_registry_sha256": data["identities"]["method_registry_sha256"],
                    "new_projection": True, "backbone_model_executed": False,
                    "model_revision": "unknown", "generation_commit": payload["metadata"]["code_commit"]}
        written = write_cache(output, ids, matrix, metadata)
        print(json.dumps({"pass": True, "action": "projected", "method": method["id"], "output": args.output,
                          "accession_count": written["accession_count"], "dimension": written["dimension"],
                          "cache_sha256": written["cache_sha256"]}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, pickle.UnpicklingError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
