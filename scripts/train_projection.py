#!/usr/bin/env python3
"""Preview or train a validation-selected projection over a frozen backbone cache."""
import argparse
import json
import pickle
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.paths import project_root, repository_path
from fureton.text.descriptions import local_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--method", required=True, help="One of the eight registered adapted method IDs")
    parser.add_argument("--config", default="configs/training.json", help="Official recipe or explicit local custom experiment configuration")
    parser.add_argument("--output-dir", required=True, help="New output directory under local/")
    parser.add_argument("--backbone-cache", help="Complete portable backbone cache override under local/")
    parser.add_argument("--backbone-metadata", help="Metadata sidecar for an explicit backbone cache override")
    parser.add_argument("--resume", help="Complete epoch checkpoint under local/; continuation writes a new output directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = local_output(root, args.output_dir)
        from fureton.train.registry import get_training_recipe
        recipe = get_training_recipe(root, args.method, config_name=args.config)
        if args.backbone_metadata and not args.backbone_cache:
            raise ValueError("--backbone-metadata requires --backbone-cache")
        for name in (args.backbone_cache, args.backbone_metadata, args.resume):
            if name is not None and (Path(name).is_absolute() or not Path(name).parts or Path(name).parts[0] != "local"):
                raise ValueError("Training overrides and resume checkpoints must be under local/")
        resume = repository_path(root, args.resume) if args.resume else None
        if not args.execute:
            print(json.dumps({"action": "preview", "method": recipe["method"]["id"],
                              "backbone": recipe["backbone"]["id"], "training_protocol": recipe["protocol"],
                              "training": recipe["training"], "device": args.device, "output_dir": args.output_dir,
                              "resume": args.resume, "will_read_payloads": False, "will_train": False,
                              "will_write": False, "selection": "validation ALL-MAP after each epoch; final selected head tested once"}, indent=2))
            return 0
        from fureton.train.data import load_training_inputs
        from fureton.train.runner import train_on_data
        data = load_training_inputs(root, recipe["method"]["id"], config_name=args.config,
                                    backbone_cache=args.backbone_cache, backbone_metadata=args.backbone_metadata,
                                    progress=lambda message: print(message, file=sys.stderr, flush=True))
        report = train_on_data(**data, output_dir=output, device=args.device, resume=resume,
                               progress=lambda message: print(message, file=sys.stderr, flush=True))
        print(json.dumps({"pass": True, "output_dir": args.output_dir, **report}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, pickle.UnpicklingError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
