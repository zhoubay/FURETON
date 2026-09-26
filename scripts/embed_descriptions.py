#!/usr/bin/env python3
"""Encode descriptions using a local model; default is a no-model preview."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.data.artifacts import sha256_file
from fureton.models.cache import write_cache
from fureton.models.registry import get_method
from fureton.paths import project_root, repository_path
from fureton.text.descriptions import (audit_descriptions, input_path, local_output, read_accessions,
                                      read_descriptions, source_identity, verify_source_identity)
from fureton.text.encoders import encode_descriptions, load_text_encoder_recipes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--method", required=True, help="Canonical text method ID in the method registry")
    parser.add_argument("--texts", help="Canonical accession/description JSONL")
    parser.add_argument("--model-dir", help="Existing local sentence-transformer model; no hub download")
    parser.add_argument("--accessions", default="data/inputs/full_filtered_accessions.txt")
    parser.add_argument("--previous", help="Previous canonical descriptions to detect a changed source")
    parser.add_argument("--accept-text-changes", action="store_true")
    parser.add_argument("--output", default="local/text/embeddings.npz")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = local_output(root, args.output)
        if output.suffix != ".npz":
            raise ValueError("Embedding --output must end in .npz")
        local_output(root, output.with_suffix(".metadata.json").relative_to(root).as_posix())
        text_methods_path = repository_path(root, "configs/text_methods.json")
        encoder_registry_path = repository_path(root, "configs/text_encoders.json")
        method_registry_path = repository_path(root, "configs/methods.json")
        identities = {path: source_identity(path) for path in (text_methods_path, encoder_registry_path, method_registry_path)}
        method = get_method(root, args.method)
        if method["family"] != "text":
            raise ValueError("--method must identify a text retrieval method")
        config = json.loads(text_methods_path.read_text(encoding="utf-8"))
        text_methods = config.get("methods", [])
        if isinstance(text_methods, dict):
            binding = text_methods.get(method["id"])
        else:
            binding = next((item for item in text_methods if item.get("id", item.get("method_id")) == method["id"]), None)
        if not binding:
            raise ValueError("Text method lacks a registered encoder recipe")
        recipes = load_text_encoder_recipes(root)
        recipe = recipes[binding["encoder_id"]]
        for source, identity in identities.items():
            verify_source_identity(source, identity)
        if not args.build:
            print(json.dumps({"action": "preview", "method": method["id"], "encoder_id": recipe["id"],
                              "model_id": recipe["model_id"], "paper_declared_revision": recipe["paper_declared_revision"],
                              "max_seq_length": recipe["max_seq_length"], "output": args.output,
                              "will_read_texts": False, "will_load_model": False, "will_write": False,
                              "required_inputs_missing": [name for name in ("texts", "model_dir") if getattr(args, name) is None]}, indent=2))
            return 0
        if not args.texts or not args.model_dir:
            raise ValueError("--build requires --texts and --model-dir")
        texts_path = input_path(root, args.texts)
        expected_path = input_path(root, args.accessions)
        previous_path = input_path(root, args.previous) if args.previous else None
        for path in (texts_path, expected_path, previous_path):
            if path is not None:
                identities[path] = source_identity(path)
        descriptions = read_descriptions(texts_path)
        expected = read_accessions(expected_path)
        previous = read_descriptions(previous_path) if previous_path else None
        audit = audit_descriptions(descriptions, expected, previous)
        if not audit["complete"]:
            raise ValueError("Descriptions do not cover every requested accession with nonempty text")
        if previous is not None and any(audit[key] for key in ("changed", "added", "removed")) and not args.accept_text_changes:
            raise ValueError("Text source changed; pass --accept-text-changes to encode a separate candidate")
        selected = {acc: descriptions[acc] for acc in expected}
        ids, matrix, metadata = encode_descriptions(selected, recipe, model_dir=input_path(root, args.model_dir),
                                                    batch_size=args.batch_size, device=args.device)
        for source, identity in identities.items():
            verify_source_identity(source, identity)
        metadata.update(method_id=method["id"], description_file_sha256=identities[texts_path]["sha256"],
                        expected_accessions_file_sha256=identities[expected_path]["sha256"],
                        encoder_registry_sha256=identities[encoder_registry_path]["sha256"],
                        text_method_registry_sha256=identities[text_methods_path]["sha256"],
                        source_registry_sha256=identities[method_registry_path]["sha256"],
                        source_status="new_local_encoding; historical caches unchanged")
        result = write_cache(output, ids, matrix, metadata)
        print(json.dumps({"action": "encoded_candidate", "method": method["id"], "output": args.output,
                          "accession_count": result["accession_count"], "dimension": result["dimension"],
                          "cache_sha256": result["cache_sha256"]}, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
