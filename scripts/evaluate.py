#!/usr/bin/env python3
"""Evaluate a registered method from local caches/search outputs, without loading models."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.eval.evaluator import evaluate, load_evaluation_labels
from fureton.eval.ranking import build_alignment_scorer, build_embedding_scorer, build_random_scorer
from fureton.data.artifacts import sha256_file, verify_file
from fureton.paths import project_root, repository_path


def _input_identity(root, name, entries, observed=None):
    """Bind measured input bytes to the manifest, or label local overrides."""
    path = repository_path(root, name)
    entry = entries.get(name)
    if entry is not None:
        if entry.get("availability") != "local" or not entry.get("sha256") or not isinstance(entry.get("size_bytes"), int):
            raise ValueError(f"Registered input is not a materialized hashed artifact: {name}")
        if observed is None:
            observed = verify_file(path, entry["sha256"], entry["size_bytes"])
        elif (observed["sha256"], observed["size_bytes"]) != (entry["sha256"], entry["size_bytes"]):
            raise ValueError(f"Read input does not match MANIFEST checksum/size: {name}")
        identity_kind = "registered_snapshot"
    else:
        if Path(name).parts[0] != "local":
            raise ValueError(f"Nonlocal evaluation input is not registered in MANIFEST: {name}")
        if observed is None:
            observed = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        identity_kind = "local_override"
    return {**observed, "manifest_bound": entry is not None, "identity_kind": identity_kind}


def _text_configuration_bindings(root, method, metadata, entries, cache_name, metadata_name, registry_sha256):
    """Require text caches to identify the effective, current readout recipe."""
    for field in ("encoder_id", "upstream_model_id"):
        if metadata.get(field) != method[field]:
            raise ValueError(f"Text cache {field} differs from the effective method")
    # Frozen caches record configured settings, whose historical execution is
    # unknown. Newly encoded caches record actual tokenizer and length settings.
    # Both forms must agree with the recipe without conflating these claims.
    tokenizer = metadata.get("tokenizer")
    if isinstance(tokenizer, dict):
        expected_tokenizer = {"configured_class": method["text_tokenizer"],
                              "configured_max_seq_length": method["text_max_seq_length"]}
        if any(tokenizer.get(key) != value for key, value in expected_tokenizer.items()):
            raise ValueError("Text cache configured tokenizer/length differs from the effective method")
    elif tokenizer != method["text_tokenizer"] or metadata.get("max_seq_length") != method["text_max_seq_length"]:
        raise ValueError("Text cache tokenizer/length differs from the effective method")
    for key in ("max_seq_length", "configured_max_seq_length"):
        if key in metadata and metadata[key] != method["text_max_seq_length"]:
            raise ValueError(f"Text cache {key} differs from the effective method")
    expected = {"source_registry_sha256":registry_sha256,
                "encoder_registry_sha256":method["encoder_registry_sha256"],
                "text_method_registry_sha256":method["text_method_registry_sha256"]}
    config_names = {"source_registry_sha256":"configs/methods.json",
                    "encoder_registry_sha256":"configs/text_encoders.json",
                    "text_method_registry_sha256":"configs/text_methods.json"}
    for field,digest in expected.items():
        if metadata.get(field) != digest:
            raise ValueError(f"Text cache {field} differs from the current configuration")
        for name in (cache_name,metadata_name):
            entry = entries.get(name)
            if entry is not None and entry.get("source_identity",{}).get("input_sha256",{}).get(config_names[field]) != digest:
                raise ValueError(f"Registered text input lacks its current configuration binding: {name}")
    return {config_names[field]:digest for field,digest in expected.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--method", required=True, help="Exact method ID in the 35-configuration registry")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--benchmark", default="data/benchmark/benchmark_final.json")
    parser.add_argument("--emb-cache", help="Override with a repository-relative cache under local/")
    parser.add_argument("--cache-metadata", help="Repository-relative cache metadata sidecar")
    parser.add_argument("--seq-m8", default="data/search/seq_results_all.m8")
    parser.add_argument("--struct-m8", default="data/search/struct_results_all.m8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-per-query", action="store_true")
    parser.add_argument("--output", "--out", dest="output", required=True, help="New JSON file under local/; existing files are never replaced")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = repository_path(root, args.output)
        if Path(args.output).parts[0] != "local":
            raise ValueError("Evaluation output must be under local/; frozen results cannot be overwritten")
        if output.exists():
            raise FileExistsError("Evaluation output already exists; choose a new local/ path")
        # Imports are delayed so --help remains available without optional
        # cache dependencies, and protected outputs fail before reading inputs.
        from fureton.models.registry import get_method
        method = get_method(root, args.method)
        if method["family"] == "text":
            from fureton.models.registry import get_effective_method
            method = get_effective_method(root, args.method)
        method_id = method["id"]
        manifest_path = repository_path(root, "MANIFEST.json")
        registry_path = repository_path(root, "configs/methods.json")
        manifest_sha256, registry_sha256 = sha256_file(manifest_path), sha256_file(registry_path)
        manifest = json.loads(manifest_path.read_text())
        entries = {entry["path"]: entry for entry in manifest["artifacts"]}
        if len(entries) != len(manifest["artifacts"]):
            raise ValueError("MANIFEST contains duplicate artifact paths")
        if args.emb_cache and Path(args.emb_cache).parts[0] != "local":
            raise ValueError("An embedding cache override must be under local/")
        if method_id in {"random", "mmseqs", "foldseek"} and (args.emb_cache or args.cache_metadata):
            raise ValueError("Embedding cache options do not apply to random/alignment methods")
        if method_id not in {"random", "mmseqs", "foldseek"}:
            cache_name = args.emb_cache or method.get("cache_path")
            if not cache_name:
                raise ValueError("The registered method has no available embedding cache path")
            cache_path = repository_path(root, cache_name)
            metadata_name = args.cache_metadata or (str(Path(cache_name).with_suffix(".metadata.json")) if args.emb_cache else method.get("cache_metadata_path"))
            metadata_name = metadata_name or str(Path(cache_name).with_suffix(".metadata.json"))
            metadata_path = repository_path(root, metadata_name)
            for name, path in ((cache_name, cache_path), (metadata_name, metadata_path)):
                if not path.is_file():
                    raise FileNotFoundError(f"Registered cache input is not materialized: {name}")
        identities = {args.benchmark: _input_identity(root, args.benchmark, entries)}
        labels = load_evaluation_labels(repository_path(root, args.benchmark), args.split)
        inputs = {"benchmark": args.benchmark}
        cache_metadata = None
        text_configurations = None
        projection_lineage = None
        if method_id == "random":
            scorer = build_random_scorer(labels.queries, labels.gallery, args.seed)
        elif method_id in {"mmseqs", "foldseek"}:
            path = args.seq_m8 if method_id == "mmseqs" else args.struct_m8
            scorer = build_alignment_scorer(repository_path(root, path), labels.queries, labels.gallery, method_id)
            inputs["alignment"] = path
            identities[path] = _input_identity(root, path, entries, observed=scorer.metadata["input_identity"])
        else:
            from fureton.models.cache import load_cache
            # Bind the sidecar independently, then let load_cache measure the
            # complete NPZ against that verified sidecar. Comparing those
            # verified bytes to the cache MANIFEST avoids a second large read.
            identities[metadata_name] = _input_identity(root, metadata_name, entries)
            cache = load_cache(cache_path, metadata_path=metadata_path, expected_method=method_id)
            identities[cache_name] = _input_identity(root, cache_name, entries, observed={"sha256": cache.metadata["cache_sha256"], "size_bytes": cache.metadata["size_bytes"]})
            if cache.metadata.get("pooling") != method["pooling"]:
                raise ValueError("Cache pooling differs from the registered method; a readout variant requires a distinct method identity")
            for registry_field, cache_field in (("embedding_dimension", "dimension"), ("special_token_policy", "special_token_policy")):
                expected = method.get(registry_field)
                if expected is not None and cache.metadata.get(cache_field) != expected:
                    raise ValueError(f"Cache {cache_field} differs from the registered method")
            if method["family"] == "text":
                text_configurations = _text_configuration_bindings(root,method,cache.metadata,entries,cache_name,metadata_name,registry_sha256)
            if method["supervision"] == "adapted_train_relations":
                from fureton.train.provenance import validate_projected_cache
                projection_lineage = validate_projected_cache(root, method, cache.metadata, entries)
                if projection_lineage["checkpoint_inputs"]["benchmark_sha256"] != identities[args.benchmark]["sha256"]:
                    raise ValueError("Evaluation benchmark differs from the projection training/selection benchmark")
            scorer = build_embedding_scorer(cache.accessions, cache.embeddings, labels.queries, labels.gallery)
            inputs.update({"embedding_cache": cache_name, "cache_metadata": metadata_name or str(Path(cache_name).with_suffix(".metadata.json"))})
            cache_metadata = cache.metadata
        report = evaluate(
            labels, scorer, method=method_id,
            sparse_scores=method_id in {"mmseqs", "foldseek"},
            include_per_query=args.include_per_query,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
        report["result_kind"] = "recomputed_paper_protocol"
        report["requested_method"] = args.method
        report["inputs"] = inputs
        report["source_manifest_sha256"] = manifest_sha256
        report["source_registry_sha256"] = registry_sha256
        report["source_snapshot_id"] = manifest["snapshot_id"]
        report["input_identities"] = identities
        report["input_policy"] = "registered_snapshot" if all(value["manifest_bound"] for value in identities.values()) else "local_override"
        report["method_metadata"] = {key: method[key] for key in ("family", "score", "pooling", "supervision", "upstream_model_id", "historical_revision") if key in method}
        if text_configurations is not None:
            report["text_configuration_sha256"] = text_configurations
            report["encoder_registry_sha256"] = method["encoder_registry_sha256"]
            report["text_method_registry_sha256"] = method["text_method_registry_sha256"]
            report["method_metadata"].update({key:method[key] for key in (
                "encoder_id","embedding_dimension","special_token_policy","text_max_seq_length",
                "text_length_unit","paper_declared_revision","effective_recipe_source")})
            if any(sha256_file(repository_path(root,name)) != digest for name,digest in text_configurations.items()):
                raise ValueError("Text configuration changed during evaluation")
        if cache_metadata is not None:
            report["cache_provenance"] = cache_metadata
        if projection_lineage is not None:
            report["projection_lineage"] = projection_lineage
        if sha256_file(manifest_path) != manifest_sha256 or sha256_file(registry_path) != registry_sha256:
            raise ValueError("MANIFEST or method registry changed during evaluation")
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        print(json.dumps({"pass": True, "output": args.output, "method": method_id, "split": args.split, "pool_size": report["pool_size"], "results": report["results"]}, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
