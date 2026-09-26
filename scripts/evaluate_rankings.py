#!/usr/bin/env python3
"""Score complete query/candidate rankings against the fixed benchmark."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.data.artifacts import sha256_file, verify_file
from fureton.eval.evaluator import load_evaluation_labels
from fureton.eval.submissions import evaluate_submission, file_signature
from fureton.paths import project_root, repository_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--input", required=True, help="Complete ranking JSONL under local/; optional scores must preserve ties")
    parser.add_argument("--name", default="submission", help="Your method name; no method registration or model/cache is required")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--include-per-query", action="store_true")
    parser.add_argument("--output", required=True, help="New JSON report under local/")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        submission = repository_path(root, args.input)
        output = repository_path(root, args.output)
        if Path(args.input).parts[0] != "local" or Path(args.output).parts[0] != "local":
            raise ValueError("Submission input and evaluation output must be under local/")
        if output.exists():
            raise FileExistsError("Evaluation output already exists; choose a new local/ path")
        manifest_path = repository_path(root, "MANIFEST.json")
        manifest_sha256 = sha256_file(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        entries = {item["path"]: item for item in manifest["artifacts"]}
        if len(entries) != len(manifest["artifacts"]):
            raise ValueError("MANIFEST contains duplicate artifact paths")
        benchmark_name = "data/benchmark/benchmark_final.json"
        entry = entries[benchmark_name]
        if entry.get("availability") != "local" or not entry.get("sha256") or not isinstance(entry.get("size_bytes"), int):
            raise ValueError("Benchmark must be a materialized, hashed artifact in MANIFEST")
        benchmark = repository_path(root, benchmark_name)
        benchmark_before = file_signature(benchmark)
        identity = verify_file(benchmark, entry["sha256"], entry["size_bytes"])
        labels = load_evaluation_labels(benchmark, args.split)
        report = evaluate_submission(labels, submission, method=args.name,
                                     include_per_query=args.include_per_query,
                                     progress=lambda message: print(message, file=sys.stderr, flush=True))
        report.update({"inputs": {"benchmark": benchmark_name, "submission": args.input},
                       "source_manifest_sha256": manifest_sha256,
                       "source_snapshot_id": manifest["snapshot_id"],
                       "input_identities": {benchmark_name: {**identity, "manifest_bound": True},
                                            args.input: {**report["input_identity"], "manifest_bound": False}},
                       "input_policy": "external_submission_on_registered_benchmark"})
        if file_signature(benchmark) != benchmark_before or sha256_file(manifest_path) != manifest_sha256:
            raise ValueError("Benchmark or MANIFEST changed during evaluation")
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        # Resolve again before writing, so late changes to parent symlinks
        # cannot redirect output outside the declared repository path.
        output = repository_path(root, args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        print(json.dumps({"pass": True, "output": args.output, "method": args.name,
                          "submission_mode": report["submission_mode"], "results": report["results"]}, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
