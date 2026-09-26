#!/usr/bin/env python3
"""Build and audit accession/description JSONL from local annotation sources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.paths import project_root
from fureton.text.descriptions import (audit_descriptions, input_path, local_output, parse_interproscan_tsv,
                                      parse_swissprot_dat, read_accessions, read_descriptions, source_identity,
                                      verify_source_identity, write_descriptions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--source", choices=("jsonl", "interproscan", "swissprot"), default="jsonl")
    parser.add_argument("--input", help="Local source JSONL, InterProScan TSV, or Swiss-Prot DAT(.gz)")
    parser.add_argument("--accessions", help="Optional expected accession list; missing texts are reported, never filled")
    parser.add_argument("--previous", help="Previous description JSONL for exact change detection")
    parser.add_argument("--accept-text-changes", action="store_true", help="Permit changed, added, or removed text in the new candidate only")
    parser.add_argument("--min-chars", type=int, default=20, help="Audit threshold only; short text is retained")
    parser.add_argument("--output-dir", default="local/text/descriptions")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = local_output(root, args.output_dir)
        annotation_policy = {"interproscan": "signature_description_and_interpro_description_only",
                             "swissprot": "dat_all_full_names_function_and_later_cc_continuations_keywords"}.get(args.source)
        if not args.build:
            print(json.dumps({"action": "preview", "source": args.source, "output_dir": args.output_dir,
                              "annotation_policy": annotation_policy,
                              "will_read_source_inputs": False, "will_write": False,
                              "required_input_missing": args.input is None,
                              "next_step": "Pass --build to create a separate candidate and its audit."}, indent=2))
            return 0
        if not args.input:
            raise ValueError("--build requires --input")
        path = input_path(root, args.input)
        expected_path = input_path(root, args.accessions) if args.accessions else None
        previous_path = input_path(root, args.previous) if args.previous else None
        identities = {source: source_identity(source) for source in (path, expected_path, previous_path) if source is not None}
        code_paths = {"scripts/build_descriptions.py": Path(__file__).resolve(),
                      "src/fureton/text/descriptions.py": Path(__file__).resolve().parents[1] / "src/fureton/text/descriptions.py"}
        code_identities = {name: source_identity(source) for name, source in code_paths.items()}
        expected = read_accessions(expected_path) if expected_path else None
        if args.source == "interproscan":
            descriptions = parse_interproscan_tsv(path)
        elif args.source == "swissprot":
            descriptions = parse_swissprot_dat(path, expected)
        else:
            descriptions = read_descriptions(path)
        previous = read_descriptions(previous_path) if previous_path else None
        audit = audit_descriptions(descriptions, expected, previous, args.min_chars)
        if previous is not None and any(audit[key] for key in ("changed", "added", "removed")) and not args.accept_text_changes:
            raise ValueError("Descriptions differ from --previous; review the new source and explicitly pass --accept-text-changes")
        for source, identity in identities.items():
            verify_source_identity(source, identity)
        for name, identity in code_identities.items():
            verify_source_identity(code_paths[name], identity)
        provenance = {"schema_version": "1.0", "source_kind": args.source, "source_sha256": identities[path]["sha256"],
                      "expected_accessions_sha256": identities[expected_path]["sha256"] if expected_path else None,
                      "previous_file_sha256": identities[previous_path]["sha256"] if previous_path else None,
                      "annotation_policy": annotation_policy,
                      "source_code_sha256": {name: identity["sha256"] for name, identity in code_identities.items()},
                      "relevance_labels_used": False, "action": "new_candidate"}
        output.mkdir(parents=True, exist_ok=False)
        written = write_descriptions(output / "descriptions.jsonl", descriptions)
        for name, value in (("audit.json", audit), ("provenance.json", {**provenance, **written})):
            (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"action": "built_candidate", "output_dir": args.output_dir, "count": audit["count"],
                          "annotation_policy": annotation_policy,
                          "file_sha256": written["sha256"],
                          "complete": audit["complete"], "missing": len(audit["missing"]), "empty": len(audit["empty"]),
                          "short": len(audit["short"]), "changed": len(audit["changed"]),
                          "descriptions_sha256": audit["descriptions_sha256"]}, indent=2))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
