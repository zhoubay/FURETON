#!/usr/bin/env python3
"""Preview an annotation-only InterProScan run; --run uses a local Docker image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.data.artifacts import sha256_file
from fureton.paths import project_root
from fureton.text.descriptions import input_path, local_output, source_identity, verify_source_identity


def interproscan_command(fasta, data_dir, output_dir, *, cpu=8, image="interpro/interproscan:5.78-109.0"):
    if type(cpu) is not int or cpu <= 0:
        raise ValueError("InterProScan cpu must be a positive integer")
    if not isinstance(image, str) or not image or image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Expected a Docker image identifier")
    fasta, data_dir, output_dir = Path(fasta).resolve(), Path(data_dir).resolve(), Path(output_dir).resolve()
    return ["docker", "run", "--rm", "--pull=never", "-v", f"{data_dir}:/opt/interproscan/data:ro",
            "-v", f"{fasta.parent}:/input:ro", "-v", f"{output_dir}:/output", image,
            "--input", f"/input/{fasta.name}", "--output-dir", "/output", "--tempdir", "/output/_temp",
            "--formats", "TSV", "--cpu", str(cpu)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--fasta")
    parser.add_argument("--data-dir", help="Existing InterProScan database directory")
    parser.add_argument("--output-dir", default="local/text/interproscan")
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--image", default="interpro/interproscan:5.78-109.0")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        output = local_output(root, args.output_dir)
        # Validate command options without creating directories or starting Docker.
        interproscan_command(Path("INPUT.fasta"), Path("DATABASE"), output, cpu=args.cpu, image=args.image)
        if not args.run:
            print(json.dumps({"action": "preview", "image": args.image, "output_dir": args.output_dir,
                              "cpu": args.cpu, "formats": "TSV", "go_output": False, "pathway_output": False,
                              "will_run": False, "will_write": False,
                              "next_step": "Use --run with a local image, --fasta and --data-dir; then scripts/build_descriptions.py --source interproscan."}, indent=2))
            return 0
        if not args.fasta or not args.data_dir:
            raise ValueError("--run requires --fasta and --data-dir")
        fasta, data_dir = input_path(root, args.fasta), input_path(root, args.data_dir)
        if not fasta.is_file() or not data_dir.is_dir():
            raise ValueError("InterProScan requires an existing FASTA and database directory")
        command = interproscan_command(fasta, data_dir, output, cpu=args.cpu, image=args.image)
        fasta_identity = source_identity(fasta)
        output.mkdir(parents=True, exist_ok=False)
        (output / "_temp").mkdir()
        subprocess.run(command, check=True)
        verify_source_identity(fasta, fasta_identity)
        metadata = {"schema_version": "1.0", "image": args.image, "fasta_sha256": fasta_identity["sha256"],
                    "cpu": args.cpu, "formats": "TSV", "go_output": False, "pathway_output": False,
                    "description_columns_1_based": [6, 13], "database_version": "not_inferred_from_directory"}
        (output / "run.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps({"action": "completed", "output_dir": args.output_dir, **metadata}, indent=2))
        return 0
    except (OSError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
