#!/usr/bin/env python3
"""Download and verify ready-to-use data from Hugging Face or local archives."""
import argparse
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.data.bundles import BUNDLE_IDS, restore_data
from fureton.paths import project_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--repo-id", help="Hugging Face dataset namespace/name; defaults to configs/artifacts.toml")
    parser.add_argument("--revision", help="Hugging Face branch, tag or commit (default: main)")
    parser.add_argument("--package", action="append", choices=BUNDLE_IDS, help="Select a package; repeat to select several (default: all)")
    parser.add_argument("--archive-dir", help="Restore entirely offline from an existing archive directory")
    args = parser.parse_args(argv)
    try:
        result = restore_data(project_root(args.project_root), packages=args.package,
                              archive_dir=Path(args.archive_dir).expanduser() if args.archive_dir else None,
                              repo_id=args.repo_id, revision=args.revision,
                              progress=lambda line: print(line, file=sys.stderr, flush=True))
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
