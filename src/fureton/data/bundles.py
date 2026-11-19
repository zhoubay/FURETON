"""Restore runtime data from the original, checksum-verified snapshot archives."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile

from fureton.data.artifacts import verify_file
from fureton.paths import repository_path, tomllib

BUNDLE_IDS = ("benchmark-core", "protein-caches", "text-methods", "adaptation", "search-records")
CORE_RUNTIME_FILES = frozenset({
    "data/benchmark/benchmark_final.json",
    "data/inputs/full_pool.fasta",
    "data/inputs/full_filtered_accessions.txt",
})
DEFAULT_REPO_ID = "anonymous datasource (will release)"
CHUNK_SIZE = 4 * 1024 * 1024


def _relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError(f"Invalid relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"Invalid relative path: {value!r}")
    return path


def _file_record(row: dict) -> dict:
    path = _relative_path(row["path"])
    if len(path.parts) < 2 or path.parts[0] != "data":
        raise ValueError(f"Bundle member must be under data/: {path}")
    size, digest = row["size_bytes"], row["sha256"]
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid size or SHA-256 for {path}")
    return {"path": str(path), "sha256": digest, "size_bytes": size}


def _manifest(root: Path) -> tuple[dict, str, bytes]:
    content = repository_path(root, "MANIFEST.json").read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest(), content


def _remote_files(manifest: dict) -> dict:
    files = {}
    for artifact in manifest["artifacts"]:
        if artifact["storage"] != "huggingface":
            continue
        row = _file_record(artifact)
        if row["path"] in files:
            raise ValueError(f"Duplicate manifest path: {row['path']}")
        files[row["path"]] = row
    if not files:
        raise ValueError("MANIFEST.json has no Hugging Face artifacts")
    return files


def validate_index(root: Path, index: dict) -> dict:
    """Bind every package member exactly once to the checked-in manifest."""
    manifest, manifest_sha, _ = _manifest(Path(root))
    if index.get("schema_version") != "1.0" or index.get("snapshot_id") != manifest["snapshot_id"] or index.get("manifest_sha256") != manifest_sha:
        raise ValueError("Bundle index does not match MANIFEST.json identity")
    expected = _remote_files(manifest)
    observed, bundle_ids, filenames = {}, set(), set()
    bundles = index.get("bundles")
    if not isinstance(bundles, list) or not bundles:
        raise ValueError("Bundle index must contain packages")
    for bundle in bundles:
        bundle_id, filename = bundle["id"], bundle["filename"]
        path = _relative_path(filename)
        if bundle_id not in BUNDLE_IDS or bundle_id in bundle_ids or len(path.parts) != 1 or filename != bundle_id + ".tar.gz" or filename in filenames:
            raise ValueError("Invalid or duplicate package name")
        bundle_ids.add(bundle_id)
        filenames.add(filename)
        if type(bundle["size_bytes"]) is not int or bundle["size_bytes"] < 0 or not isinstance(bundle["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", bundle["sha256"]):
            raise ValueError(f"Invalid archive checksum/size: {bundle_id}")
        files = bundle["files"]
        if not isinstance(files, list) or not files:
            raise ValueError(f"Package has no files: {bundle_id}")
        for entry in files:
            row = _file_record(entry)
            if row["path"] in observed or expected.get(row["path"]) != row:
                raise ValueError(f"Duplicate or mismatched manifest member: {row['path']}")
            observed[row["path"]] = row
        if type(bundle["unpacked_bytes"]) is not int or bundle["unpacked_bytes"] != sum(row["size_bytes"] for row in files):
            raise ValueError(f"Invalid unpacked size: {bundle_id}")
    if observed != expected:
        raise ValueError("Bundle index must cover every huggingface artifact exactly once")
    return index


def _selected(index: dict, packages: list[str] | None) -> list[dict]:
    available = {bundle["id"] for bundle in index["bundles"]}
    chosen = set(packages) if packages else available
    if not chosen <= available:
        raise ValueError(f"Unknown package(s): {', '.join(sorted(chosen - available))}")
    return [bundle for bundle in index["bundles"] if bundle["id"] in chosen]


def restored_files(bundle: dict) -> list[dict]:
    """Select runtime files without changing the original archive inventory."""
    return [row for row in bundle["files"]
            if bundle["id"] != "benchmark-core" or row["path"] in CORE_RUNTIME_FILES]


def _download_settings(root: Path, repo_id: str | None, revision: str | None) -> tuple[str, str, str]:
    config_path = repository_path(root, "configs/artifacts.toml")
    settings = {}
    if config_path.is_file():
        with config_path.open("rb") as stream:
            settings = tomllib.load(stream).get("huggingface", {})
    repo_id = repo_id if repo_id is not None else settings.get("repo_id", DEFAULT_REPO_ID)
    revision = revision if revision is not None else settings.get("revision", "main")
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("Hugging Face repo_id must be a nonempty dataset name")
    if not isinstance(revision, str) or not revision.strip() or any(c.isspace() or c == "\x00" for c in revision):
        raise ValueError("Hugging Face revision must be a nonempty branch, tag or commit")
    prefix = settings.get("path_in_repo", "")
    if prefix:
        _relative_path(prefix)
    return repo_id, revision, prefix


def _stage_archive(root: Path, archive_path: Path, bundle: dict, stage: Path,
                   restore_paths: frozenset[str]):
    verify_file(archive_path, bundle["sha256"], bundle["size_bytes"])
    expected = {row["path"]: row for row in bundle["files"]}
    seen = set()
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            _relative_path(member.name)
            if member.name not in expected or member.name in seen or not member.isfile() or member.issparse() or member.linkname:
                raise ValueError(f"Undeclared, duplicate, or non-regular archive member: {member.name}")
            row = expected[member.name]
            if member.size != row["size_bytes"]:
                raise ValueError(f"Archive member size differs from manifest: {member.name}")
            seen.add(member.name)
            output = nullcontext(None)
            if member.name in restore_paths:
                repository_path(root, member.name)  # Reject destination symlinks before writing.
                destination = stage / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                output = destination.open("xb")
            digest, size = hashlib.sha256(), 0
            with output as out, archive.extractfile(member) as source:
                for block in iter(lambda: source.read(CHUNK_SIZE), b""):
                    if out is not None:
                        out.write(block)
                    digest.update(block)
                    size += len(block)
            if size != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Extracted member fails SHA-256 check: {member.name}")
    if seen != set(expected):
        raise ValueError(f"Archive omits declared members: {bundle['id']}")


def restore_data(root: Path, *, index_path: Path | None = None, packages: list[str] | None = None,
                 archive_dir: Path | None = None, repo_id: str | None = None,
                 revision: str | None = None, progress=None) -> dict:
    """Verify all selected bytes, then install each file atomically without overwrite."""
    root = Path(root).resolve()
    index_path = Path(index_path) if index_path else repository_path(root, "data/bundles.json")
    index = validate_index(root, json.loads(index_path.read_text(encoding="utf-8")))
    selected = _selected(index, packages)
    restore_rows = {bundle["id"]: restored_files(bundle) for bundle in selected}
    restore_paths = frozenset(row["path"] for rows in restore_rows.values() for row in rows)
    # Detect existing conflicts before downloading or staging several gigabytes.
    for bundle in selected:
        for row in restore_rows[bundle["id"]]:
            target = repository_path(root, row["path"])
            if target.exists():
                verify_file(target, row["sha256"], row["size_bytes"])
    if archive_dir is None:
        repo_id, revision, prefix = _download_settings(root, repo_id, revision)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ValueError("Install the optional dependency with: pip install '.[data]'") from exc
        cache = repository_path(root, "local/huggingface-cache")
    temporary_root = repository_path(root, "local")
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bundle-restore-", dir=temporary_root) as temporary:
        stage = Path(temporary)
        for bundle in selected:
            if progress:
                progress(f"Verifying and staging {bundle['id']}")
            if archive_dir is not None:
                archive_path = repository_path(Path(archive_dir).resolve(), bundle["filename"])
            else:
                filename = f"{prefix}/{bundle['filename']}" if prefix else bundle["filename"]
                archive_path = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename,
                                                   revision=revision, cache_dir=str(cache)))
            _stage_archive(root, archive_path, bundle, stage, restore_paths)
        # No final data file is installed until every selected archive was verified.
        installed, reused = 0, 0
        for bundle in selected:
            for row in restore_rows[bundle["id"]]:
                destination = repository_path(root, row["path"])
                if destination.exists():
                    verify_file(destination, row["sha256"], row["size_bytes"])
                    reused += 1
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Recheck ancestors and use an atomic hard-link operation that fails
                # if another writer created the destination in the meantime.
                destination = repository_path(root, row["path"])
                staged = stage / row["path"]
                staged.chmod(0o644)
                os.link(staged, destination)
                installed += 1
    return {"snapshot_id": index["snapshot_id"], "packages": [bundle["id"] for bundle in selected],
            "installed_files": installed, "reused_files": reused,
            "skipped_files": sum(len(bundle["files"]) - len(restore_rows[bundle["id"]]) for bundle in selected)}
