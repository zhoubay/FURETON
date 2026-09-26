"""Atomic, checksum-checked artifact transfer without replacing existing bytes."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request


class HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject transport downgrades before a redirected request is sent."""

    def redirect_request(self, request, fp, code, message, headers, new_url):
        if urllib.parse.urlsplit(new_url).scheme != "https":
            raise ValueError("Download redirected away from HTTPS")
        return super().redirect_request(request, fp, code, message, headers, new_url)


def sha256_file(path: Path) -> str:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("File changed while computing its checksum")
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str, expected_size: int | None = None) -> dict:
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError("Artifact size does not match the recorded source")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError("Artifact SHA-256 does not match the recorded source")
    return {"sha256": digest, "size_bytes": path.stat().st_size}


def _transfer(stream, destination: Path, expected_sha256: str, expected_size: int | None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".transfer-", delete=False) as out:
            temporary = Path(out.name)
            digest, size = hashlib.sha256(), 0
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            out.flush()
            os.fsync(out.fileno())
        if digest.hexdigest() != expected_sha256 or expected_size is not None and size != expected_size:
            raise ValueError("Transferred bytes fail the expected size/SHA-256 check")
        # These are public artifacts; NamedTemporaryFile starts at mode 0600.
        temporary.chmod(0o644)
        # An atomic no-clobber installation: an existing destination is never overwritten.
        os.link(temporary, destination)
        return {"sha256": digest.hexdigest(), "size_bytes": size, "reused": False}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def copy_verified(source: Path, destination: Path, expected_sha256: str, expected_size: int | None = None) -> dict:
    if destination.is_symlink():
        raise ValueError("Destination must not be a symlink")
    if destination.exists():
        return {**verify_file(destination, expected_sha256, expected_size), "reused": True}
    before = source.stat()
    with source.open("rb") as stream:
        result = _transfer(stream, destination, expected_sha256, expected_size)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source changed during transfer")
    return result


def download_verified(url: str, destination: Path, expected_sha256: str, expected_size: int | None = None) -> dict:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Source downloads require an explicit HTTPS URL")
    if destination.is_symlink():
        raise ValueError("Destination must not be a symlink")
    if destination.exists():
        return {**verify_file(destination, expected_sha256, expected_size), "reused": True}
    request = urllib.request.Request(url, headers={"User-Agent": "FURETON-source-check/1"})
    opener = urllib.request.build_opener(HTTPSOnlyRedirectHandler())
    with opener.open(request, timeout=60) as response:
        if urllib.parse.urlsplit(response.geturl()).scheme != "https":
            raise ValueError("Download redirected away from HTTPS")
        result = _transfer(response, destination, expected_sha256, expected_size)
        # HTTP metadata supplements the independently verified content digest.
        result["http_metadata"] = {k: response.headers.get(k) for k in ("ETag", "Last-Modified", "Content-MD5", "Digest")}
        result["download_url"] = response.geturl()
    return result


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


def install_bytes(path: Path, content: bytes) -> dict:
    """Write deterministic derived content, or verify an identical existing file."""
    digest = hashlib.sha256(content).hexdigest()
    if path.is_symlink():
        raise ValueError("Derived artifact destination must not be a symlink")
    if path.exists():
        return {**verify_file(path, digest, len(content)), "reused": True}
    return _transfer(io.BytesIO(content), path, digest, len(content))
