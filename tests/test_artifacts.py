"""Checksum and transfer failure checks with tiny local bytes and mocked HTTPS."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data import artifacts

PAYLOAD = b"abc"
DIGEST = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
HTTPS_URL = "https://example.invalid/frozen-source"


class Response(io.BytesIO):
    def __init__(self, data=PAYLOAD, url=HTTPS_URL):
        super().__init__(data)
        self.url = url
        self.headers = {"ETag": '"opaque-etag"', "Last-Modified": "test-date"}

    def geturl(self):
        return self.url


class ArtifactTransferTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.bin"
        self.source.write_bytes(PAYLOAD)
        self.target = self.root / "output/artifact.bin"

    def tearDown(self):
        self.temporary.cleanup()

    def assert_no_partial_transfer(self):
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.rglob(".transfer-*")), [])

    def test_known_sha256_vector_and_size(self):
        self.assertEqual(artifacts.sha256_file(self.source), DIGEST)
        self.assertEqual(artifacts.verify_file(self.source, DIGEST, 3),
                         {"sha256": DIGEST, "size_bytes": 3})

    def test_local_verification_rejects_wrong_size_or_digest(self):
        for expected, size in ((DIGEST, 4), ("0" * 64, 3)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                artifacts.verify_file(self.source, expected, size)
        self.assertEqual(self.source.read_bytes(), PAYLOAD)

    def test_verified_copy_and_idempotent_existing_target(self):
        result = artifacts.copy_verified(self.source, self.target, DIGEST, 3)
        self.assertFalse(result["reused"])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertEqual(self.source.read_bytes(), PAYLOAD)
        self.source.unlink()
        reused = artifacts.copy_verified(self.source, self.target, DIGEST, 3)
        self.assertTrue(reused["reused"])

    def test_existing_conflicting_target_is_not_overwritten(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"old")
        with self.assertRaises(ValueError):
            artifacts.copy_verified(self.source, self.target, DIGEST, 3)
        self.assertEqual(self.target.read_bytes(), b"old")
        self.assertEqual(list(self.root.rglob(".transfer-*")), [])

    def test_failed_copy_checksum_or_size_leaves_no_partial_target(self):
        for digest, size in (("0" * 64, 3), (DIGEST, 4)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                artifacts.copy_verified(self.source, self.target, digest, size)
            self.assert_no_partial_transfer()
        self.assertEqual(self.source.read_bytes(), PAYLOAD)

    def test_symlink_target_is_rejected_without_changing_link_or_source(self):
        self.target.parent.mkdir()
        self.target.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            artifacts.copy_verified(self.source, self.target, DIGEST, 3)
        self.assertTrue(self.target.is_symlink())
        self.assertEqual(self.source.read_bytes(), PAYLOAD)

    def test_destination_created_during_transfer_is_preserved(self):
        original_link = artifacts.os.link

        def concurrent_writer(source, destination):
            Path(destination).write_bytes(b"concurrent writer")
            return original_link(source, destination)

        with patch.object(artifacts.os, "link", side_effect=concurrent_writer):
            with self.assertRaises(FileExistsError):
                artifacts.copy_verified(self.source, self.target, DIGEST, 3)
        self.assertEqual(self.target.read_bytes(), b"concurrent writer")
        self.assertEqual(list(self.root.rglob(".transfer-*")), [])

    def test_download_rejects_non_https_before_opening_network(self):
        with patch.object(artifacts.urllib.request, "build_opener") as build:
            for url in ("http://example.invalid/source", "file:///tmp/source", "ftp://example.invalid/source"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "HTTPS"):
                    artifacts.download_verified(url, self.target, DIGEST, 3)
            build.assert_not_called()
        self.assert_no_partial_transfer()

    def test_redirect_handler_rejects_downgrade_before_constructing_request(self):
        request = urllib.request.Request(HTTPS_URL)
        handler = artifacts.HTTPSOnlyRedirectHandler()
        with patch.object(urllib.request.HTTPRedirectHandler, "redirect_request") as parent:
            for url in ("http://example.invalid/redirect", "ftp://example.invalid/redirect"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "HTTPS"):
                    handler.redirect_request(request, None, 302, "Found", {}, url)
            parent.assert_not_called()
        redirected = handler.redirect_request(request, None, 302, "Found", {},
                                              "https://example.invalid/redirect")
        self.assertEqual(redirected.full_url, "https://example.invalid/redirect")

    def test_mock_https_download_records_http_metadata_separately_from_sha256(self):
        with patch.object(artifacts.urllib.request, "build_opener") as build:
            build.return_value.open.return_value = Response()
            result = artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)
            self.assertIsInstance(build.call_args.args[0], artifacts.HTTPSOnlyRedirectHandler)
            self.assertEqual(build.return_value.open.call_args.args[0].full_url, HTTPS_URL)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertEqual(result["sha256"], DIGEST)
        self.assertEqual(result["http_metadata"]["ETag"], '"opaque-etag"')
        self.assertEqual(result["download_url"], HTTPS_URL)

    def test_final_response_must_still_be_https(self):
        with patch.object(artifacts.urllib.request, "build_opener") as build:
            build.return_value.open.return_value = Response(url="http://example.invalid/source")
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)
        self.assert_no_partial_transfer()

    def test_mock_download_checksum_failure_removes_temporary_bytes(self):
        with patch.object(artifacts.urllib.request, "build_opener") as build:
            build.return_value.open.return_value = Response(data=b"bad")
            with self.assertRaises(ValueError):
                artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)
        self.assert_no_partial_transfer()

    def test_interrupted_download_removes_temporary_bytes(self):
        class InterruptedResponse(Response):
            calls = 0

            def read(self, size=-1):
                self.calls += 1
                if self.calls > 1:
                    raise OSError("simulated interrupted transfer")
                return super().read(size)

        with patch.object(artifacts.urllib.request, "build_opener") as build:
            build.return_value.open.return_value = InterruptedResponse()
            with self.assertRaises(OSError):
                artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)
        self.assert_no_partial_transfer()

    def test_existing_download_target_is_checked_without_network_or_overwrite(self):
        self.target.parent.mkdir()
        self.target.write_bytes(PAYLOAD)
        with patch.object(artifacts.urllib.request, "build_opener") as build:
            self.assertTrue(artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)["reused"])
            self.target.write_bytes(b"old")
            with self.assertRaises(ValueError):
                artifacts.download_verified(HTTPS_URL, self.target, DIGEST, 3)
            build.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
