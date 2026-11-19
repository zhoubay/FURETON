"""Original archives restore runtime data without overwriting existing files."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data import bundles


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.target = self.base / "target"
        (self.target / "data").mkdir(parents=True)
        self.archives = self.base / "archives"
        self.archives.mkdir()
        self.groups = {
            "benchmark-core": {
                "data/benchmark/benchmark_final.json": b'{"benchmark": [1, 2, 3]}\n',
                "data/inputs/full_pool.fasta": b">A\nACDEFG\n",
                "data/inputs/full_filtered_accessions.txt": b"A\n",
                "data/raw/sequence.fasta.gz": b"frozen-source-bytes",
                "data/go/go_map.json": b'{"A": ["GO:0000001"]}\n',
            },
            "protein-caches": {"data/embeddings/protein.npz": b"protein-vectors" * 30},
            "text-methods": {
                "data/text/description.jsonl": b'{"description": "a protein"}\n',
                "data/embeddings/text.npz": b"text-vectors",
            },
            "adaptation": {
                "data/checkpoints/projector/checkpoint.pt": b"projection-weights",
                "data/embeddings/adapted.npz": b"adapted-vectors",
            },
            "search-records": {
                "data/search/sequence.m8": b"A B 0.99\n",
                "data/search/structure.m8": b"A B 0.98\n",
            },
        }
        self.payloads = {name: content for files in self.groups.values() for name, content in files.items()}
        artifacts = [{"path": name, "storage": "huggingface", "size_bytes": len(content),
                      "sha256": hashlib.sha256(content).hexdigest()}
                     for name, content in self.payloads.items()]
        artifacts.append({"path": "results/final/old.json", "storage": "git",
                          "size_bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()})
        manifest = json.dumps({"snapshot_id": "test-snapshot", "artifacts": artifacts}).encode()
        (self.target / "MANIFEST.json").write_bytes(manifest)
        self.index = {"schema_version": "1.0", "snapshot_id": "test-snapshot",
                      "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "bundles": []}
        for bundle_id, files in self.groups.items():
            records = [row for row in artifacts if row["path"] in files]
            self.index["bundles"].append({"id": bundle_id, "filename": bundle_id + ".tar.gz",
                                          "files": records, "unpacked_bytes": sum(len(v) for v in files.values())})
            self.rewrite_archive(bundle_id, [(name, content, tarfile.REGTYPE) for name, content in files.items()])
        self.runtime_paths = (set(self.payloads) - set(self.groups["benchmark-core"])) | set(bundles.CORE_RUNTIME_FILES)
        self.skipped_paths = set(self.payloads) - self.runtime_paths

    def tearDown(self):
        self.temporary.cleanup()

    def write_index(self):
        (self.target / "data/bundles.json").write_text(json.dumps(self.index))

    def restore(self, **kwargs):
        return bundles.restore_data(self.target, archive_dir=self.archives, **kwargs)

    def rewrite_archive(self, bundle_id, members):
        """Build test fixtures without a production packaging implementation."""
        bundle = next(row for row in self.index["bundles"] if row["id"] == bundle_id)
        archive_path = self.archives / bundle["filename"]
        with tarfile.open(archive_path, "w:gz") as archive:
            for name, content, kind in members:
                header = tarfile.TarInfo(name)
                header.type = kind
                header.size = len(content) if kind == tarfile.REGTYPE else 0
                if kind in {tarfile.SYMTYPE, tarfile.LNKTYPE}:
                    header.linkname = "../../outside"
                archive.addfile(header, io.BytesIO(content) if header.size else None)
        bundle["sha256"] = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        bundle["size_bytes"] = archive_path.stat().st_size
        self.write_index()

    def assert_no_payloads_installed(self):
        self.assertFalse(any((self.target / name).exists() for name in self.payloads))

    def test_runtime_roundtrip_and_repeat_skip_historical_core_files(self):
        before = (self.target / "MANIFEST.json").read_bytes(), (self.target / "data/bundles.json").read_bytes()
        result = self.restore()
        self.assertEqual(result["installed_files"], len(self.runtime_paths))
        self.assertEqual(result["skipped_files"], len(self.skipped_paths))
        for name in self.runtime_paths:
            self.assertEqual((self.target / name).read_bytes(), self.payloads[name])
        for name in self.skipped_paths:
            self.assertFalse((self.target / name).exists())
        again = self.restore()
        self.assertEqual(again["installed_files"], 0)
        self.assertEqual(again["reused_files"], len(self.runtime_paths))
        self.assertEqual(list((self.target / "local").glob(".bundle-restore-*")), [])
        self.assertEqual(before, ((self.target / "MANIFEST.json").read_bytes(),
                                  (self.target / "data/bundles.json").read_bytes()))

    def test_selected_offline_restoration_needs_no_hf_or_config(self):
        with patch.object(bundles, "_download_settings", side_effect=AssertionError("must stay offline")):
            result = self.restore(packages=["benchmark-core"])
        self.assertEqual(result["installed_files"], 3)
        self.assertEqual(result["skipped_files"], 2)
        self.assertTrue((self.target / "data/benchmark/benchmark_final.json").is_file())
        self.assertFalse((self.target / "data/embeddings/protein.npz").exists())

    def test_skipped_members_are_never_written_to_staging(self):
        opened_for_write = []
        original_open = Path.open

        def track_open(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax"):
                opened_for_write.append(path.as_posix())
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", track_open):
            self.restore(packages=["benchmark-core"])
        self.assertFalse(any(path.endswith(name) for path in opened_for_write for name in self.skipped_paths))

    def test_existing_skipped_local_file_is_not_checked_or_overwritten(self):
        path = self.target / "data/raw/sequence.fasta.gz"
        path.parent.mkdir()
        path.write_bytes(b"unrelated local data")
        result = self.restore(packages=["benchmark-core"])
        self.assertEqual(result["installed_files"], 3)
        self.assertEqual(path.read_bytes(), b"unrelated local data")

    def test_index_requires_full_manifest_identity_and_unique_coverage(self):
        for mutation in ("identity", "missing", "duplicate", "digest", "unpacked_size"):
            index = copy.deepcopy(self.index)
            if mutation == "identity":
                index["manifest_sha256"] = "0" * 64
            elif mutation == "missing":
                index["bundles"].pop()
            elif mutation == "duplicate":
                index["bundles"][0]["files"].append(index["bundles"][0]["files"][0])
            elif mutation == "digest":
                index["bundles"][0]["files"][0]["sha256"] = "0" * 64
            else:
                index["bundles"][0]["unpacked_bytes"] += 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bundles.validate_index(self.target, index)

    def test_corrupt_archive_does_not_install_earlier_verified_bundles(self):
        archive = self.archives / "protein-caches.tar.gz"
        content = bytearray(archive.read_bytes())
        content[-1] ^= 1
        archive.write_bytes(content)
        with self.assertRaises(ValueError):
            self.restore()
        self.assert_no_payloads_installed()

    def test_valid_archive_checksum_cannot_hide_changed_member_bytes(self):
        name = "data/embeddings/protein.npz"
        self.rewrite_archive("protein-caches", [(name, b"!" * len(self.payloads[name]), tarfile.REGTYPE)])
        with self.assertRaisesRegex(ValueError, "Extracted member fails"):
            self.restore(packages=["protein-caches"])
        self.assert_no_payloads_installed()

    def test_skipped_member_bytes_are_still_verified(self):
        name = "data/raw/sequence.fasta.gz"
        members = [(path, b"!" * len(content) if path == name else content, tarfile.REGTYPE)
                   for path, content in self.groups["benchmark-core"].items()]
        self.rewrite_archive("benchmark-core", members)
        with self.assertRaisesRegex(ValueError, "Extracted member fails"):
            self.restore(packages=["benchmark-core"])
        self.assert_no_payloads_installed()

    def test_omitted_skipped_member_is_rejected(self):
        members = [(path, content, tarfile.REGTYPE) for path, content in self.groups["benchmark-core"].items()
                   if path != "data/raw/sequence.fasta.gz"]
        self.rewrite_archive("benchmark-core", members)
        with self.assertRaisesRegex(ValueError, "omits declared"):
            self.restore(packages=["benchmark-core"])
        self.assert_no_payloads_installed()

    def test_archive_rejects_traversal_absolute_links_duplicates_and_extras(self):
        name = "data/embeddings/protein.npz"
        cases = [
            [("../outside", b"bad", tarfile.REGTYPE)],
            [(str(self.base / "outside"), b"bad", tarfile.REGTYPE)],
            [(name, b"", tarfile.SYMTYPE)],
            [(name, b"", tarfile.LNKTYPE)],
            [(name, b"", tarfile.DIRTYPE)],
            [(name, self.payloads[name], tarfile.REGTYPE)] * 2,
            [(name, self.payloads[name], tarfile.REGTYPE), ("data/extra", b"bad", tarfile.REGTYPE)],
            [],
        ]
        for members in cases:
            self.rewrite_archive("protein-caches", members)
            with self.subTest(members=members), self.assertRaises(ValueError):
                self.restore(packages=["protein-caches"])
            self.assert_no_payloads_installed()
            self.assertFalse((self.base / "outside").exists())

    def test_skipped_member_symlink_is_rejected(self):
        name = "data/raw/sequence.fasta.gz"
        members = [(path, content, tarfile.SYMTYPE if path == name else tarfile.REGTYPE)
                   for path, content in self.groups["benchmark-core"].items()]
        self.rewrite_archive("benchmark-core", members)
        with self.assertRaisesRegex(ValueError, "non-regular"):
            self.restore(packages=["benchmark-core"])
        self.assert_no_payloads_installed()

    def test_existing_conflicting_bytes_are_preserved_before_download(self):
        path = self.target / "data/embeddings/protein.npz"
        path.parent.mkdir()
        path.write_bytes(b"local work")
        with patch.object(bundles, "_download_settings", side_effect=AssertionError("must check conflicts first")):
            with self.assertRaises(ValueError):
                bundles.restore_data(self.target)
        self.assertEqual(path.read_bytes(), b"local work")
        self.assertFalse((self.target / "data/benchmark/benchmark_final.json").exists())

    def test_symlink_destination_ancestors_are_rejected(self):
        outside = self.base / "outside-directory"
        outside.mkdir()
        (self.target / "data/embeddings").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.restore()
        self.assertEqual(list(outside.iterdir()), [])

    def test_unknown_package_is_rejected_without_download(self):
        with self.assertRaisesRegex(ValueError, "Unknown package"):
            self.restore(packages=["missing"])

    def test_remote_default_dataset_and_main_branch(self):
        hf = types.ModuleType("huggingface_hub")
        hf.hf_hub_download = Mock(side_effect=lambda **kwargs: str(self.archives / kwargs["filename"]))
        with patch.dict(sys.modules, {"huggingface_hub": hf}):
            result = bundles.restore_data(self.target, packages=["benchmark-core"])
        self.assertEqual(result["installed_files"], 3)
        self.assertEqual(hf.hf_hub_download.call_args.kwargs, {
            "repo_id": "anonymous datasource (will release)", "repo_type": "dataset",
            "filename": "benchmark-core.tar.gz", "revision": "main",
            "cache_dir": str(self.target / "local/huggingface-cache"),
        })

    def test_remote_configuration_and_revision_override(self):
        (self.target / "configs").mkdir()
        (self.target / "configs/artifacts.toml").write_text(
            '[huggingface]\nrepo_id="other/dataset"\nrevision="main"\npath_in_repo="snapshot/v1"\n')
        hf = types.ModuleType("huggingface_hub")
        hf.hf_hub_download = Mock(side_effect=lambda **kwargs: str(self.archives / Path(kwargs["filename"]).name))
        with patch.dict(sys.modules, {"huggingface_hub": hf}):
            bundles.restore_data(self.target, packages=["protein-caches"], revision="a" * 40)
        self.assertEqual(hf.hf_hub_download.call_args.kwargs["repo_id"], "other/dataset")
        self.assertEqual(hf.hf_hub_download.call_args.kwargs["revision"], "a" * 40)
        self.assertEqual(hf.hf_hub_download.call_args.kwargs["filename"], "snapshot/v1/protein-caches.tar.gz")
        self.assertEqual(bundles._download_settings(self.target, "override/data", "release/v1"),
                         ("override/data", "release/v1", "snapshot/v1"))

    def test_checked_in_defaults_and_invalid_download_settings(self):
        self.assertEqual(bundles._download_settings(ROOT, None, None), ("anonymous datasource (will release)", "main", ""))
        for revision in ("", "bad revision", "bad\x00revision"):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "revision"):
                bundles._download_settings(self.target, None, revision)
        with self.assertRaisesRegex(ValueError, "repo_id"):
            bundles._download_settings(self.target, "", "main")

    def test_atomic_install_preserves_destination_created_during_restore(self):
        name = "data/embeddings/protein.npz"
        original_link = os.link

        def concurrent_writer(source, destination):
            Path(destination).write_bytes(b"concurrent writer")
            return original_link(source, destination)

        with patch.object(bundles.os, "link", side_effect=concurrent_writer):
            with self.assertRaises(FileExistsError):
                self.restore(packages=["protein-caches"])
        self.assertEqual((self.target / name).read_bytes(), b"concurrent writer")


if __name__ == "__main__":
    unittest.main()
