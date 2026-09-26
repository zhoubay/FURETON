"""Portable cache integrity and method registration on tiny synthetic data."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.models.cache import _portable, load_cache, write_cache
from fureton.models.registry import get_method, load_registry

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class RegistryTests(unittest.TestCase):
    def test_frozen_catalogue_counts_aliases_and_checkpoint_links(self):
        methods = load_registry(ROOT)["methods"]
        self.assertTrue(_portable(load_registry(ROOT)))
        self.assertEqual(len(methods), 35)
        self.assertEqual(sum(m["scope"] == "primary" for m in methods), 32)
        self.assertEqual(sum(m["family"] != "text" and m["supervision"] == "zero_shot_or_control" for m in methods), 19)
        self.assertEqual(sum(m["family"] != "text" and m["supervision"] == "zero_shot_or_control" and bool(m["cache_path"]) for m in methods), 16)
        for method in methods:
            self.assertEqual(get_method(ROOT, method["id"]), method)
            for alias in method["aliases"]:
                self.assertEqual(get_method(ROOT, alias), method)
            if method["supervision"] == "adapted_train_relations":
                self.assertTrue(method["checkpoint_path"])


@unittest.skipUnless(HAS_NUMPY, "optional NumPy dependency")
class CacheTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "tiny.npz"
        self.rows = np.array([[1, 2], [3, 4]], dtype=np.float32)
        self.meta = {"method_id": "tiny", "pooling": "mean"}

    def tearDown(self):
        self.temp.cleanup()

    def test_roundtrip_preserves_bytes_dtype_row_order_and_unknowns(self):
        metadata = write_cache(self.path, ["B", "A"], self.rows, self.meta)
        loaded = load_cache(self.path, expected_method="tiny")
        self.assertEqual(loaded.accessions, ("B", "A"))
        self.assertEqual(loaded.embeddings.dtype, self.rows.dtype)
        self.assertEqual(loaded.embeddings.tobytes(), self.rows.tobytes())
        self.assertEqual(metadata["generation_commit"], "unknown")
        self.assertEqual(metadata["model_revision"], "unknown")
        with self.np.load(self.path, allow_pickle=False) as archive:
            self.assertEqual(archive["accs"].dtype.kind, "U")
        with self.assertRaises(ValueError):
            write_cache(self.path, ["B", "A"], self.rows, self.meta)

    def test_tampered_file_metadata_and_method_are_rejected(self):
        write_cache(self.path, ["B", "A"], self.rows, self.meta)
        sidecar = self.path.with_suffix(".metadata.json")
        original = sidecar.read_bytes()
        for key, value in (("dimension", 3), ("dtype", "float64"), ("accessions_sha256", "0" * 64), ("embedding_array_sha256", "0" * 64), ("cache_file", "elsewhere.npz")):
            changed = json.loads(original); changed[key] = value
            sidecar.write_text(json.dumps(changed))
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_cache(self.path)
        sidecar.write_bytes(original)
        with self.assertRaises(ValueError):
            load_cache(self.path, expected_method="other")
        self.path.write_bytes(self.path.read_bytes() + b"tampered")
        with self.assertRaises(ValueError):
            load_cache(self.path)

    def test_invalid_arrays_or_nonportable_metadata_never_install(self):
        for ids, rows in ((["A", "A"], self.rows), (["A", "B"], [[0., 0.], [1., 2.]]), (["A", "B"], [[float("nan"), 1.], [1., 2.]]), (["A"], self.rows), (["A", "B"], [[1, 2], [3, 4]])):
            with self.subTest(ids=ids, rows=rows), self.assertRaises(ValueError):
                write_cache(self.path, ids, rows, self.meta)
            self.assertFalse(self.path.exists())
        for extra in ({"source": "/private/weights"}, {"pooling": 123}, {"schema_version": "999"}, {"nested": {"file": "C:/private/cache"}}, {"note": "loaded from /private/model"}, {"/private/model": "x"}, {"score": float("nan")}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                write_cache(self.path, ["A", "B"], self.rows, {**self.meta, **extra})
            self.assertFalse(self.path.exists())

    def test_sidecar_install_failure_rolls_back_new_cache(self):
        with patch("fureton.models.cache.install_bytes", side_effect=OSError("fixture failure")):
            with self.assertRaises(OSError):
                write_cache(self.path, ["A", "B"], self.rows, self.meta)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
