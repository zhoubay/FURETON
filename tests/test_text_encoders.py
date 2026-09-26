"""Offline text recipe and cache integration tests with deterministic fake models."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.models.cache import load_cache
from fureton.text.descriptions import descriptions_sha256, write_descriptions
from fureton.text.encoders import encode_descriptions, inspect_local_encoder, load_text_encoder_recipes

try:
    import numpy as np
except ImportError:
    np = None


def local_model(path, recipe):
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"test_fixture"}')
    (path / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": recipe["max_seq_length"]}))
    if recipe["pooling"] == "mean":
        (path / "modules.json").write_text('[{"type":"sentence_transformers.models.Pooling","path":"1_Pooling"}]')
        (path / "1_Pooling").mkdir()
        (path / "1_Pooling/config.json").write_text(json.dumps({"word_embedding_dimension": recipe["dimension"],
                                                              "pooling_mode_mean_tokens": True,
                                                              "pooling_mode_cls_token": False}))
    else:
        (path / "modules.json").write_text('[{"type":"JasperTransformer.JasperTransformer"}]')
    metadata = path / ".cache/huggingface/download"
    metadata.mkdir(parents=True)
    (metadata / "config.json.metadata").write_text(recipe["paper_declared_revision"] + "\nfixture_etag\n0\n")
    return path


class FakeModel:
    default_prompt_name = None

    def __init__(self, dimension):
        self.dimension = dimension
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs, self.max_seq_length))
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, index % self.dimension] = 1
        return vectors


class RecipeTests(unittest.TestCase):
    def test_four_pinned_recipes_keep_distinct_lengths_and_native_readouts(self):
        recipes = load_text_encoder_recipes(ROOT)
        self.assertEqual(set(recipes), {"minilm", "jasper", "qzhou", "sts"})
        self.assertEqual({k: v["max_seq_length"] for k,v in recipes.items()},
                         {"minilm": 256, "jasper": 32768, "qzhou": 32768, "sts": 128})
        self.assertEqual(recipes["jasper"]["dimension"], 2048)
        self.assertEqual(recipes["qzhou"]["pooling"], "mean")
        self.assertEqual(recipes["sts"]["tokenizer"], "XLMRobertaTokenizer")
        for recipe in recipes.values():
            self.assertEqual(len(recipe["paper_declared_revision"]), 40)
            self.assertEqual(recipe["historical_revision"], "unknown")

    def test_local_download_revision_is_checked_separately(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        with tempfile.TemporaryDirectory() as tmp:
            path = local_model(Path(tmp) / "model", recipe)
            evidence = inspect_local_encoder(path, recipe)
            self.assertEqual(evidence["local_download_revision"], recipe["paper_declared_revision"])
            self.assertIn("config.json", evidence["local_config_sha256"])
            self.assertNotIn(str(path), json.dumps(evidence))
            (path / ".cache/huggingface/download/config.json.metadata").write_text("0" * 40 + "\nfixture\n0\n")
            with self.assertRaisesRegex(ValueError, "revision"):
                inspect_local_encoder(path, recipe)

    def test_local_pooling_and_length_must_match_recipe(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        with tempfile.TemporaryDirectory() as tmp:
            path = local_model(Path(tmp) / "model", recipe)
            pool = path / "1_Pooling/config.json"
            original = pool.read_text()
            value = json.loads(original); value["pooling_mode_cls_token"] = True
            pool.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "pooling"):
                inspect_local_encoder(path, recipe)
            pool.write_text(original)
            (path / "modules.json").write_text('[{"type":"sentence_transformers.models.Transformer","path":""}]')
            with self.assertRaisesRegex(ValueError, "active modules"):
                inspect_local_encoder(path, recipe)
            (path / "modules.json").write_text('[{"type":"sentence_transformers.models.Pooling","path":"1_Pooling"}]')
            (path / "sentence_bert_config.json").write_text('{"max_seq_length":128}')
            with self.assertRaisesRegex(ValueError, "length"):
                inspect_local_encoder(path, recipe)


@unittest.skipIf(np is None, "optional NumPy dependency is not installed")
class EncodingTests(unittest.TestCase):
    def test_all_four_recipes_are_local_only_sorted_and_keep_their_lengths(self):
        for name, recipe in load_text_encoder_recipes(ROOT).items():
            with self.subTest(encoder=name), tempfile.TemporaryDirectory() as tmp:
                path = local_model(Path(tmp) / "model", recipe)
                model = FakeModel(recipe["dimension"])
                factory_calls = []

                def factory(*args, **kwargs):
                    factory_calls.append((args, kwargs))
                    return model

                texts = {"B": "second description", "A": "first description"}
                ids, matrix, meta = encode_descriptions(texts, recipe, model_dir=path, model_factory=factory, batch_size=2)
                self.assertEqual(ids, ("A", "B"))
                self.assertEqual(matrix.dtype, np.float32)
                self.assertEqual(matrix.shape, (2, recipe["dimension"]))
                self.assertTrue(factory_calls[0][1]["local_files_only"])
                self.assertEqual(factory_calls[0][1]["revision"], recipe["paper_declared_revision"])
                self.assertEqual(model.calls[0][0], ["first description", "second description"])
                self.assertEqual(model.calls[0][2], recipe["max_seq_length"])
                self.assertTrue(model.calls[0][1]["normalize_embeddings"])
                self.assertEqual(meta["text_source_sha256"], descriptions_sha256(texts))
                self.assertEqual(meta["model_revision"], "unknown")
                self.assertEqual(meta["requested_revision"], recipe["paper_declared_revision"])
                self.assertNotIn(str(path), json.dumps(meta))

    def test_empty_descriptions_fail_before_model_load(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        for texts in ({}, {"A": " "}):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                encode_descriptions(texts, recipe, model_dir="missing", model_factory=lambda *a, **k: self.fail("model loaded"))

    def test_nonfinite_wrong_dimension_and_unnormalized_vectors_are_rejected(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        with tempfile.TemporaryDirectory() as tmp:
            path = local_model(Path(tmp) / "model", recipe)
            for values in (np.ones((1, 5)), np.full((1, 384), float("nan")), np.zeros((1, 384)), np.ones((1, 384))):
                model = FakeModel(384)
                model.encode = lambda *a, _values=values, **k: _values
                with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                    encode_descriptions({"A": "description"}, recipe, model_dir=path, model_factory=lambda *a, **k: model)

    def test_unrecorded_default_prompt_is_rejected(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        with tempfile.TemporaryDirectory() as tmp:
            path = local_model(Path(tmp) / "model", recipe)
            model = FakeModel(384); model.default_prompt_name = "retrieval_query"
            with self.assertRaisesRegex(ValueError, "prompt"):
                encode_descriptions({"A": "description"}, recipe, model_dir=path, model_factory=lambda *a, **k: model)

    def test_configuration_changed_during_encoding_is_rejected(self):
        recipe = load_text_encoder_recipes(ROOT)["minilm"]
        with tempfile.TemporaryDirectory() as tmp:
            path = local_model(Path(tmp) / "model", recipe)
            model = FakeModel(384)
            original_encode = model.encode

            def changing_encode(*args, **kwargs):
                result = original_encode(*args, **kwargs)
                (path / "config.json").write_text('{"model_type":"changed"}')
                return result

            model.encode = changing_encode
            with self.assertRaisesRegex(ValueError, "changed"):
                encode_descriptions({"A": "description"}, recipe, model_dir=path, model_factory=lambda *a, **k: model)


@unittest.skipIf(np is None, "optional NumPy dependency is not installed")
class EncoderCLITests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("embed_descriptions_fixture", ROOT / "scripts/embed_descriptions.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)

    def checkout(self, root):
        (root / "configs").mkdir()
        (root / "configs/project.toml").write_text('[project]\nname = "FURETON"\n')
        (root / "pyproject.toml").write_text('[project]\nname = "test"\n')
        (root / "configs/methods.json").write_text('{"methods":[]}')
        (root / "configs/text_encoders.json").write_bytes((ROOT / "configs/text_encoders.json").read_bytes())
        (root / "configs/text_methods.json").write_text(json.dumps({"schema_version": "1.0", "methods": [
            {"id": "evolla_minilm", "encoder_id": "minilm"}]}))
        (root / "accessions.txt").write_text("A\nB\n")
        return ["--project-root", str(root), "--method", "evolla_minilm", "--accessions", "accessions.txt"]

    def test_preview_and_missing_coverage_do_not_load_model_or_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args = self.checkout(root)
            method = {"id": "evolla_minilm", "family": "text"}
            with patch.object(self.cli, "get_method", return_value=method), patch.object(self.cli, "encode_descriptions", side_effect=AssertionError("model load")):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(self.cli.main(args), 0)
                write_descriptions(root / "texts.jsonl", {"A": "description"})
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.cli.main(args + ["--build", "--texts", "texts.jsonl", "--model-dir", "missing"])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.cli.main(args + ["--build", "--output", "data/embeddings/forbidden.npz"])
            self.assertFalse((root / "local").exists())

    def test_complete_encoding_canonicalizes_alias_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args = self.checkout(root)
            args[args.index("--method") + 1] = "evolla_10B_dpo_all-MiniLM-L6-v2"
            write_descriptions(root / "texts.jsonl", {"B": "second", "A": "first"})
            recipe = load_text_encoder_recipes(ROOT)["minilm"]
            local_model(root / "model", recipe)
            method = {"id": "evolla_minilm", "family": "text"}

            def fake_encode(*args, **kwargs):
                return encode_descriptions(*args, **kwargs, model_factory=lambda *a, **k: FakeModel(384))

            args += ["--build", "--texts", "texts.jsonl", "--model-dir", "model"]
            with patch.object(self.cli, "get_method", return_value=method), patch.object(self.cli, "encode_descriptions", side_effect=fake_encode):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(self.cli.main(args), 0)
                cache = load_cache(root / "local/text/embeddings.npz", expected_method="evolla_minilm")
                self.assertEqual(cache.accessions, ("A", "B"))
                self.assertEqual(cache.metadata["encoder_id"], "minilm")
                self.assertNotIn(str(root), json.dumps(cache.metadata))
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.cli.main(args)

    def test_source_changed_during_encoding_cannot_be_bound_to_old_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args = self.checkout(root)
            write_descriptions(root / "texts.jsonl", {"A": "first", "B": "second"})
            method = {"id": "evolla_minilm", "family": "text"}

            def changing_encode(*args, **kwargs):
                (root / "texts.jsonl").write_text('{"accession":"A","description":"changed"}\n')
                return ("A", "B"), np.eye(2, 384, dtype=np.float32), {"pooling": "mean"}

            with patch.object(self.cli, "get_method", return_value=method), patch.object(self.cli, "encode_descriptions", side_effect=changing_encode):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.cli.main(args + ["--build", "--texts", "texts.jsonl", "--model-dir", "model"])
            self.assertFalse((root / "local").exists())


if __name__ == "__main__":
    unittest.main()
