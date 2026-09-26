"""Authenticated training prefixes, split isolation, and fixed feature coverage."""
import copy
import io
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data.artifacts import sha256_file
from fureton.data.benchmark_stream import BenchmarkReader
from fureton.models.cache import write_cache
from fureton.train import data
from fureton.train.registry import get_training_recipe


@unittest.skipUnless(importlib.util.find_spec("numpy"), "cache dependency NumPy is optional")
class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "configs").mkdir()
        (self.root / "pyproject.toml").write_text('[project]\nname="fixture"\n')
        (self.root / "configs/project.toml").write_text('[project]\nname="FURETON"\n')
        shutil.copyfile(ROOT / "configs/methods.json", self.root / "configs/methods.json")
        self.methods = {m["id"]: m for m in json.loads((self.root / "configs/methods.json").read_text())["methods"]}
        self.recipe = json.loads((ROOT / "configs/training.json").read_text())
        self.recipe["protocol"] = "custom-frozen-backbone-infonce-v1"
        self.recipe["training"].update(epochs=2, batch_size=2, samples_per_epoch=4)
        self.recipe["expected"] = {"pool_size": 8, "train_size": 4, "val_size": 2, "test_size": 2,
                                   "train_positive_pairs": 2, "validation_positive_pairs": 2}
        self.write_recipe()
        self.split = {"train": ["D", "B", "A", "C"], "val": ["V2", "V1"], "test": ["X2", "X1"]}
        self.ids = ("X2", "B", "A", "V2", "D", "X1", "C", "V1")
        def relation(query, candidate, aspect="MF"):
            return {"query": query, "candidate": candidate, "shared": {aspect: ["GO:0000001"]}}
        self.document = {"version": "final", "config": {"ic_threshold": 3.0}, "split": copy.deepcopy(self.split),
                         "pairs": {"train": [relation("A", "B"), relation("C", "D")],
                                   "val": [relation("V1", "A"), relation("V2", "C", "BP")],
                                   "test": [relation("X1", "A"), relation("X2", "V2", "CC")]},
                         "stats": {"n_pairs": {"train": 2, "val": 2, "test": 2}}}
        self.benchmark = self.root / self.recipe["inputs"]["benchmark"]
        self.split_path = self.root / self.recipe["inputs"]["split"]
        self.benchmark.parent.mkdir(parents=True)
        self.benchmark.write_text(json.dumps(self.document))
        self.split_path.write_text(json.dumps(self.split))
        base = self.methods["esm2_8M"]
        self.make_cache(base["cache_path"], base["cache_metadata_path"], "esm2_8M", self.ids)
        self.registered_names = [base["cache_path"], base["cache_metadata_path"], *self.recipe["inputs"].values()]
        self.write_manifest()

    def write_recipe(self):
        (self.root / "configs/training.json").write_text(json.dumps(self.recipe))

    def write_manifest(self):
        rows = [{"path": name, "availability": "local", "sha256": sha256_file(self.root / name),
                 "size_bytes": (self.root / name).stat().st_size} for name in self.registered_names]
        (self.root / "MANIFEST.json").write_text(json.dumps({"artifacts": rows}))

    def save_document(self):
        self.benchmark.write_text(json.dumps(self.document))
        self.write_manifest()

    def make_cache(self, name, metadata_name, method_id, ids):
        base = self.methods[method_id]
        width = base["embedding_dimension"]
        return write_cache(self.root / name, ids, self.np.ones((len(ids), width), dtype=self.np.float32),
                           {"method_id": method_id, "pooling": base["pooling"], "special_token_policy": base["special_token_policy"]},
                           metadata_path=self.root / metadata_name)

    def load(self, **kwargs):
        return data.load_training_inputs(self.root, "esm2_8M_ft", **kwargs)

    def test_training_graph_and_validation_gallery_are_disjoint_from_test(self):
        with patch.object(data, "load_evaluation_labels", wraps=data.load_evaluation_labels) as loader:
            loaded = self.load()
            loader.assert_not_called()
            self.assertEqual(loaded["cache"].accessions, self.ids)
            graph = loaded["graph"]
            self.assertEqual(graph.accessions, ("A", "B", "C", "D"))
            self.assertEqual(graph.stats["positive_relation_count"], 2)
            self.assertEqual(graph.stats["directed_adjacency_count"], 4)
            self.assertEqual(graph.neighbors(0).tolist(), [1])
            self.assertEqual(graph.neighbors(1).tolist(), [0])
            labels = loaded["validation_labels"]
            self.assertEqual(labels.queries, ("V1", "V2"))
            self.assertEqual(labels.gallery, ("A", "B", "C", "D"))
            self.assertEqual(labels.positives["V1"]["ALL"], frozenset(("A",)))
            test = loaded["test_label_loader"]()
            self.assertEqual(test.queries, ("X1", "X2"))
            self.assertEqual(test.gallery, ("A", "B", "C", "D", "V1", "V2"))
            loader.assert_called_once()
            with self.assertRaisesRegex(ValueError, "only once"):
                loaded["test_label_loader"]()

    def test_prefix_does_not_decode_malformed_test_suffix(self):
        source = self.benchmark.read_text().replace('"test": [{"query": "X1"', '"test": [INVALID', 1)
        self.assertIn('[INVALID', source)
        self.benchmark.write_text(source); self.write_manifest()
        loaded = self.load()
        self.assertEqual(loaded["graph"].pair_count, 2)
        with self.assertRaisesRegex(ValueError, "Invalid or truncated"):
            loaded["test_label_loader"]()

    def test_full_file_hash_is_verified_before_any_relation_decode(self):
        self.benchmark.write_text(self.benchmark.read_text() + " ")
        with patch.object(data.BenchmarkReader, "pairs", side_effect=AssertionError("relation decoded")):
            with self.assertRaisesRegex(ValueError, "size"):
                self.load()

    def test_changed_source_during_prefix_read_is_rejected(self):
        original = data.BenchmarkReader.pairs
        benchmark = self.benchmark
        def mutate(reader, **kwargs):
            for index, pair in enumerate(original(reader, **kwargs)):
                yield pair
                if index == 0:
                    benchmark.write_text(benchmark.read_text() + " ")
        with patch.object(data.BenchmarkReader, "pairs", mutate), self.assertRaisesRegex(ValueError, "Input changed"):
            self.load()

    def test_changed_source_before_test_is_rejected_without_decoding_test(self):
        loaded = self.load()
        self.benchmark.write_text(self.benchmark.read_text() + " ")
        with patch.object(data, "load_evaluation_labels", side_effect=AssertionError("test decoded")):
            with self.assertRaisesRegex(ValueError, "Input changed"):
                loaded["test_label_loader"]()

    def test_changed_source_during_test_loading_is_rejected(self):
        loaded = self.load()
        original = data.load_evaluation_labels
        def mutate(*args):
            result = original(*args)
            self.benchmark.write_text(self.benchmark.read_text() + " ")
            return result
        with patch.object(data, "load_evaluation_labels", side_effect=mutate), self.assertRaisesRegex(ValueError, "Input changed"):
            loaded["test_label_loader"]()

    def test_missing_or_extra_features_never_shrink_the_fixed_pool(self):
        for index, ids in enumerate((self.ids[:-1], self.ids + ("EXTRA",))):
            name = f"local/cache-{index}.npz"; metadata = f"local/cache-{index}.metadata.json"
            self.make_cache(name, metadata, "esm2_8M", ids)
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "complete fixed protein pool"):
                self.load(backbone_cache=name)

    def test_missing_saprot_features_are_explicitly_rejected(self):
        self.make_cache("local/saprot.npz", "local/saprot.metadata.json", "saprot_35M", self.ids[:-1])
        with self.assertRaisesRegex(ValueError, "missing=1"):
            data.load_training_inputs(self.root, "saprot_35M_ft", backbone_cache="local/saprot.npz")

    def test_backbone_override_identity_and_location_are_checked(self):
        self.make_cache("local/wrong.npz", "local/wrong.metadata.json", "saprot_35M", self.ids)
        with self.assertRaisesRegex(ValueError, "method identity"):
            self.load(backbone_cache="local/wrong.npz")
        with self.assertRaisesRegex(ValueError, "requires a backbone cache"):
            self.load(backbone_metadata="local/metadata.json")
        with self.assertRaisesRegex(ValueError, "under local"):
            self.load(backbone_cache=self.methods["esm2_8M"]["cache_path"])

    def test_split_overlap_duplicates_missing_ids_and_wrong_counts_fail(self):
        variants = []
        value = copy.deepcopy(self.split); value["val"][0] = "A"; variants.append(value)
        value = copy.deepcopy(self.split); value["train"][0] = value["train"][1]; variants.append(value)
        value = copy.deepcopy(self.split); value["test"] = []; variants.append(value)
        value = copy.deepcopy(self.split); value["test"][0] = "bad id"; variants.append(value)
        value = copy.deepcopy(self.split); value["test"].append("NEW"); variants.append(value)
        variants.append(None)
        for value in variants:
            self.split_path.write_text(json.dumps(value)); self.write_manifest()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load()

    def test_training_and_validation_edges_cannot_cross_split(self):
        original = copy.deepcopy(self.document)
        cases = [("train", "query", "V1"), ("train", "candidate", "X1"),
                 ("val", "query", "X1"), ("val", "candidate", "V2")]
        for stage, field, value in cases:
            self.document = copy.deepcopy(original)
            self.document["pairs"][stage][0][field] = value
            self.save_document()
            with self.subTest(stage=stage, field=field), self.assertRaisesRegex(ValueError, "split"):
                self.load()

    def test_pair_order_duplicates_self_edges_and_shared_terms_are_validated(self):
        original = copy.deepcopy(self.document)
        mutations = [lambda d: d["pairs"]["train"].reverse(),
                     lambda d: d["pairs"]["train"].__setitem__(1, copy.deepcopy(d["pairs"]["train"][0])),
                     lambda d: d["pairs"]["train"][0].update(candidate="A"),
                     lambda d: d["pairs"]["train"][0].update(shared={}),
                     lambda d: d["pairs"]["val"][0].update(shared={"ALL": ["GO:0000001"]}),
                     lambda d: d["pairs"]["val"][0].update(shared={"MF": []}),
                     lambda d: d["pairs"]["val"][0].update(shared={"MF": ["GO:0000001", "GO:0000001"]}),
                     lambda d: d["pairs"]["val"][0].update(shared={"MF": ["GO:0000002", "GO:0000001"]}),
                     lambda d: d["pairs"]["val"][0].update(extra=True)]
        for mutation in mutations:
            self.document = copy.deepcopy(original); mutation(self.document); self.save_document()
            with self.subTest(document=self.document["pairs"]), self.assertRaises(ValueError):
                self.load()

    def test_incorrect_relation_counts_and_embedded_split_are_rejected(self):
        self.document["pairs"]["train"].pop(); self.save_document()
        with self.assertRaisesRegex(ValueError, "relation counts"):
            self.load()
        self.document["pairs"]["train"].append({"query": "C", "candidate": "D", "shared": {"CC": ["GO:0000001"]}})
        self.document["split"]["test"][0] = "UNRELATED"; self.save_document()
        with self.assertRaisesRegex(ValueError, "accession split"):
            self.load()

    def test_prefix_requires_metadata_and_preserves_full_reader_validation(self):
        document = {key: self.document[key] for key in ("pairs", "version", "config", "split", "stats")}
        self.assertEqual(len(list(BenchmarkReader(io.StringIO(json.dumps(document))).pairs())), 6)
        with self.assertRaisesRegex(ValueError, "requires version/config/split"):
            list(BenchmarkReader(io.StringIO(json.dumps(document))).pairs(stop_after="val"))
        for chunk in (1, 3, 17, 65536):
            for stage, count in (("train", 2), ("val", 4)):
                with self.subTest(chunk=chunk, stage=stage):
                    reader = BenchmarkReader(io.StringIO(json.dumps(self.document)), chunk_size=chunk)
                    parsed = list(reader.pairs(stop_after=stage))
                    self.assertEqual(len(parsed), count)
                    self.assertNotIn("test", {s for s, _ in parsed})
        with self.assertRaisesRegex(ValueError, "only after train or val"):
            list(BenchmarkReader(io.StringIO(json.dumps(self.document))).pairs(stop_after="test"))

    def test_formal_parameters_counts_and_input_paths_cannot_be_relabelled(self):
        self.recipe["protocol"] = "frozen-backbone-infonce-v1"; self.write_recipe()
        with self.assertRaisesRegex(ValueError, "custom experiment"):
            get_training_recipe(self.root, "esm2_8M_ft")
        self.recipe = json.loads((ROOT / "configs/training.json").read_text())
        self.recipe["inputs"]["benchmark"] = "local/benchmark.json"; self.write_recipe()
        with self.assertRaisesRegex(ValueError, "custom experiment"):
            get_training_recipe(self.root, "esm2_8M_ft")
        self.recipe["protocol"] = "custom-frozen-backbone-infonce-v1"; self.write_recipe()
        self.assertEqual(get_training_recipe(self.root, "esm2_8M_ft")["inputs"]["benchmark"], "local/benchmark.json")

    def test_recipe_rejects_wrong_model_binding_readout_and_test_selection(self):
        original = copy.deepcopy(self.recipe)
        variants = []
        value = copy.deepcopy(original); value["methods"]["esm2_8M_ft"]["backbone_id"] = "esm2_35M"; variants.append(value)
        value = copy.deepcopy(original); value["architecture"]["hidden_dim"] = 256; variants.append(value)
        value = copy.deepcopy(original); value["architecture"]["layer_norm"] = 1; variants.append(value)
        value = copy.deepcopy(original); value["selection"]["split"] = "test"; variants.append(value)
        value = copy.deepcopy(original); value["sampling"]["unique_endpoints_per_batch"] = False; variants.append(value)
        value = copy.deepcopy(original); value["training"]["head_lr"] = True; variants.append(value)
        value = copy.deepcopy(original); value["training"]["unknown"] = 1; variants.append(value)
        for value in variants:
            self.recipe = value; self.write_recipe()
            with self.subTest(recipe=value), self.assertRaises(ValueError):
                get_training_recipe(self.root, "esm2_8M_ft")
        with self.assertRaisesRegex(ValueError, "only the eight"):
            get_training_recipe(self.root, "esm2_8M")


if __name__ == "__main__":
    unittest.main()
