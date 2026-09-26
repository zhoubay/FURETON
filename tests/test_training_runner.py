"""Epoch continuation, validation-only selection and deferred test evaluation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AVAILABLE = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("torch") is not None


@unittest.skipUnless(AVAILABLE, "optional NumPy and PyTorch training runtime")
class TrainingRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        import numpy as np
        from fureton.eval.evaluator import EvaluationLabels
        from fureton.models.cache import EmbeddingCache
        from fureton.train.sampling import PositivePairGraph
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train = tuple(f"T{i}" for i in range(8))
        self.val = ("V0", "V1")
        self.test = ("X0", "X1")
        ids = self.train + self.val + self.test
        matrix = np.random.default_rng(123).normal(size=(len(ids), 320)).astype(np.float32)
        self.original = matrix.copy()
        self.cache = EmbeddingCache(ids, matrix, {"method_id": "esm2_8M"})
        self.graph = PositivePairGraph(self.train, [(self.train[i], self.train[i + 1]) for i in range(0, 8, 2)])
        def labels(split, queries, gallery):
            positives = {q: {aspect: frozenset((gallery[index],)) for aspect in ("MF", "BP", "CC", "ALL")}
                         for index, q in enumerate(queries)}
            return EvaluationLabels(split, queries, tuple(sorted(gallery)), positives, {})
        self.val_labels = labels("val", self.val, self.train)
        self.test_labels = labels("test", self.test, self.train + self.val)
        self.config = {"epochs": 3, "batch_size": 2, "samples_per_epoch": 6, "seed": 42,
                       "head_lr": 0.001, "temperature_lr": 0.0001, "weight_decay": 0.0001,
                       "temperature": 0.07, "grad_clip": 1.0, "projection_batch_size": 4,
                       "protocol": "custom-frozen-backbone-infonce-v1"}
        self.identities = {key: str(index) * 64 for index, key in enumerate((
            "backbone_cache_sha256", "backbone_accessions_sha256", "benchmark_sha256", "split_sha256"), start=1)}
        self.method = {"id": "esm2_8M_ft", "supervision": "adapted_train_relations"}
        self.backbone = {"id": "esm2_8M"}
        self.test_calls = 0

    def tearDown(self):
        self.temp.cleanup()

    def loader(self):
        self.test_calls += 1
        return self.test_labels

    def run_training(self, directory, **overrides):
        from fureton.train.runner import train_on_data
        args = dict(graph=self.graph, cache=self.cache, validation_labels=self.val_labels,
                    test_label_loader=self.loader, config=self.config, output_dir=self.root / directory,
                    method=self.method, backbone=self.backbone, identities=self.identities)
        args.update(overrides)
        return train_on_data(**args)

    def checkpoint(self, directory, epoch):
        from fureton.train.checkpoints import load_checkpoint
        return load_checkpoint(self.root / directory / "checkpoints" / f"epoch-{epoch:04d}.pt", resume=True)

    def test_selection_precedes_single_test_and_backbone_is_unchanged(self):
        import numpy as np
        import torch
        states = []
        maps = iter((0.8, 0.2, 0.7))
        def evaluator(model, cache, labels, **kwargs):
            if labels.split_name == "val":
                self.assertEqual(self.test_calls, 0)
                states.append({k: v.detach().clone() for k, v in model.head.state_dict().items()})
                score = next(maps)
            else:
                self.assertEqual(self.test_calls, 1)
                for name, value in model.head.state_dict().items():
                    self.assertTrue(torch.equal(value, states[0][name]))
                self.assertTrue((self.root / "selection" / "selection.json").is_file())
                score = 0.4
            return {"results": {"ALL": {"metrics": {"MAP": score}}}}
        report = self.run_training("selection", evaluate_fn=evaluator)
        self.assertEqual(report["best_epoch"], 1)
        self.assertEqual(report["test_evaluations"], 1)
        self.assertEqual(self.test_calls, 1)
        self.assertTrue(np.array_equal(self.cache.embeddings, self.original))
        self.assertEqual(len(list((self.root / "selection/checkpoints").glob("*.pt"))), 3)
        cp = self.checkpoint("selection", 3)
        self.assertEqual(cp["metadata"]["global_step"], 9)
        self.assertEqual(cp["scheduler_state"]["last_epoch"], 9)
        self.assertEqual(cp["scheduler_state"]["T_max"], 9)
        self.assertEqual([g["weight_decay"] for g in cp["optimizer_state"]["param_groups"]], [0.0001, 0.0001])
        with self.assertRaises(FileExistsError):
            self.run_training("selection")

    def test_epoch_resume_matches_uninterrupted_parameters_and_optimizer(self):
        import torch
        self.run_training("whole")
        self.test_calls = 0
        partial = self.run_training("partial", stop_after_epoch=1)
        self.assertEqual(partial["test_evaluations"], 0)
        self.assertEqual(self.test_calls, 0)
        self.assertFalse((self.root / "partial/test_started.json").exists())
        resumed = self.run_training("resumed", resume=self.root / "partial/checkpoints/epoch-0001.pt")
        self.assertEqual(resumed["test_evaluations"], 1)
        a, b = self.checkpoint("whole", 3), self.checkpoint("resumed", 3)
        for name in a["head_state"]:
            self.assertTrue(torch.equal(a["head_state"][name], b["head_state"][name]), name)
        self.assertTrue(torch.equal(a["log_temp"], b["log_temp"]))
        self.assertEqual(a["scheduler_state"], b["scheduler_state"])
        self.assertEqual(a["metadata"]["history"], b["metadata"]["history"])
        for index, state in a["optimizer_state"]["state"].items():
            for key, value in state.items():
                self.assertTrue(torch.equal(value, b["optimizer_state"]["state"][index][key]))
        self.assertTrue(torch.equal(a["rng_state"]["torch"], b["rng_state"]["torch"]))

    def test_nonbest_resume_restores_earlier_selection(self):
        import torch
        snapshots = {}
        calls = 0
        def evaluator(model, cache, labels, **kwargs):
            nonlocal calls
            if labels.split_name == "val":
                calls += 1
                snapshots[calls] = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
                score = (0.9, 0.5, 0.4)[calls - 1]
            else:
                for name, value in model.head.state_dict().items():
                    self.assertTrue(torch.equal(value, snapshots[1][name]))
                score = 0.2
            return {"results": {"ALL": {"metrics": {"MAP": score}}}}
        self.run_training("early", stop_after_epoch=2, evaluate_fn=evaluator)
        report = self.run_training("continue", resume=self.root / "early/checkpoints/epoch-0002.pt", evaluate_fn=evaluator)
        self.assertEqual(report["best_epoch"], 1)
        self.assertTrue((self.root / "continue/checkpoints/epoch-0001.pt").is_file())

    def test_resume_rejects_input_config_changes_and_completed_run(self):
        self.run_training("source", stop_after_epoch=1)
        cp = self.root / "source/checkpoints/epoch-0001.pt"
        with self.assertRaisesRegex(ValueError, "input identity"):
            self.run_training("bad-input", resume=cp, identities={**self.identities, "benchmark_sha256": "a" * 64})
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.run_training("bad-config", resume=cp, config={**self.config, "seed": 43})
        self.assertFalse((self.root / "bad-input").exists())
        self.run_training("completed")
        with self.assertRaisesRegex(ValueError, "already started final test"):
            self.run_training("bad-completed", resume=self.root / "completed/checkpoints/epoch-0001.pt")

    def test_resume_rejects_changed_validation_evaluator_identity(self):
        from unittest.mock import patch
        from fureton.train.runner import _code_identity
        self.run_training("evaluator-source", stop_after_epoch=1)
        checkpoint = self.root / "evaluator-source/checkpoints/epoch-0001.pt"
        commit, identities = _code_identity()
        required = {"src/fureton/eval/evaluator.py", "src/fureton/eval/ranking.py", "src/fureton/eval/metrics.py",
                    "src/fureton/data/benchmark_stream.py", "src/fureton/data/artifacts.py",
                    "src/fureton/models/cache.py", "src/fureton/models/registry.py", "src/fureton/paths.py"}
        self.assertTrue(required <= identities.keys())
        changed = {**identities, "src/fureton/eval/evaluator.py": "f" * 64}
        with patch("fureton.train.runner._code_identity", return_value=(commit, changed)):
            with self.assertRaisesRegex(ValueError, "implementation identities"):
                self.run_training("different-evaluator", resume=checkpoint)
        self.assertEqual(self.test_calls, 0)
        self.assertFalse((self.root / "different-evaluator").exists())

    def test_missing_training_cache_and_wrong_split_fail_before_output(self):
        from dataclasses import replace
        from fureton.models.cache import EmbeddingCache
        missing = EmbeddingCache(self.cache.accessions[1:], self.cache.embeddings[1:], self.cache.metadata)
        with self.assertRaisesRegex(ValueError, "complete train/validation"):
            self.run_training("missing", cache=missing)
        with self.assertRaisesRegex(ValueError, "validation labels"):
            self.run_training("wrong-split", validation_labels=replace(self.val_labels, split_name="test"))
        self.assertEqual(self.test_calls, 0)
        self.assertFalse((self.root / "missing").exists())

    def test_invalid_validation_metric_never_loads_test(self):
        def evaluator(*args, **kwargs):
            return {"results": {"ALL": {"metrics": {"MAP": None}}}}
        with self.assertRaisesRegex(ValueError, "nonempty finite"):
            self.run_training("invalid-metric", evaluate_fn=evaluator)
        self.assertEqual(self.test_calls, 0)
        self.assertFalse((self.root / "invalid-metric/test_started.json").exists())


    def cli_fixture(self):
        import json
        import shutil
        from fureton.models.cache import write_cache
        (self.root / "configs").mkdir()
        (self.root / "local").mkdir()
        for name in ("pyproject.toml", "configs/project.toml", "configs/methods.json", "configs/training.json"):
            shutil.copyfile(ROOT / name, self.root / name)
        (self.root / "MANIFEST.json").write_text(json.dumps({"snapshot_id": "fixture", "artifacts": []}))
        split = {"train": list(self.train), "val": list(self.val), "test": list(self.test)}
        def pair(q, c):
            return {"query": q, "candidate": c, "shared": {"MF": ["GO:toy"]}}
        benchmark = {"version": "final", "config": {}, "split": split,
                     "pairs": {"train": [pair(self.train[i], self.train[i + 1]) for i in range(0, 8, 2)],
                               "val": [pair(self.val[i], self.train[i]) for i in range(2)],
                               "test": [pair(self.test[i], self.train[i]) for i in range(2)]}, "stats": {}}
        (self.root / "local/benchmark.json").write_text(json.dumps(benchmark))
        (self.root / "local/split.json").write_text(json.dumps(split))
        config = json.loads((ROOT / "configs/training.json").read_text())
        config["protocol"] = "custom-frozen-backbone-infonce-v1"
        config["training"] = {key: value for key, value in self.config.items() if key != "protocol"}
        config["training"]["epochs"] = 1
        config["expected"] = {"pool_size": 12, "train_size": 8, "val_size": 2, "test_size": 2,
                              "train_positive_pairs": 4, "validation_positive_pairs": 2}
        config["inputs"] = {"benchmark": "local/benchmark.json", "split": "local/split.json"}
        (self.root / "local/training.json").write_text(json.dumps(config))
        write_cache(self.root / "local/base.npz", self.cache.accessions, self.cache.embeddings,
                    {"method_id": "esm2_8M", "pooling": "mean",
                     "special_token_policy": "all_nonpadding_tokens_including_bos_eos"})

    def invoke(self, script, arguments):
        import contextlib
        import io
        import json
        spec = importlib.util.spec_from_file_location("runner_cli_test_" + script, ROOT / "scripts" / script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = module.main(["--project-root", str(self.root), *arguments])
        return code, json.loads(stream.getvalue())

    def test_public_cli_custom_training_projection_and_cached_evaluation(self):
        import json
        self.cli_fixture()
        common = ["--method", "esm2_8M_ft", "--config", "local/training.json",
                  "--backbone-cache", "local/base.npz"]
        code, report = self.invoke("train_projection.py", [*common, "--output-dir", "local/run"])
        self.assertEqual(code, 0, report)
        self.assertFalse((self.root / "local/run").exists())
        self.assertFalse(report["will_read_payloads"])
        code, report = self.invoke("train_projection.py", [*common, "--output-dir", "local/run", "--execute"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["training_protocol"], "custom-frozen-backbone-infonce-v1")
        code, report = self.invoke("project_embeddings.py", [*common, "--checkpoint", "local/run/checkpoints/epoch-0001.pt",
                                  "--output", "local/projected.npz", "--execute"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["dimension"], 128)
        self.assertEqual(report["accession_count"], 12)
        metadata = json.loads((self.root / "local/projected.metadata.json").read_text())
        self.assertEqual(metadata["backbone_cache_path"], "local/base.npz")
        self.assertEqual(metadata["training_config_path"], "local/training.json")
        from fureton.train.checkpoints import load_checkpoint, write_checkpoint
        invalid = load_checkpoint(self.root / "local/run/checkpoints/epoch-0001.pt")
        invalid["metadata"]["input_hashes"]["method_registry_sha256"] = "f" * 64
        write_checkpoint(self.root / "local/wrong-registry.pt", invalid)
        code, report = self.invoke("project_embeddings.py", [*common, "--checkpoint", "local/wrong-registry.pt",
                                  "--output", "local/projected-wrong-registry.npz", "--execute"])
        self.assertEqual(code, 1, report)
        self.assertIn("method registry", report["error"])
        self.assertFalse((self.root / "local/projected-wrong-registry.npz").exists())
        code, report = self.invoke("evaluate.py", ["--method", "esm2_8M_ft", "--benchmark", "local/benchmark.json",
                                  "--emb-cache", "local/projected.npz", "--output", "local/evaluated.json"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["pool_size"], 10)
        changed = json.loads((self.root / "local/training.json").read_text())
        changed["training"]["seed"] = 43
        (self.root / "local/different-training.json").write_text(json.dumps(changed))
        code, report = self.invoke("project_embeddings.py", ["--method", "esm2_8M_ft",
            "--config", "local/different-training.json", "--backbone-cache", "local/base.npz",
            "--checkpoint", "local/run/checkpoints/epoch-0001.pt", "--output", "local/wrong-protocol.npz", "--execute"])
        self.assertEqual(code, 1, report)
        self.assertIn("training configuration", report["error"])
        self.assertFalse((self.root / "local/wrong-protocol.npz").exists())

    def test_cli_preview_and_protected_outputs_require_no_payload(self):
        from unittest.mock import patch
        self.cli_fixture()
        (self.root / "local/base.npz").unlink()
        for script, options in (("train_projection.py", ["--output-dir", "local/preview"]),
                                ("project_embeddings.py", ["--output", "local/preview.npz"])):
            with patch("fureton.train.data.load_backbone_inputs", side_effect=AssertionError("preview read payload")), \
                 patch("fureton.train.data.load_training_inputs", side_effect=AssertionError("preview read payload")):
                code, report = self.invoke(script, ["--method", "esm2_8M_ft", *options])
                self.assertEqual(code, 0, report)
                self.assertFalse(report["will_read_payloads"])
        code, report = self.invoke("train_projection.py", ["--method", "esm2_8M_ft", "--output-dir", "data/bad", "--execute"])
        self.assertEqual(code, 1)
        self.assertIn("local/", report["error"])
        self.assertFalse((self.root / "data").exists())


if __name__ == "__main__":
    unittest.main()
