"""Projection checkpoint identities, continuation states, and no-clobber IO."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.train.checkpoints import (architecture, capture_rng_state, load_checkpoint, restore_rng_state,
                                       validate_checkpoint, validate_repository_checkpoint, write_checkpoint)

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "training dependency PyTorch is optional")
class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "checkpoint.pt"
        self.metadata = {
            "method_id": "esm2_8M_ft", "backbone_id": "esm2_8M", "architecture": architecture(320),
            "input_hashes": {name: "a" * 64 for name in (
                "backbone_cache_sha256", "backbone_accessions_sha256", "benchmark_sha256", "split_sha256")},
            "training_parameters": {"optimizer": "AdamW", "scheduler": "CosineAnnealingLR", "epochs": 3},
            "code_commit": "unknown", "source_code_sha256": {"train.py": "b" * 64},
            "state_availability": {key: "unrecorded" for key in ("optimizer_state", "scheduler_state", "rng_state")},
        }
        head, log_temp, optimizer, scheduler = self.components()
        self.payload = {"schema_version": "1.0", "metadata": copy.deepcopy(self.metadata),
                        "head_state": head.state_dict(), "log_temp": log_temp.detach().clone(),
                        "optimizer_state": None, "scheduler_state": None, "rng_state": None,
                        "epoch": 1, "best_val_map": 0.25, "seed": 42}

    def components(self):
        torch = self.torch
        head = torch.nn.Module()
        head.net = torch.nn.Sequential(torch.nn.Linear(320, 512), torch.nn.GELU(),
                                       torch.nn.LayerNorm(512), torch.nn.Linear(512, 128))
        log_temp = torch.nn.Parameter(torch.tensor(2.0))
        optimizer = torch.optim.AdamW([{"params": list(head.parameters())},
                                       {"params": [log_temp], "lr": 1e-4}], lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
        return head, log_temp, optimizer, scheduler

    def step(self, head, log_temp, optimizer, scheduler):
        optimizer.zero_grad()
        loss = head.net(self.torch.randn(2, 320)).square().mean() + log_temp.square()
        loss.backward()
        optimizer.step()
        scheduler.step()

    def complete_payload(self):
        head, log_temp, optimizer, scheduler = self.components()
        self.step(head, log_temp, optimizer, scheduler)
        metadata = copy.deepcopy(self.metadata)
        metadata["state_availability"] = {key: "available" for key in ("optimizer_state", "scheduler_state", "rng_state")}
        payload = {**self.payload, "metadata": metadata, "head_state": head.state_dict(),
                   "log_temp": log_temp.detach().clone(), "optimizer_state": optimizer.state_dict(),
                   "scheduler_state": scheduler.state_dict(), "rng_state": capture_rng_state()}
        return payload, (head, log_temp, optimizer, scheduler)

    def test_roundtrip_preserves_exact_parameters_and_explicit_missing_continuation(self):
        report = write_checkpoint(self.path, self.payload)
        restored = load_checkpoint(self.path, expected_method="esm2_8M_ft", expected_backbone="esm2_8M",
                                   expected_inputs=self.metadata["input_hashes"])
        self.assertFalse(report["resumable"])
        self.assertEqual(report["resume_missing"], ["optimizer_state", "scheduler_state", "rng_state"])
        self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(report["size_bytes"], self.path.stat().st_size)
        for name, value in self.payload["head_state"].items():
            self.assertTrue(self.torch.equal(value, restored["head_state"][name]))
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            load_checkpoint(self.path, resume=True)

    def test_complete_resume_reproduces_next_optimizer_step(self):
        payload, original = self.complete_payload()
        self.assertTrue(write_checkpoint(self.path, payload)["resumable"])
        restored = load_checkpoint(self.path, resume=True)
        head, log_temp, optimizer, scheduler = self.components()
        head.load_state_dict(restored["head_state"])
        log_temp.data.copy_(restored["log_temp"])
        optimizer.load_state_dict(restored["optimizer_state"])
        scheduler.load_state_dict(restored["scheduler_state"])
        restore_rng_state(restored["rng_state"])
        self.step(*original)
        restore_rng_state(restored["rng_state"])
        self.step(head, log_temp, optimizer, scheduler)
        for name, value in original[0].state_dict().items():
            self.assertTrue(self.torch.equal(value, head.state_dict()[name]), name)
        self.assertTrue(self.torch.equal(original[1], log_temp))
        self.assertEqual(original[3].state_dict(), scheduler.state_dict())

    def test_rng_capture_restore_replays_python_numpy_and_torch(self):
        import numpy as np
        state = capture_rng_state()
        expected = (random.random(), np.random.rand(), self.torch.rand(3))
        restore_rng_state(state)
        observed = (random.random(), np.random.rand(), self.torch.rand(3))
        self.assertEqual(expected[:2], observed[:2])
        self.assertTrue(self.torch.equal(expected[2], observed[2]))

    def test_expected_model_and_input_identity_mismatches_are_rejected(self):
        for settings in ({"expected_method": "esm2_35M_ft"}, {"expected_backbone": "esm2_35M"},
                         {"expected_inputs": {"benchmark_sha256": "c" * 64}}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validate_checkpoint(self.payload, **settings)
        for field, value in (("method_id", "unregistered"), ("method_id", ["esm2_8M_ft"]),
                             ("backbone_id", "esm2_35M"), ("architecture", architecture(480)),
                             ("code_commit", "made-up"), ("source_code_sha256", {})):
            candidate = copy.deepcopy(self.payload); candidate["metadata"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_checkpoint(candidate)

    def test_parameter_names_shapes_dtype_and_finiteness_are_checked(self):
        candidates = []
        value = copy.deepcopy(self.payload); value["head_state"].pop("net.2.bias"); candidates.append(value)
        value = copy.deepcopy(self.payload); value["head_state"]["net.0.weight"] = self.torch.zeros(512, 480); candidates.append(value)
        value = copy.deepcopy(self.payload); value["head_state"]["net.2.bias"] = self.torch.zeros(512, dtype=self.torch.float64); candidates.append(value)
        value = copy.deepcopy(self.payload); value["head_state"]["net.3.bias"][0] = float("nan"); candidates.append(value)
        value = copy.deepcopy(self.payload); value["log_temp"] = float("inf"); candidates.append(value)
        value = copy.deepcopy(self.payload); value["log_temp"] = 100.0; candidates.append(value)
        value = copy.deepcopy(self.payload); value["log_temp"] = -1000.0; candidates.append(value)
        value = copy.deepcopy(self.payload); value["metadata"]["architecture"]["layer_norm"] = 1; candidates.append(value)
        for candidate in candidates:
            with self.subTest(keys=list(candidate["head_state"])), self.assertRaises(ValueError):
                validate_checkpoint(candidate)

    def test_availability_and_training_state_consistency_are_checked(self):
        candidate = copy.deepcopy(self.payload)
        candidate["metadata"]["state_availability"]["optimizer_state"] = "available"
        with self.assertRaisesRegex(ValueError, "availability"):
            validate_checkpoint(candidate)
        payload, _ = self.complete_payload()
        changed = copy.deepcopy(payload)
        changed["optimizer_state"]["param_groups"][0]["params"].pop()
        with self.assertRaisesRegex(ValueError, "six head"):
            validate_checkpoint(changed)
        changed = copy.deepcopy(payload)
        index = changed["optimizer_state"]["param_groups"][0]["params"][0]
        changed["optimizer_state"]["state"][index]["exp_avg"] = self.torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_checkpoint(changed)
        changed = copy.deepcopy(payload); changed["scheduler_state"]["_last_lr"][0] *= 2
        with self.assertRaisesRegex(ValueError, "learning rates disagree"):
            validate_checkpoint(changed)
        changed = copy.deepcopy(payload); changed["rng_state"]["torch"] = self.torch.ones(1, dtype=self.torch.uint8)
        with self.assertRaisesRegex(ValueError, "RNG"):
            validate_checkpoint(changed)

    def test_incomplete_optimizer_cannot_claim_resume_after_a_completed_epoch(self):
        payload, _ = self.complete_payload()
        payload["optimizer_state"]["state"].pop(next(iter(payload["optimizer_state"]["state"])))
        self.assertIn("optimizer_parameter_states", validate_checkpoint(payload)["resume_missing"])
        with self.assertRaisesRegex(ValueError, "optimizer_parameter_states"):
            validate_checkpoint(payload, resume=True)

    def test_unknown_inputs_seed_and_best_value_do_not_claim_resume(self):
        payload, _ = self.complete_payload()
        payload["metadata"]["input_hashes"]["benchmark_sha256"] = "unknown"
        payload["seed"] = None; payload["best_val_map"] = None
        report = validate_checkpoint(payload)
        self.assertFalse(report["resumable"])
        self.assertEqual(set(report["resume_missing"]), {"seed", "best_val_map", "input_hashes.benchmark_sha256"})
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            validate_checkpoint(payload, resume=True)

    def test_write_refuses_existing_paths_and_rolls_back_sidecar_failure(self):
        self.path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            write_checkpoint(self.path, self.payload)
        self.assertEqual(self.path.read_bytes(), b"existing")
        self.path.unlink()
        with patch("fureton.train.checkpoints.install_bytes", side_effect=OSError("injected")), self.assertRaises(OSError):
            write_checkpoint(self.path, self.payload)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.glob(".checkpoint-*")), [])
        with self.assertRaises(FileExistsError):
            write_checkpoint(self.path, self.payload, metadata_path=self.path)

    def test_tampered_payload_or_sidecar_is_rejected(self):
        write_checkpoint(self.path, self.payload)
        sidecar = self.path.with_suffix(".metadata.json")
        original = sidecar.read_bytes()
        changed = json.loads(original); changed["epoch"] += 1
        sidecar.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "sidecar"):
            load_checkpoint(self.path)
        sidecar.write_bytes(original)
        self.path.write_bytes(self.path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "size"):
            load_checkpoint(self.path)

    def test_explicit_sidecar_path_and_metadata_argument(self):
        payload = {k: v for k, v in self.payload.items() if k != "metadata"}
        sidecar = self.path.parent / "metadata" / "head.json"
        write_checkpoint(self.path, payload, self.metadata, metadata_path=sidecar)
        self.assertEqual(load_checkpoint(self.path, metadata_path=sidecar)["metadata"], self.metadata)

    def repository_fixture(self, registered):
        import numpy as np
        from fureton.models.cache import write_cache
        root = self.path.parent / "repo"
        (root / "configs").mkdir(parents=True)
        (root / "pyproject.toml").write_text('[project]\nname="fixture"\n')
        (root / "configs/project.toml").write_text('[project]\nname="FURETON"\n')
        for name in ("methods.json", "training.json"):
            shutil.copyfile(ROOT / "configs" / name, root / "configs" / name)
        methods = {m["id"]: m for m in json.loads((root / "configs/methods.json").read_text())["methods"]}
        recipe = json.loads((root / "configs/training.json").read_text())
        base = methods["esm2_8M"]
        cache_meta = write_cache(root / base["cache_path"], ["A", "B", "C"], np.ones((3, 320), dtype=np.float32),
                                 {"method_id": "esm2_8M", "pooling": "mean", "special_token_policy": base["special_token_policy"]},
                                 metadata_path=root / base["cache_metadata_path"])
        inputs = recipe["inputs"]
        for name in inputs.values():
            path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('{}\n')
        payload = copy.deepcopy(self.payload)
        payload["metadata"]["input_hashes"] = {
            "backbone_cache_sha256": cache_meta["cache_sha256"],
            "backbone_accessions_sha256": cache_meta["accessions_sha256"],
            **{key + "_sha256": hashlib.sha256((root / name).read_bytes()).hexdigest() for key, name in inputs.items()}}
        payload["metadata"]["source_checkpoint_sha256"] = "c" * 64
        head_name = methods["esm2_8M_ft"]["checkpoint_path"] if registered else "local/head/checkpoint.pt"
        sidecar_name = recipe["methods"]["esm2_8M_ft"]["checkpoint_metadata_path"] if registered else "local/head/checkpoint.metadata.json"
        write_checkpoint(root / head_name, payload, metadata_path=root / sidecar_name)
        names = [base["cache_path"], base["cache_metadata_path"], *inputs.values()]
        if registered:
            names += [head_name, sidecar_name]
        rows = []
        for name in names:
            path = root / name
            source = "c" * 64 if name == head_name else None
            rows.append({"path": name, "availability": "local", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "size_bytes": path.stat().st_size, "source_sha256": source, "source_identity": {"sha256": source}})
        (root / "MANIFEST.json").write_text(json.dumps({"artifacts": rows}))
        return root, head_name, sidecar_name

    def test_repository_validator_binds_registered_head_backbone_and_source(self):
        root, name, sidecar = self.repository_fixture(True)
        report = validate_repository_checkpoint(root, name, method_id="esm2_8M_ft")
        self.assertTrue(report["registered"])
        self.assertFalse(report["backbone_arrays_loaded"])
        self.assertFalse(report["backbone_model_loaded"])
        self.assertEqual(report["metadata_path"], sidecar)
        self.assertEqual(len(report["manifest_bindings"]), 6)
        with self.assertRaisesRegex(ValueError, "requested method"):
            validate_repository_checkpoint(root, name, method_id="esm2_35M_ft")
        manifest_path = root / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text())
        next(row for row in manifest["artifacts"] if row["path"] == name)["source_sha256"] = "d" * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "source checkpoint"):
            validate_repository_checkpoint(root, name)

    def test_repository_validator_accepts_local_head_and_detects_changed_backbone(self):
        root, name, _ = self.repository_fixture(False)
        report = validate_repository_checkpoint(root, name)
        self.assertFalse(report["registered"])
        self.assertEqual(report["method_id"], "esm2_8M_ft")
        cache = next(path for path in (root / "data/embeddings").glob("*.npz"))
        cache.write_bytes(cache.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "size"):
            validate_repository_checkpoint(root, name)
        with self.assertRaisesRegex(ValueError, "under local"):
            validate_repository_checkpoint(root, "data/unregistered.pt")

    def test_repository_validator_local_backbone_override_is_explicit_and_hash_bound(self):
        import numpy as np
        from fureton.models.cache import write_cache
        root, name, _ = self.repository_fixture(False)
        methods = {m["id"]: m for m in json.loads((root / "configs/methods.json").read_text())["methods"]}
        cache_name, metadata_name = "local/backbone.npz", "local/sidecars/backbone.json"
        cache_metadata = write_cache(root / cache_name, ["A", "B", "C"], np.full((3, 320), 2.0, dtype=np.float32),
                          {"method_id": "esm2_8M", "pooling": "mean",
                           "special_token_policy": methods["esm2_8M"]["special_token_policy"]},
                          metadata_path=root / metadata_name)
        payload = load_checkpoint(root / name)
        payload["metadata"]["input_hashes"]["backbone_cache_sha256"] = cache_metadata["cache_sha256"]
        new_name = "local/new-head/checkpoint.pt"
        write_checkpoint(root / new_name, payload)
        with self.assertRaisesRegex(ValueError, "input identity"):
            validate_repository_checkpoint(root, new_name)
        with patch("fureton.models.cache.load_cache", side_effect=AssertionError("Embedding arrays must not be loaded")):
            report = validate_repository_checkpoint(root, new_name, backbone_cache=cache_name, backbone_metadata=metadata_name)
        self.assertFalse(report["backbone_arrays_loaded"])
        self.assertEqual(report["backbone_cache_path"], cache_name)
        self.assertEqual(report["manifest_bindings"][cache_name]["sha256"], cache_metadata["cache_sha256"])
        for kwargs in ({"backbone_metadata": metadata_name},
                       {"backbone_cache": methods["esm2_8M"]["cache_path"]},
                       {"backbone_cache": cache_name, "backbone_metadata": methods["esm2_8M"]["cache_metadata_path"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_repository_checkpoint(root, new_name, **kwargs)
        (root / cache_name).write_bytes((root / cache_name).read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Backbone cache metadata"):
            validate_repository_checkpoint(root, new_name, backbone_cache=cache_name, backbone_metadata=metadata_name)

    def test_repository_validator_registered_head_cannot_change_backbone(self):
        root, name, _ = self.repository_fixture(True)
        with self.assertRaisesRegex(ValueError, "registered backbone"):
            validate_repository_checkpoint(root, name, backbone_cache="local/cache.npz")

    def test_repository_validator_checks_recorded_config_and_registry_hashes(self):
        root, name, _ = self.repository_fixture(False)
        payload = load_checkpoint(root / name)
        fields = (("training_config_sha256", "metadata"), ("training_config_sha256", "input_hashes"),
                  ("source_registry_sha256", "metadata"), ("method_registry_sha256", "input_hashes"))
        for index, (field, location) in enumerate(fields):
            candidate = copy.deepcopy(payload)
            target = candidate["metadata"] if location == "metadata" else candidate["metadata"]["input_hashes"]
            target[field] = "f" * 64
            new_name = f"local/wrong-{index}/checkpoint.pt"
            write_checkpoint(root / new_name, candidate)
            with self.subTest(field=field, location=location), self.assertRaisesRegex(ValueError, "configuration|registry"):
                validate_repository_checkpoint(root, new_name)

    def test_repository_validator_accepts_local_esmc_fixed_identity_without_arrays(self):
        import numpy as np
        from fureton.models.cache import write_cache
        from fureton.models.esmc import canonical_digest
        root, name, _ = self.repository_fixture(False)
        methods = {m["id"]: m for m in json.loads((root / "configs/methods.json").read_text())["methods"]}
        backbone = methods["esmc_300M"]
        source_metadata = json.loads((ROOT / backbone["cache_metadata_path"]).read_text())
        fixed = copy.deepcopy(source_metadata["esmc_fixed"])
        fixed["portable_provenance"].update(accession_count=3, accessions_sha256=canonical_digest(["A", "B", "C"]))
        fixed["portable_provenance_sha256"] = canonical_digest(fixed["portable_provenance"])
        cache_name = "local/esmc.npz"
        metadata = write_cache(root / cache_name, ["A", "B", "C"], np.ones((3, 960), dtype=np.float32),
                     {"method_id": "esmc_300M", "pooling": "mean", "esmc_fixed": fixed,
                      "special_token_policy": backbone["special_token_policy"]})
        payload = load_checkpoint(root / name)
        payload["metadata"].update(method_id="esmc_300M_ft", backbone_id="esmc_300M", architecture=architecture(960))
        payload["head_state"]["net.0.weight"] = self.torch.zeros(512, 960)
        payload["metadata"]["input_hashes"].update(backbone_cache_sha256=metadata["cache_sha256"],
                                                  backbone_accessions_sha256=metadata["accessions_sha256"])
        head_name = "local/esmc-head/checkpoint.pt"
        write_checkpoint(root / head_name, payload)
        with patch("fureton.models.cache.load_cache", side_effect=AssertionError("No arrays")):
            report = validate_repository_checkpoint(root, head_name, backbone_cache=cache_name)
        self.assertFalse(report["backbone_arrays_loaded"])
        sidecar = root / "local/esmc.metadata.json"
        malformed = json.loads(sidecar.read_text())
        malformed["esmc_fixed"]["portable_provenance"]["accession_count"] = 4
        malformed["esmc_fixed"]["portable_provenance_sha256"] = canonical_digest(malformed["esmc_fixed"]["portable_provenance"])
        sidecar.write_text(json.dumps(malformed))
        with self.assertRaisesRegex(ValueError, "fixed checkpoint/readout"):
            validate_repository_checkpoint(root, head_name, backbone_cache=cache_name)

    def test_projection_refuses_protected_output_before_checkpoint_read(self):
        root, name, _ = self.repository_fixture(False)
        spec = importlib.util.spec_from_file_location("project_embeddings_cli", ROOT / "scripts/project_embeddings.py")
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        with patch("fureton.train.checkpoints.load_checkpoint", side_effect=AssertionError("checkpoint read")), patch("builtins.print"):
            result = cli.main(["--project-root", str(root), "--method", "esm2_8M_ft",
                               "--checkpoint", name, "--output", "data/projected.npz", "--execute"])
        self.assertEqual(result, 1)

    def test_weights_only_loader_rejects_executable_payload_without_running_it(self):
        write_checkpoint(self.path, self.payload)
        marker = self.path.parent / "must-not-exist"
        class Executable:
            def __reduce__(self):
                return (eval, ("__import__('pathlib').Path(" + repr(str(marker)) + ").write_text('bad')",))
        self.torch.save(Executable(), self.path)
        sidecar = self.path.with_suffix(".metadata.json")
        metadata = json.loads(sidecar.read_text())
        metadata.update(checkpoint_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(), size_bytes=self.path.stat().st_size)
        sidecar.write_text(json.dumps(metadata))
        with self.assertRaises(pickle.UnpicklingError):
            load_checkpoint(self.path)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
