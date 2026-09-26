"""CPU-only paper-protocol evaluation checks using small, independent oracles."""
from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.eval.evaluator import evaluate, load_evaluation_labels
from fureton.eval.metrics import aggregate_query_metrics, compute_query_metrics
from fureton.eval.ranking import build_alignment_scorer, build_embedding_scorer, build_random_scorer, rank_scores


def benchmark():
    return {
        "version": "final", "config": {"ic_threshold": 3.0},
        "split": {"train": ["A", "B", "C"], "val": ["V"], "test": ["Q", "Z"]},
        "pairs": {
            "train": [{"query": "A", "candidate": "B", "shared": {"MF": ["GO:1"]}}],
            "val": [{"query": "V", "candidate": "B", "shared": {"BP": ["GO:2"]}}],
            "test": [
                {"query": "Q", "candidate": "A", "shared": {"MF": ["GO:1"], "BP": ["GO:2"]}},
                {"query": "Q", "candidate": "C", "shared": {"BP": ["GO:2"]}},
                {"query": "Q", "candidate": "V", "shared": {"CC": ["GO:3"]}},
            ],
        },
        "stats": {},
    }


class MetricsTests(unittest.TestCase):
    def test_hand_computed_ap_recall_and_tie_aware_auroc(self):
        result = compute_query_metrics(list("ABCD"), [3, 2, 2, 0], {"A", "C"})
        self.assertAlmostEqual(result["AP"], 5 / 6)
        self.assertEqual(result["R@1"], 0.5)
        self.assertEqual([result[f"R@{k}"] for k in (5, 10, 100)], [1.0, 1.0, 1.0])
        self.assertEqual(result["AUROC"], 0.875)

    def test_all_ties_and_negative_infinity_tail_get_half_credit(self):
        self.assertEqual(compute_query_metrics(list("ABCD"), [1, 1, 1, 1], {"A", "D"})["AUROC"], 0.5)
        result = compute_query_metrics(list("ABC"), [1, -math.inf, -math.inf], {"C"})
        self.assertEqual(result["AUROC"], 0.25)
        self.assertEqual(result["AP"], 1 / 3)
        self.assertEqual(compute_query_metrics(list("AB"), [-math.inf, -math.inf], {"A"})["AUROC"], 0.5)

    def test_auroc_matches_independent_all_positive_negative_pairs(self):
        rng = random.Random(42)
        gallery = list("ABCDEFG")
        for trial in range(50):
            values = {candidate: rng.choice([-math.inf, -1, 0, 0, 1, 2]) for candidate in gallery}
            relevant = set(rng.sample(gallery, rng.randrange(1, len(gallery))))
            ranking = rank_scores(gallery, {candidate: value for candidate, value in values.items() if math.isfinite(value)}, sparse_scores=True)
            actual = compute_query_metrics(ranking.candidates, ranking.scores, relevant)["AUROC"]
            outcomes = []
            for positive in relevant:
                for negative in set(gallery) - relevant:
                    outcomes.append(1 if values[positive] > values[negative] else 0.5 if values[positive] == values[negative] else 0)
            with self.subTest(trial=trial):
                self.assertAlmostEqual(actual, sum(outcomes) / len(outcomes))

    def test_macro_denominators_and_absent_positive_negative_classes(self):
        self.assertIsNone(compute_query_metrics(["A"], [1], set()))
        only_positive = compute_query_metrics(["A"], [1], {"A"})
        self.assertIsNone(only_positive["AUROC"])
        lower = compute_query_metrics(["A", "B"], [2, 1], {"B"})
        macro = aggregate_query_metrics([only_positive, lower])
        self.assertEqual(macro["n_queries"], 2)
        self.assertEqual(macro["n_queries_auroc"], 1)
        self.assertEqual(macro["metrics"]["MAP"], 0.75)
        self.assertEqual(macro["metrics"]["AUROC"], 0)
        empty = aggregate_query_metrics([])
        self.assertEqual(empty["n_queries"], 0)
        self.assertTrue(all(value is None for value in empty["metrics"].values()))

    def test_invalid_or_incomplete_rankings_are_rejected(self):
        for candidates, scores, relevant in (
            (["A", "A"], [1, 0], {"A"}),
            (["A"], [1], {"B"}),
            (["A", "B"], [0, 1], {"A"}),
            (["A"], [math.nan], {"A"}),
            (["A"], [math.inf], {"A"}),
            (["A"], [], {"A"}),
        ):
            with self.subTest(candidates=candidates, scores=scores), self.assertRaises(ValueError):
                compute_query_metrics(candidates, scores, relevant)
        for cutoff in (0, -1, True, 1.5):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                compute_query_metrics(["A"], [1], {"A"}, k_values=(cutoff,))


class RankingTests(unittest.TestCase):
    def test_fixed_accession_ties_and_sparse_full_gallery_tail(self):
        ranked = rank_scores(["D", "B", "C", "A"], {"C": 5, "B": 5}, sparse_scores=True)
        self.assertEqual(ranked.candidates, ("B", "C", "A", "D"))
        self.assertEqual(ranked.scores, (5, 5, -math.inf, -math.inf))
        self.assertEqual(ranked.n_unreturned, 2)
        for scores in ({"B": 5}, {"A": 1, "B": 2, "EXTRA": 1}):
            with self.assertRaises(ValueError):
                rank_scores(["A", "B"], scores)
        for value in (math.nan, math.inf, -math.inf, "1", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rank_scores(["A"], {"A": value})

    def test_alignment_max_duplicates_directed_records_and_score_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hits.m8"
            path.write_text("Q\tB\t20\t200\t0\t999\nQ\tB\t80\t10\t0\t1\nQ\tA\t80\t10\t0\t0\nC\tQ\t99\t20\t0\t100\nQ\tQ\t100\t20\t0\t100\nX\tA\t100\t20\t0\t100\n")
            score = build_alignment_scorer(path, ["Q", "Z"], list("ABC"), "mmseqs")
            self.assertEqual(score("Q"), {"A": 80, "B": 80})
            self.assertEqual(score("Z"), {})
            self.assertEqual(score.metadata["n_duplicate_records"], 1)
            self.assertEqual(rank_scores(list("ABC"), score("Q"), sparse_scores=True).candidates, ("A", "B", "C"))
            path.write_text("Q.pdb\tB.pdb\t0.2\t0\t999\nQ.pdb\tB.pdb\t0.8\t0\t1\nQ.pdb\tA.pdb\t0.8\t0\t0\n")
            foldseek = build_alignment_scorer(path, ["Q"], list("ABC"), "foldseek")
            self.assertEqual(foldseek("Q"), {"A": 0.8, "B": 0.8})
            for text in ("Q\tA\tNaN\n", "Q\tA\t1e400\n", "Q\tA\t-1\n", "Q\tA\t101\n", "Q\tA\n"):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    build_alignment_scorer(path, ["Q"], ["A"], "mmseqs")

    def test_cosine_normalization_complete_cache_and_invalid_vectors(self):
        accessions = ["Q", "A", "B", "C"]
        rows = [[2, 0], [8, 0], [0, 5], [-1, 0]]
        scorer = build_embedding_scorer(accessions, rows, ["Q"], list("ABC"))
        self.assertEqual(scorer("Q"), {"A": 1, "B": 0, "C": -1})
        self.assertEqual(rank_scores(list("ABC"), scorer("Q")).candidates, ("A", "B", "C"))
        with self.assertRaisesRegex(ValueError, "missing"):
            build_embedding_scorer(accessions[:-1], rows[:-1], ["Q"], list("ABC"))
        for bad_row in ([0, 0], [math.nan, 0], [math.inf, 0], [1], []):
            modified = deepcopy(rows)
            modified[2] = bad_row
            with self.subTest(row=bad_row), self.assertRaises(ValueError):
                build_embedding_scorer(accessions, modified, ["Q"], list("ABC"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_embedding_scorer(["Q", "A", "A", "C"], rows, ["Q"], list("ABC"))

    def test_random_control_matches_seeded_shuffle_without_global_rng_mutation(self):
        before = random.getstate()
        scorer = build_random_scorer(["Z", "Q"], list("ABCDEF"), seed=42)
        rng = random.Random(42)
        for query in ("Q", "Z"):
            expected = list("ABCDEF")
            rng.shuffle(expected)
            self.assertEqual(rank_scores(list("ABCDEF"), scorer(query)).candidates, tuple(expected))
        self.assertEqual(before, random.getstate())
        with self.assertRaises(ValueError):
            scorer("Q")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is an optional evaluation dependency")
    def test_numpy_cosine_matches_standard_library_and_rejects_bad_arrays(self):
        import numpy as np
        accessions = ["Q", "A", "B", "C"]
        rows = [[2, 1], [8, 3], [0, 5], [-1, 2]]
        expected = build_embedding_scorer(accessions, rows, ["Q"], list("ABC"))("Q")
        actual = build_embedding_scorer(accessions, np.asarray(rows, dtype=np.float32), ["Q"], list("ABC"))("Q")
        for candidate in expected:
            self.assertAlmostEqual(actual[candidate], expected[candidate], places=6)
        for values in (np.asarray([1, 2, 3, 4]), np.empty((4, 0)), np.asarray(rows, dtype=object), np.zeros((4, 2))):
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                build_embedding_scorer(accessions, values, ["Q"], list("ABC"))


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "benchmark.json"
        self.path.write_text(json.dumps(benchmark()))

    def test_streamed_labels_val_test_galleries_and_all_union(self):
        labels = load_evaluation_labels(self.path, "test")
        self.assertEqual(labels.queries, ("Q", "Z"))
        self.assertEqual(labels.gallery, ("A", "B", "C", "V"))
        self.assertEqual(labels.positives["Q"]["ALL"], {"A", "C", "V"})
        self.assertEqual(labels.positives["Z"]["ALL"], set())
        self.assertNotIn("V", labels.positives)
        val = load_evaluation_labels(self.path, "val")
        self.assertEqual(val.queries, ("V",))
        self.assertEqual(val.gallery, ("A", "B", "C"))
        self.assertEqual(val.positives["V"]["ALL"], {"B"})

    def test_evaluator_macro_union_single_scorer_call_and_no_label_argument(self):
        labels = load_evaluation_labels(self.path)
        called = []

        def scorer(query):
            self.assertIsInstance(query, str)
            called.append(query)
            return {"A": 4, "B": 3, "C": 2, "V": 1}

        output = evaluate(labels, scorer, method="fixture", include_per_query=True)
        self.assertEqual(called, ["Q", "Z"])
        self.assertEqual(output["pool_size"], 4)
        self.assertEqual(output["n_queries"], 2)
        self.assertEqual(output["results"]["ALL"]["n_queries"], 1)
        self.assertEqual(output["results"]["ALL"]["n_queries_auroc"], 1)
        self.assertAlmostEqual(output["results"]["ALL"]["metrics"]["MAP"], (1 + 2 / 3 + 3 / 4) / 3)
        average_aspect = sum(output["results"][aspect]["metrics"]["MAP"] for aspect in ("MF", "BP", "CC")) / 3
        self.assertNotAlmostEqual(output["results"]["ALL"]["metrics"]["MAP"], average_aspect)
        self.assertEqual(output["per_query"]["ALL"]["Z"]["status"], "no_relevant_candidates")
        self.assertEqual(output["coverage"]["n_gallery_missing"], 0)

    def test_dense_missing_gallery_is_rejected_while_sparse_keeps_every_candidate(self):
        labels = load_evaluation_labels(self.path)
        with self.assertRaisesRegex(ValueError, "shrinking"):
            evaluate(labels, lambda query: {"A": 1}, method="dense")
        sparse = evaluate(labels, lambda query: {"A": 1}, method="alignment", sparse_scores=True)
        self.assertEqual(sparse["pool_size"], 4)
        self.assertEqual(sparse["coverage"]["n_unreturned_alignment_candidates"], 6)
        self.assertAlmostEqual(sparse["results"]["CC"]["metrics"]["AUROC"], 1 / 3)
        self.assertEqual(sparse["score_ties"]["n_queries_with_ties"], 2)

    def test_missing_query_is_explicit_and_never_changes_gallery(self):
        labels = load_evaluation_labels(self.path)

        def scorer(query):
            return None if query == "Q" else dict.fromkeys(labels.gallery, 1.0)

        with self.assertRaisesRegex(ValueError, "no representation"):
            evaluate(labels, scorer, method="fixture")
        report = evaluate(labels, scorer, method="fixture", missing_query_policy="skip", include_per_query=True)
        self.assertEqual(report["missing_queries"], ["Q"])
        self.assertEqual(report["pool_size"], 4)
        self.assertFalse(report["coverage"]["complete_query_coverage"])
        self.assertEqual(report["results"]["ALL"]["n_queries_label_eligible"], 1)
        self.assertEqual(report["results"]["ALL"]["n_queries_missing"], 1)
        self.assertEqual(report["results"]["ALL"]["n_queries"], 0)

    def test_malformed_labels_and_split_membership_are_rejected(self):
        for change in ("outside_gallery", "outside_query", "duplicate_pair", "bad_aspect", "overlap", "bad_terms"):
            data = benchmark()
            if change == "outside_gallery":
                data["pairs"]["test"][0]["candidate"] = "0"
            elif change == "outside_query":
                data["pairs"]["test"][0]["query"] = "0"
            elif change == "duplicate_pair":
                data["pairs"]["test"].insert(1, deepcopy(data["pairs"]["test"][0]))
            elif change == "bad_aspect":
                data["pairs"]["test"][0]["shared"] = {"ALL": ["GO:1"]}
            elif change == "overlap":
                data["split"]["val"].append("A")
            else:
                data["pairs"]["test"][0]["shared"]["MF"] = []
            self.path.write_text(json.dumps(data))
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_evaluation_labels(self.path)


class EvaluationCLITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "pyproject.toml").write_text("[project]\nname='fureton'\n")
        (self.root / "configs").mkdir()
        (self.root / "configs/project.toml").write_text("[project]\nname='FURETON'\n")
        (self.root / "configs/methods.json").write_text('{"schema_version":"1.0","methods":[]}')
        (self.root / "data/benchmark").mkdir(parents=True)
        (self.root / "data/benchmark/benchmark_final.json").write_text(json.dumps(benchmark()))
        self.entries = {}
        self.register("data/benchmark/benchmark_final.json")
        spec = importlib.util.spec_from_file_location("evaluation_cli_fixture", ROOT / "scripts/evaluate.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        self.registry = types.ModuleType("fureton.models.registry")

        def get_method(root, method):
            if method not in {"random", "mmseqs", "foldseek", "esm2_8M"}:
                raise ValueError("Unknown registered method")
            return {"id": method, "family": "fixture", "score": "cosine", "cache_path": "data/embeddings/toy.npz", "cache_metadata_path": "data/embeddings/toy.metadata.json",
                    "supervision": "zero_shot_or_control",
                    "pooling": "mean" if method == "esm2_8M" else None,
                    "embedding_dimension": 2 if method == "esm2_8M" else None,
                    "special_token_policy": "all_nonpadding_tokens_including_bos_eos" if method == "esm2_8M" else None}

        self.registry.get_method = get_method
        # Restore only the replaced module. Restoring the entire sys.modules
        # dictionary would unload NumPy imported by a cache test; its native
        # extension cannot safely be imported a second time in the process.
        previous_registry = sys.modules.get("fureton.models.registry")
        sys.modules["fureton.models.registry"] = self.registry

        def restore_registry():
            if previous_registry is None:
                sys.modules.pop("fureton.models.registry", None)
            else:
                sys.modules["fureton.models.registry"] = previous_registry

        self.addCleanup(restore_registry)

    def register(self, name):
        path = self.root / name
        self.entries[name] = {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size, "availability": "local"}
        (self.root / "MANIFEST.json").write_text(json.dumps({"snapshot_id": "toy-snapshot", "artifacts": list(self.entries.values())}))

    def invoke(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = self.cli.main(["--project-root", str(self.root), *arguments])
        return status, json.loads(stdout.getvalue())

    def test_random_cli_writes_new_local_report_and_refuses_overwrite(self):
        status, summary = self.invoke("--method", "random", "--output", "local/evaluation/random.json", "--include-per-query")
        self.assertEqual(status, 0, summary)
        path = self.root / "local/evaluation/random.json"
        original = path.read_bytes()
        report = json.loads(original)
        self.assertEqual(report["pool_size"], 4)
        self.assertEqual(report["protocol"]["version"], "paper-full-gallery-v1")
        self.assertEqual(report["result_kind"], "recomputed_paper_protocol")
        self.assertIn("per_query", report)
        self.assertEqual(report["source_manifest_sha256"], hashlib.sha256((self.root / "MANIFEST.json").read_bytes()).hexdigest())
        self.assertEqual(report["source_registry_sha256"], hashlib.sha256((self.root / "configs/methods.json").read_bytes()).hexdigest())
        self.assertTrue(report["input_identities"]["data/benchmark/benchmark_final.json"]["manifest_bound"])
        status, error = self.invoke("--method", "random", "--output", "local/evaluation/random.json", "--benchmark", "missing.json")
        self.assertEqual(status, 1)
        self.assertIn("already exists", error["error"])
        self.assertEqual(path.read_bytes(), original)

    def test_protected_output_rejected_before_registry_or_inputs(self):
        def forbidden(*args, **kwargs):
            self.fail("Protected output must fail before reading registry or benchmark")

        self.registry.get_method = forbidden
        for output in ("results/final/new.json", "paper/migration/phase0/new.json", "configs/new.json", "../escape.json"):
            with self.subTest(output=output):
                status, error = self.invoke("--method", "random", "--output", output, "--benchmark", "missing.json")
                self.assertEqual(status, 1)
        self.assertFalse((self.root / "local").exists())

    def test_unknown_method_and_nonlocal_cache_override_fail_without_output(self):
        for arguments in (("--method", "not_registered"), ("--method", "esm2_8M", "--emb-cache", "data/embeddings/new.npz")):
            with self.subTest(arguments=arguments):
                status, error = self.invoke(*arguments, "--output", "local/never.json")
                self.assertEqual(status, 1)
        self.assertFalse((self.root / "local/never.json").exists())

    def test_embedding_cli_consumes_validated_cache_interface(self):
        cache_module = types.ModuleType("fureton.models.cache")
        calls = []

        def load_cache(path, metadata_path=None, expected_method=None):
            calls.append((path, metadata_path, expected_method))
            return types.SimpleNamespace(
                accessions=("A", "B", "C", "Q", "V", "Z"),
                embeddings=[[1, 0], [0, 1], [-1, 0], [1, 0], [0, 1], [1, 1]],
                metadata={"method": "esm2_8M", "fixture": True, "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size,
                          "pooling": "mean", "dimension": 2, "special_token_policy": "all_nonpadding_tokens_including_bos_eos"},
            )

        cache_module.load_cache = load_cache
        (self.root / "local/caches").mkdir(parents=True)
        (self.root / "local/caches/new.npz").write_bytes(b"fixture loader is mocked")
        (self.root / "local/caches/new.metadata.json").write_text("{}")
        with patch.dict(sys.modules, {"fureton.models.cache": cache_module}):
            status, result = self.invoke("--method", "esm2_8M", "--emb-cache", "local/caches/new.npz", "--output", "local/evaluation/embedding.json")
        self.assertEqual(status, 0, result)
        self.assertEqual(calls, [(self.root / "local/caches/new.npz", self.root / "local/caches/new.metadata.json", "esm2_8M")])
        report = json.loads((self.root / "local/evaluation/embedding.json").read_text())
        self.assertEqual(report["cache_provenance"]["method"], "esm2_8M")
        self.assertEqual(report["input_policy"], "local_override")
        self.assertFalse(report["input_identities"]["local/caches/new.npz"]["manifest_bound"])
        self.assertEqual(report["n_queries_missing"], 0)

    def test_registered_benchmark_and_alignment_hashes_are_actually_checked(self):
        (self.root / "data/search").mkdir(parents=True)
        path = self.root / "data/search/seq_results_all.m8"
        path.write_text("Q\tA\t80\n")
        self.register("data/search/seq_results_all.m8")
        status, summary = self.invoke("--method", "mmseqs", "--output", "local/alignment.json")
        self.assertEqual(status, 0, summary)
        report = json.loads((self.root / "local/alignment.json").read_text())
        self.assertEqual(report["input_identities"]["data/search/seq_results_all.m8"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        path.write_text("Q\tA\t81\n")
        status, error = self.invoke("--method", "mmseqs", "--output", "local/bad_alignment.json")
        self.assertEqual(status, 1)
        self.assertIn("MANIFEST checksum/size", error["error"])
        self.assertFalse((self.root / "local/bad_alignment.json").exists())
        data = benchmark()
        data["version"] = "other"
        (self.root / "data/benchmark/benchmark_final.json").write_text(json.dumps(data))
        status, error = self.invoke("--method", "random", "--output", "local/bad_benchmark.json")
        self.assertEqual(status, 1)
        self.assertIn("recorded source", error["error"])

    def test_registered_cache_sidecar_has_independent_manifest_binding(self):
        (self.root / "data/embeddings").mkdir(parents=True)
        (self.root / "data/embeddings/toy.npz").write_bytes(b"fixture")
        sidecar = self.root / "data/embeddings/toy.metadata.json"
        sidecar.write_text('{"self_report":"one"}')
        self.register("data/embeddings/toy.npz")
        self.register("data/embeddings/toy.metadata.json")
        sidecar.write_text('{"self_report":"two"}')
        cache_module = types.ModuleType("fureton.models.cache")
        cache_module.load_cache = lambda *args, **kwargs: self.fail("Changed registered sidecar must fail before its claims are consumed")
        with patch.dict(sys.modules, {"fureton.models.cache": cache_module}):
            status, error = self.invoke("--method", "esm2_8M", "--output", "local/bad_sidecar.json")
        self.assertEqual(status, 1)
        self.assertIn("SHA-256", error["error"])
        self.assertFalse((self.root / "local/bad_sidecar.json").exists())

    def test_registry_alias_is_normalized_to_canonical_result_id(self):
        original = self.registry.get_method
        self.registry.get_method = lambda root, method: original(root, "random" if method == "random_alias" else method)
        status, summary = self.invoke("--method", "random_alias", "--output", "local/alias.json")
        self.assertEqual(status, 0, summary)
        report = json.loads((self.root / "local/alias.json").read_text())
        self.assertEqual(report["method"], "random")
        self.assertEqual(report["requested_method"], "random_alias")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is an optional evaluation dependency")
    def test_real_portable_cache_cli_end_to_end_and_checksum_rejection(self):
        import numpy as np
        from fureton.models.cache import write_cache
        path = self.root / "data/embeddings/toy.npz"
        sidecar = path.with_suffix(".metadata.json")
        write_cache(path, ["A", "B", "C", "Q", "V", "Z"],
                    np.asarray([[1, 0], [0, 1], [-1, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
                    {"method_id": "esm2_8M", "pooling": "mean", "special_token_policy": "all_nonpadding_tokens_including_bos_eos"})
        self.register("data/embeddings/toy.npz")
        self.register("data/embeddings/toy.metadata.json")
        status, summary = self.invoke("--method", "esm2_8M", "--output", "local/portable.json")
        self.assertEqual(status, 0, summary)
        report = json.loads((self.root / "local/portable.json").read_text())
        self.assertEqual(report["scoring"]["computation_dtype"], "float32")
        self.assertEqual(report["input_policy"], "registered_snapshot")
        self.assertEqual(report["cache_provenance"]["method_id"], "esm2_8M")
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
        status, error = self.invoke("--method", "esm2_8M", "--output", "local/changed_cache.json")
        self.assertEqual(status, 1)
        self.assertIn("SHA-256", error["error"])
        self.assertFalse((self.root / "local/changed_cache.json").exists())

    def make_local_override(self, name, *, dimension=2, pooling="mean", special_token_policy="all_nonpadding_tokens_including_bos_eos"):
        import numpy as np
        from fureton.models.cache import write_cache
        path = self.root / "local/caches" / f"{name}.npz"
        metadata = {"method_id": "esm2_8M", "pooling": pooling}
        if special_token_policy is not None:
            metadata["special_token_policy"] = special_token_policy
        write_cache(path, ["A", "B", "C", "Q", "V", "Z"],
                    np.ones((6, dimension), dtype=np.float32), metadata)
        return path.relative_to(self.root).as_posix()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is an optional evaluation dependency")
    def test_local_override_rejects_different_pooling_before_scoring(self):
        cache_name = self.make_local_override("wrong_pooling", pooling="cls")
        with patch.object(self.cli, "build_embedding_scorer", side_effect=AssertionError("Incompatible pooling must fail before scorer construction")):
            status, error = self.invoke("--method", "esm2_8M", "--emb-cache", cache_name, "--output", "local/wrong_pooling.json")
        self.assertEqual(status, 1)
        self.assertIn("pooling differs", error["error"])
        self.assertFalse((self.root / "local/wrong_pooling.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is an optional evaluation dependency")
    def test_local_override_rejects_different_embedding_dimension(self):
        cache_name = self.make_local_override("wrong_dimension", dimension=3)
        with patch.object(self.cli, "build_embedding_scorer", side_effect=AssertionError("Incompatible dimension must fail before scorer construction")):
            status, error = self.invoke("--method", "esm2_8M", "--emb-cache", cache_name, "--output", "local/wrong_dimension.json")
        self.assertEqual(status, 1)
        self.assertIn("dimension differs", error["error"])
        self.assertFalse((self.root / "local/wrong_dimension.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is an optional evaluation dependency")
    def test_local_override_rejects_missing_or_different_token_policy(self):
        for name, policy in (("missing_policy", None), ("wrong_policy", "residues_only")):
            with self.subTest(policy=policy):
                cache_name = self.make_local_override(name, special_token_policy=policy)
                status, error = self.invoke("--method", "esm2_8M", "--emb-cache", cache_name, "--output", f"local/{name}.json")
                self.assertEqual(status, 1)
                self.assertIn("special_token_policy differs", error["error"])
                self.assertFalse((self.root / "local" / f"{name}.json").exists())


if __name__ == "__main__":
    unittest.main()
