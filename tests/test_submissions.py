"""Independent oracles and input-boundary checks for complete ranking submissions."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.eval.evaluator import EvaluationLabels, load_evaluation_labels
from fureton.eval.submissions import evaluate_submission, file_signature


def toy_benchmark():
    return {
        "version": "final", "config": {"synthetic": True, "ic_threshold": 3.0},
        "split": {"train": ["A", "B", "C"], "val": ["V"], "test": ["Q", "Z"]},
        "pairs": {
            "train": [],
            "val": [{"query": "V", "candidate": "B", "shared": {"BP": ["GO:2"]}}],
            "test": [
                {"query": "Q", "candidate": "A", "shared": {"MF": ["GO:1"], "BP": ["GO:2"]}},
                {"query": "Q", "candidate": "C", "shared": {"BP": ["GO:2"]}},
                {"query": "Q", "candidate": "V", "shared": {"CC": ["GO:3"]}},
            ],
        },
        "stats": {},
    }


def scored_rows():
    # Query rows are intentionally out of order. Z has no positive labels,
    # but its complete candidate ranking is still required and validated.
    return [
        {"query": "Z", "candidates": ["A", "B", "C", "V"], "scores": [0, 0, 0, 0]},
        {"query": "Q", "candidates": ["A", "B", "C", "V"], "scores": [3, 2, 2, 0]},
    ]


def rank_rows():
    return [
        {"query": "Z", "candidates": ["V", "C", "B", "A"]},
        {"query": "Q", "candidates": ["B", "V", "C", "A"]},
    ]


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.benchmark = self.directory / "benchmark.json"
        self.benchmark.write_text(json.dumps(toy_benchmark()))
        self.labels = load_evaluation_labels(self.benchmark)
        self.path = self.directory / "rankings.jsonl"

    def write(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return self.path

    def evaluate(self, rows, **kwargs):
        return evaluate_submission(self.labels, self.write(rows), **kwargs)

    def test_scored_submission_matches_hand_computed_metrics(self):
        result = self.evaluate(scored_rows(), method="my-scored-ranker", include_per_query=True)
        self.assertEqual(result["method"], "my-scored-ranker")
        self.assertEqual(result["n_queries"], 2)
        self.assertEqual(result["pool_size"], 4)
        self.assertEqual(result["submission_mode"], "scored")
        self.assertEqual(result["input_identity"], {"sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                                                    "size_bytes": self.path.stat().st_size})
        expected = {
            "MF": (1., 1., 1.),
            "BP": (5 / 6, 7 / 8, 1 / 2),
            "CC": (1 / 4, 0., 0.),
            "ALL": (29 / 36, 1 / 2, 1 / 3),
        }
        for aspect, (average_precision, auc, recall1) in expected.items():
            with self.subTest(aspect=aspect):
                row = result["results"][aspect]
                self.assertEqual(row["n_queries"], 1)
                self.assertEqual(row["n_queries_auroc"], 1)
                self.assertAlmostEqual(row["metrics"]["MAP"], average_precision)
                self.assertAlmostEqual(row["metrics"]["AUROC"], auc)
                self.assertAlmostEqual(row["metrics"]["R@1"], recall1)
                for cutoff in (5, 10, 100):
                    self.assertEqual(row["metrics"][f"R@{cutoff}"], 1.)
                self.assertEqual(result["per_query"][aspect]["Z"]["status"], "no_relevant_candidates")
                self.assertIsNone(result["per_query"][aspect]["Z"]["metrics"])
        self.assertEqual(result["coverage"]["n_gallery_missing"], 0)
        self.assertEqual(result["n_queries_missing"], 0)

    def test_rank_only_preserves_supplied_order_and_does_not_invent_auroc(self):
        result = self.evaluate(rank_rows(), include_per_query=True)
        self.assertEqual(result["submission_mode"], "rank_only")
        expected = {"MF": 1 / 4, "BP": 5 / 12, "CC": 1 / 2, "ALL": 23 / 36}
        for aspect, average_precision in expected.items():
            row = result["results"][aspect]
            self.assertEqual(row["n_queries"], 1)
            self.assertAlmostEqual(row["metrics"]["MAP"], average_precision)
            self.assertEqual(row["metrics"]["R@1"], 0.)
            self.assertEqual(row["n_queries_auroc"], 0)
            self.assertIsNone(row["metrics"]["AUROC"])
            self.assertIsNone(result["per_query"][aspect]["Q"]["metrics"]["AUROC"])
        self.assertEqual(result["method"], "submission")
        self.assertNotIn("per_query", self.evaluate(rank_rows()))

    def test_all_recall_cutoffs_use_the_full_relevant_set(self):
        candidates = tuple(f"C{index:03d}" for index in range(1, 102))
        positives = frozenset(candidates[index - 1] for index in (1, 5, 10, 100, 101))
        labels = EvaluationLabels("test", ("Q",), candidates,
                                 {"Q": {"MF": positives, "BP": frozenset(), "CC": frozenset(), "ALL": positives}}, {})
        path = self.write([{"query": "Q", "candidates": list(candidates)}])
        result = evaluate_submission(labels, path, include_per_query=True)
        row = result["results"]["ALL"]["metrics"]
        self.assertAlmostEqual(row["MAP"], (1 + 2 / 5 + 3 / 10 + 4 / 100 + 5 / 101) / 5)
        for cutoff, expected in ((1, 1 / 5), (5, 2 / 5), (10, 3 / 5), (100, 4 / 5)):
            self.assertEqual(row[f"R@{cutoff}"], expected)
        self.assertIsNone(row["AUROC"])
        scored = [{"query": "Q", "candidates": list(candidates), "scores": list(range(101, 0, -1))}]
        result = evaluate_submission(labels, self.write(scored))
        # Positive/negative pair wins: 96 + 93 + 89 + 0 + 0, out of 5*96.
        self.assertAlmostEqual(result["results"]["ALL"]["metrics"]["AUROC"], 139 / 240)

    def test_row_order_does_not_change_metrics_or_query_eligibility(self):
        for rows in (rank_rows(), scored_rows()):
            first = self.evaluate(rows, include_per_query=True)
            second = self.evaluate(rows[::-1], include_per_query=True)
            self.assertEqual(first["results"], second["results"])
            self.assertEqual(first["per_query"], second["per_query"])
            self.assertEqual(first["coverage"], second["coverage"])

    def test_score_ties_use_half_credit_not_accession_resolved_auc(self):
        rows = scored_rows()
        rows[1]["scores"] = [1, 1, 1, 1]
        result = self.evaluate(rows)
        for aspect in ("MF", "BP", "CC", "ALL"):
            self.assertEqual(result["results"][aspect]["metrics"]["AUROC"], .5)
        self.assertEqual(result["results"]["MF"]["metrics"]["MAP"], 1.)

    def test_single_class_criteria_have_no_auroc_denominator(self):
        labels = EvaluationLabels("test", ("Q",), ("A",),
                                 {"Q": {"MF": frozenset({"A"}), "BP": frozenset(), "CC": frozenset(), "ALL": frozenset({"A"})}}, {})
        result = evaluate_submission(labels, self.write([{"query": "Q", "candidates": ["A"], "scores": [10]}]))
        for aspect in ("MF", "ALL"):
            self.assertEqual(result["results"][aspect]["metrics"]["MAP"], 1.)
            self.assertEqual(result["results"][aspect]["n_queries_auroc"], 0)
            self.assertIsNone(result["results"][aspect]["metrics"]["AUROC"])
        for aspect in ("BP", "CC"):
            self.assertEqual(result["results"][aspect]["n_queries"], 0)
            self.assertTrue(all(value is None for value in result["results"][aspect]["metrics"].values()))

    def test_adjacent_large_integer_scores_keep_their_exact_order_and_auc(self):
        labels = EvaluationLabels("test", ("Q",), ("A", "B"),
                                 {"Q": {"MF": frozenset({"A"}), "BP": frozenset(), "CC": frozenset(), "ALL": frozenset({"A"})}}, {})
        boundary = 2 ** 53
        cases = [
            (["A", "B"], [boundary + 1, boundary], 1., 1.),
            (["B", "A"], [boundary + 1, boundary], .5, 0.),
            (["A", "B"], [boundary + 1, float(boundary)], 1., 1.),
            (["A", "B"], [-boundary, -boundary - 1], 1., 1.),
        ]
        for candidates, scores, average_precision, auc in cases:
            with self.subTest(candidates=candidates, scores=scores):
                result = evaluate_submission(labels, self.write([{"query": "Q", "candidates": candidates, "scores": scores}]))
                self.assertEqual(result["results"]["ALL"]["metrics"]["MAP"], average_precision)
                self.assertEqual(result["results"]["ALL"]["metrics"]["AUROC"], auc)
        with self.assertRaises(ValueError):
            evaluate_submission(labels, self.write([{"query": "Q", "candidates": ["A", "B"], "scores": [boundary, boundary + 1]}]))

    def test_normal_final_newline_is_optional(self):
        rows = rank_rows()
        self.path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        result = evaluate_submission(self.labels, self.path)
        self.assertEqual(result["n_queries"], 2)

    def test_submission_changed_during_evaluation_is_rejected(self):
        self.write(rank_rows())
        stable_signature = file_signature(self.path)

        def mutate_input(message):
            # Progress runs after the last row, before the identity check. A
            # same-length edit to an already read query must not authenticate
            # the replacement bytes as the evaluated submission.
            data = self.path.read_bytes()
            self.path.write_bytes(data.replace(b'"Z"', b'"X"', 1))

        # A filesystem can preserve the observed signature for a same-length
        # replacement. Force that case: only comparing final bytes with the
        # streaming digest can detect this change, regardless of clock granularity.
        with patch("fureton.eval.submissions.file_signature", return_value=stable_signature):
            with self.assertRaisesRegex(ValueError, "changed"):
                evaluate_submission(self.labels, self.path, progress=mutate_input)

    def test_complete_query_coverage_including_zero_positive_query_is_required(self):
        base = rank_rows()
        for rows in ([], base[:1], base[1:], base + [base[0]], base + [{"query": "EXTRA", "candidates": list("ABCV")}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.evaluate(rows)

    def test_top_k_partial_duplicate_extra_and_self_candidates_are_rejected(self):
        for candidates in (["A", "C", "V"], ["A"], [], ["A", "B", "C", "C"],
                           ["A", "B", "C", "EXTRA"], ["A", "B", "C", "Q"], ["A", "B", "C", "V", "EXTRA"]):
            rows = rank_rows()
            rows[1]["candidates"] = candidates
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                self.evaluate(rows)
        # An invalid Z ranking is rejected even though Z never enters a macro.
        rows = rank_rows()
        rows[0]["candidates"] = ["A"]
        with self.assertRaises(ValueError):
            self.evaluate(rows)

    def test_mixed_score_modes_are_rejected_in_either_row_order(self):
        rows = scored_rows()
        del rows[0]["scores"]
        for values in (rows, rows[::-1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.evaluate(values)

    def test_scored_rows_must_already_have_score_and_accession_order(self):
        variants = [(["A", "B", "C", "V"], [3, 1, 2, 0]),
                    (["A", "C", "B", "V"], [3, 2, 2, 0]),
                    (["A", "B", "V", "C"], [3, 2, 0, 1])]
        for candidates, scores in variants:
            rows = scored_rows()
            rows[1].update(candidates=candidates, scores=scores)
            with self.subTest(candidates=candidates, scores=scores), self.assertRaises(ValueError):
                self.evaluate(rows)

    def test_nonfinite_nonnumeric_boolean_and_oversized_scores_are_rejected(self):
        for score in (math.nan, math.inf, -math.inf, True, False, None, "3", [], {}, 10 ** 400):
            rows = scored_rows()
            rows[1]["scores"][0] = score
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.evaluate(rows)
        text = "\n".join(json.dumps(row) for row in scored_rows()).replace('"scores": [3, 2, 2, 0]', '"scores": [1e400, 2, 2, 0]')
        self.path.write_text(text)
        with self.assertRaises(ValueError):
            evaluate_submission(self.labels, self.path)

    def test_json_record_schema_is_strict(self):
        base = rank_rows()
        records = [None, [], "text", 2, {}, {"query": "Q"}, {"candidates": list("ABCV")},
                   {**base[1], "extra": 1}, {**base[1], "query": None}, {**base[1], "query": True},
                   {**base[1], "query": " Q"}, {**base[1], "query": ""}]
        records += [{**base[1], "candidates": value} for value in (None, "ABCV", {"A": 1}, ["A", "B", "C", 1], ["A", "B", "C", None])]
        records += [{**base[1], "scores": value} for value in (None, 3, "3210", {}, [1, 0], [5, 4, 3, 2, 1])]
        for record in records:
            with self.subTest(record=record), self.assertRaises(ValueError):
                self.evaluate([base[0], record])

    def test_duplicate_json_keys_invalid_json_and_blank_lines_are_rejected(self):
        valid = json.dumps(rank_rows()[0]) + "\n"
        bad = [
            '{"query":"Q","query":"Z","candidates":["A","B","C","V"]}',
            '{"query":"Q","candidates":[],"candidates":["A","B","C","V"]}',
            '{"query":"Q","candidates":["A","B","C","V"],"scores":[],"scores":[4,3,2,1]}',
            '{"query":"Q",}', "# comment", " ", "", '{"query":"Q"} trailing',
        ]
        for line in bad:
            self.path.write_text(valid + line + "\n")
            with self.subTest(line=line), self.assertRaises(ValueError):
                evaluate_submission(self.labels, self.path)
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rank_rows()) + "\n")
        with self.assertRaises(ValueError):
            evaluate_submission(self.labels, self.path)


class SubmissionCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / "checkout with spaces"
        (self.root / "configs").mkdir(parents=True)
        (self.root / "data/benchmark").mkdir(parents=True)
        (self.root / "local").mkdir()
        (self.root / "pyproject.toml").write_text('[project]\nname = "synthetic-submissions"\n')
        (self.root / "configs/project.toml").write_text('[project]\nname = "FURETON"\n')
        self.benchmark_path = self.root / "data/benchmark/benchmark_final.json"
        self.benchmark_path.write_text(json.dumps(toy_benchmark()))
        data = self.benchmark_path.read_bytes()
        self.manifest = {"schema_version": "1.1", "snapshot_id": "synthetic-submissions", "artifacts": [{
            "path": "data/benchmark/benchmark_final.json", "availability": "local",
            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
        }]}
        self.write_manifest()
        self.input_path = self.root / "local/rankings.jsonl"
        self.input_path.write_text("".join(json.dumps(row) + "\n" for row in rank_rows()))

    def write_manifest(self):
        (self.root / "MANIFEST.json").write_text(json.dumps(self.manifest))

    def command(self, *args, use_environment=False):
        env = os.environ.copy()
        env.pop("PROJECT_ROOT", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if use_environment:
            env["PROJECT_ROOT"] = str(self.root)
        command = [sys.executable] + (["-S"] if sys.version_info >= (3, 11) else [])
        command += [str(ROOT / "scripts/evaluate_rankings.py")]
        if not use_environment:
            command += ["--project-root", str(self.root)]
        result = subprocess.run([*command, *args], cwd=self.directory, env=env, text=True, capture_output=True)
        return result

    def test_cli_without_method_registry_from_another_working_directory(self):
        original = {path: path.read_bytes() for path in (self.input_path, self.benchmark_path, self.root / "MANIFEST.json")}
        result = self.command("--input", "local/rankings.jsonl", "--name", "my-ranker", "--include-per-query", "--output", "local/result.json", use_environment=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "local/result.json").read_text())
        self.assertEqual(report["method"], "my-ranker")
        self.assertEqual(report["split"], "test")
        self.assertEqual(report["pool_size"], 4)
        self.assertAlmostEqual(report["results"]["ALL"]["metrics"]["MAP"], 23 / 36)
        self.assertIsNone(report["results"]["ALL"]["metrics"]["AUROC"])
        self.assertIn("per_query", report)
        self.assertEqual(report["source_manifest_sha256"], hashlib.sha256((self.root / "MANIFEST.json").read_bytes()).hexdigest())
        self.assertEqual(report["input_identities"]["local/rankings.jsonl"]["sha256"], hashlib.sha256(self.input_path.read_bytes()).hexdigest())
        self.assertTrue(report["input_identities"]["data/benchmark/benchmark_final.json"]["manifest_bound"])
        self.assertFalse(report["input_identities"]["local/rankings.jsonl"]["manifest_bound"])
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertFalse((self.root / "configs/methods.json").exists())
        for path, data in original.items():
            self.assertEqual(path.read_bytes(), data)

    def test_cli_validation_split_uses_train_only_gallery(self):
        self.input_path.write_text(json.dumps({"query": "V", "candidates": ["C", "B", "A"]}) + "\n")
        result = self.command("--input", "local/rankings.jsonl", "--split", "val", "--output", "local/val.json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "local/val.json").read_text())
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["n_queries"], 1)
        self.assertEqual(report["pool_size"], 3)
        self.assertEqual(report["results"]["BP"]["metrics"]["MAP"], .5)
        self.assertEqual(report["method"], "submission")

    def test_cli_cannot_overwrite_an_existing_output_or_submission(self):
        output = self.root / "local/existing.json"
        output.write_bytes(b"keep existing bytes")
        for name in ("local/existing.json", "local/rankings.jsonl"):
            before = (self.root / name).read_bytes()
            result = self.command("--input", "local/rankings.jsonl", "--output", name)
            with self.subTest(name=name):
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual((self.root / name).read_bytes(), before)

    def test_cli_requires_local_normalized_input_and_output_paths(self):
        for name in ("data/rankings.jsonl", "../rankings.jsonl", "local/../data/rankings.jsonl", "local//rankings.jsonl", str(self.input_path)):
            result = self.command("--input", name, "--output", "local/rejected.json")
            with self.subTest(input=name):
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / "local/rejected.json").exists())
        for name in ("data/result.json", "../result.json", "local/../data/result.json", "local//result.json", str(self.root / "local/result.json")):
            result = self.command("--input", "local/rankings.jsonl", "--output", name)
            with self.subTest(output=name):
                self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "data/result.json").exists())
        self.assertFalse((self.root / "local/result.json").exists())

    def test_cli_rejects_symlink_input_and_output_parent(self):
        (self.root / "local/linked.jsonl").symlink_to(self.input_path)
        result = self.command("--input", "local/linked.jsonl", "--output", "local/result.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "local/result.json").exists())
        outside = self.directory / "outside"
        outside.mkdir()
        (self.root / "local/linked-dir").symlink_to(outside, target_is_directory=True)
        result = self.command("--input", "local/rankings.jsonl", "--output", "local/linked-dir/result.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((outside / "result.json").exists())

    def test_cli_rejects_unbound_or_changed_benchmark_before_output(self):
        for mode in ("wrong_sha", "wrong_size", "planned", "unregistered"):
            manifest = deepcopy(self.manifest)
            if mode == "wrong_sha":
                manifest["artifacts"][0]["sha256"] = "0" * 64
            elif mode == "wrong_size":
                manifest["artifacts"][0]["size_bytes"] += 1
            elif mode == "planned":
                manifest["artifacts"][0]["availability"] = "planned"
            else:
                manifest["artifacts"] = []
            (self.root / "MANIFEST.json").write_text(json.dumps(manifest))
            result = self.command("--input", "local/rankings.jsonl", "--output", "local/result.json")
            with self.subTest(mode=mode):
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / "local/result.json").exists())

    def test_cli_does_not_publish_metrics_for_invalid_submission(self):
        self.input_path.write_text(json.dumps({"query": "Q", "candidates": ["A", "C", "V"]}) + "\n")
        result = self.command("--input", "local/rankings.jsonl", "--output", "local/bad.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "local/bad.json").exists())


if __name__ == "__main__":
    unittest.main()
