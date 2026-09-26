"""User evaluation commands share a fixed, hand-calculated metric oracle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Fixed finished inputs: no corpus, GO, graph or relevance construction runs here.
BENCHMARK = {
    "version": "final", "config": {}, "stats": {},
    "split": {"train": ["A", "B", "C", "D"], "val": [], "test": ["Q1", "Q2"]},
    "pairs": {"train": [], "val": [], "test": [
        {"query": "Q1", "candidate": "A", "shared": {"MF": ["GO:1"]}},
        {"query": "Q1", "candidate": "C", "shared": {"BP": ["GO:2"]}},
        {"query": "Q2", "candidate": "A", "shared": {"MF": ["GO:1"]}},
    ]},
}
RANKINGS = [
    {"query": "Q1", "candidates": ["B", "A", "D", "C"], "scores": [4, 3, 2, 1]},
    {"query": "Q2", "candidates": ["A", "C", "B", "D"], "scores": [4, 3, 2, 1]},
]


class EvaluationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "checkout with spaces"
        (self.root / "configs").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text("")
        (self.root / "configs/project.toml").write_text('[project]\nname="FURETON"\n')
        registry = json.loads((ROOT / "configs/methods.json").read_text())
        registry["methods"] = [row for row in registry["methods"] if row["id"] == "mmseqs"]
        (self.root / "configs/methods.json").write_text(json.dumps(registry))
        self.put("data/benchmark/benchmark_final.json", json.dumps(BENCHMARK))
        self.put("data/search/seq_results_all.m8", "".join(
            f'{row["query"]}\t{candidate}\t{score}\t10\t0\t10\n'
            for row in RANKINGS for candidate, score in zip(row["candidates"], row["scores"])))
        files = ("data/benchmark/benchmark_final.json", "data/search/seq_results_all.m8")
        manifest = {"snapshot_id": "fixed-test-fixture", "artifacts": [
            {"path": name, "availability": "local", "size_bytes": (self.root / name).stat().st_size,
             "sha256": hashlib.sha256((self.root / name).read_bytes()).hexdigest()}
            for name in files]}
        (self.root / "MANIFEST.json").write_text(json.dumps(manifest))

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_command(self, script, *arguments):
        # Disabling site-packages proves these paths need no model runtime.
        interpreter = [sys.executable] + (["-S"] if sys.version_info >= (3, 11) else [])
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PROJECT_ROOT", None)
        return subprocess.run(
            [*interpreter, str(ROOT / "scripts" / script), "--project-root", str(self.root), *arguments],
            cwd=self.temporary.name, env=env, capture_output=True, text=True)

    def assert_oracle(self, report, *, scored=True):
        self.assertEqual((report["n_queries"], report["pool_size"]), (2, 4))
        self.assertTrue(report["coverage"]["complete_query_coverage"])
        results = report["results"]
        # Q1 has AP=(1/2 + 2/4)/2 and AUROC=1/4; Q2 is perfect.
        self.assertAlmostEqual(results["ALL"]["metrics"]["MAP"], 3 / 4)
        self.assertAlmostEqual(results["ALL"]["metrics"]["R@1"], 1 / 2)
        self.assertAlmostEqual(results["ALL"]["metrics"]["R@5"], 1)
        if scored:
            self.assertAlmostEqual(results["ALL"]["metrics"]["AUROC"], 5 / 8)
        else:
            self.assertIsNone(results["ALL"]["metrics"]["AUROC"])
        self.assertAlmostEqual(results["MF"]["metrics"]["MAP"], 3 / 4)
        self.assertAlmostEqual(results["BP"]["metrics"]["MAP"], 1 / 4)
        self.assertEqual(results["CC"]["n_queries"], 0)

    def test_alignment_and_external_scores_match_fixed_oracle_without_models(self):
        output = "local/alignment.json"
        result = self.run_command("evaluate.py", "--method", "mmseqs", "--output", output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        alignment = json.loads((self.root / output).read_text())
        self.assert_oracle(alignment)
        before = (self.root / output).read_bytes()
        repeat = self.run_command("evaluate.py", "--method", "mmseqs", "--output", output)
        self.assertEqual(repeat.returncode, 1)
        self.assertEqual((self.root / output).read_bytes(), before)
        self.put("local/rankings.jsonl", "".join(json.dumps(row) + "\n" for row in RANKINGS))
        result = self.run_command("evaluate_rankings.py", "--input", "local/rankings.jsonl",
                                  "--name", "new-model", "--output", "local/submission.json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        submission = json.loads((self.root / "local/submission.json").read_text())
        self.assert_oracle(submission)
        self.assertEqual(submission["results"], alignment["results"])

    def test_rank_only_submission_uses_same_oracle_without_claiming_auroc(self):
        self.put("local/rankings.jsonl", "".join(
            json.dumps({key: value for key, value in row.items() if key != "scores"}) + "\n"
            for row in RANKINGS))
        result = self.run_command("evaluate_rankings.py", "--input", "local/rankings.jsonl",
                                  "--output", "local/rank-only.json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_oracle(json.loads((self.root / "local/rank-only.json").read_text()), scored=False)


if __name__ == "__main__":
    unittest.main()
