"""Recipe and mocked-execution tests; never run MMseqs2 or Foldseek."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fureton_search_recipes", ROOT / "scripts/run_searches.py")
searches = importlib.util.module_from_spec(spec)
spec.loader.exec_module(searches)


class SearchRecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.root = self.directory / "checkout with spaces"
        (self.root / "configs").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text("")
        (self.root / "configs/project.toml").write_text("")
        shutil.copyfile(ROOT / "configs/search.toml", self.root / "configs/search.toml")

    def plan(self, *argv):
        return searches.build_plan(self.root, searches.argument_parser().parse_args(list(argv)))

    def test_default_preview_needs_no_inputs_or_search_binary_and_writes_nothing(self):
        env = os.environ.copy()
        env.pop("PROJECT_ROOT", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run([sys.executable, str(ROOT / "scripts/run_searches.py"), "--project-root", str(self.root), "--tool", "nonexistent-search-tool"], cwd=self.directory, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["action"], "preview")
        self.assertFalse(plan["will_execute"])
        self.assertFalse(plan["will_write"])
        self.assertFalse((self.root / "local").exists())

    def test_mmseqs_recipe_and_columns_match_protocol(self):
        plan = self.plan()
        self.assertEqual([c[1] for c in plan["commands"]], ["createdb", "search", "convertalis"])
        self.assertEqual(plan["commands"][1][6:], ["--min-seq-id", "0.0", "-e", "10", "--max-seqs", "100000", "-s", "7.5"])
        self.assertEqual(plan["m8_columns"], ["query", "target", "pident", "alnlen", "evalue", "bits"])
        self.assertNotIn("--threads", plan["commands"][1])

    def test_foldseek_recipe_uses_protocol_hit_cap_and_exports_coverages(self):
        plan = self.plan("--profile", "paper_foldseek")
        self.assertEqual(plan["commands"][0][-2:], ["--chain-name-mode", "0"])
        self.assertEqual(plan["commands"][1][6:], ["-a", "1", "-e", "1", "--max-seqs", "100000", "-c", "0.3", "--cov-mode", "1", "--threads", "96"])
        self.assertEqual(plan["m8_columns"], ["query", "target", "alntmscore", "evalue", "bits", "qcov", "tcov", "alnlen"])
        self.assertEqual(plan["missing_configuration"], ["structures"])
        self.assertIn("not established", plan["historical_production_command"])

    def test_tool_paths_and_threads_are_parameters_and_argv_is_not_a_shell(self):
        path = str(self.directory / "tool with spaces;literal")
        plan = self.plan("--tool", path, "--threads", "7")
        self.assertEqual(plan["commands"][0][0], path)
        self.assertEqual(plan["commands"][1][-2:], ["--threads", "7"])
        self.assertIsInstance(plan["commands"][0], list)
        self.assertIn("'", plan["command_display"][0])

    def test_output_cannot_escape_local_or_reuse_a_directory(self):
        for output in ["data/search/new", "paper/new", "../outside", str(self.directory / "absolute")]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                self.plan("--output-dir", output)
        existing = self.root / "local/existing"
        existing.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.plan("--output-dir", "local/existing")
        (self.root / "local/link").symlink_to(self.directory, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.plan("--output-dir", "local/link/new")

    def test_foldseek_output_is_separate_from_structure_sources(self):
        with self.assertRaises(ValueError):
            self.plan("--profile", "paper_foldseek", "--structures", str(self.root))

    def test_main_does_not_execute_without_explicit_flag(self):
        with patch.object(searches, "execute_plan") as execute, patch("builtins.print"):
            self.assertEqual(searches.main(["--project-root", str(self.root)]), 0)
            execute.assert_not_called()
            execute.return_value = {"pass": True}
            self.assertEqual(searches.main(["--project-root", str(self.root), "--execute"]), 0)
            execute.assert_called_once()

    def test_mocked_foldseek_execution_selects_only_pool_members(self):
        pdbs = self.directory / "pdbs"
        pdbs.mkdir()
        for accession in ["A", "B", "EXTRA"]:
            (pdbs / f"{accession}.pdb").write_text("toy coordinates")
        accessions = self.directory / "accessions.txt"
        accessions.write_text("B\nA\n")
        plan = self.plan("--profile", "paper_foldseek", "--structures", str(pdbs), "--accessions", str(accessions), "--tool", sys.executable)
        calls = []

        def runner(argv, **kwargs):
            calls.append(argv)
            self.assertFalse(kwargs["shell"])
            self.assertTrue(kwargs["check"])
            if argv[1] == "convertalis":
                Path(argv[5]).write_text("A\tB\t0.6\t0\t1\t0.8\t0.8\t40\n")

        report = searches.execute_plan(self.root, plan, runner=runner)
        output = self.root / plan["output_dir"]
        self.assertTrue(report["pass"])
        self.assertEqual(report["completed_commands"], 3)
        self.assertEqual(report["selected_structure_count"], 2)
        self.assertEqual({p.name for p in (output / "pdb_pool").iterdir()}, {"A.pdb", "B.pdb"})
        self.assertTrue((output / "pdb_pool/A.pdb").is_symlink())
        self.assertEqual((pdbs / "A.pdb").read_text(), "toy coordinates")
        self.assertTrue((output / "recipe.json").is_file())
        self.assertTrue((output / "execution.json").is_file())
        self.assertEqual(len(calls), 3)
        with self.assertRaises(FileExistsError):
            searches.execute_plan(self.root, plan, runner=runner)

    def test_invalid_foldseek_input_fails_before_creating_output(self):
        pdbs = self.directory / "pdbs"
        pdbs.mkdir()
        accessions = self.directory / "accessions.txt"
        for content in ["", "A\nA\n", "../escape\n", "MISSING\n"]:
            with self.subTest(content=content):
                accessions.write_text(content)
                plan = self.plan("--profile", "paper_foldseek", "--structures", str(pdbs), "--accessions", str(accessions), "--tool", sys.executable)
                with self.assertRaises(ValueError):
                    searches.execute_plan(self.root, plan, runner=lambda *a, **k: None)
                self.assertFalse((self.root / "local").exists())

    def test_failed_command_is_recorded_and_later_commands_do_not_run(self):
        fasta = self.directory / "pool.fasta"
        fasta.write_text(">A\nACDE\n")
        plan = self.plan("--fasta", str(fasta), "--tool", sys.executable)
        calls = []

        def fail(argv, **kwargs):
            calls.append(argv)
            raise subprocess.CalledProcessError(2, argv)

        with self.assertRaises(subprocess.CalledProcessError):
            searches.execute_plan(self.root, plan, runner=fail)
        self.assertEqual(len(calls), 1)
        report = json.loads((self.root / plan["output_dir"] / "execution.json").read_text())
        self.assertFalse(report["pass"])
        self.assertEqual(report["completed_commands"], 0)


if __name__ == "__main__":
    unittest.main()
