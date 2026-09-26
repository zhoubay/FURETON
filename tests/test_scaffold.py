"""Runtime paths and commands work from relocated checkouts and other directories."""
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
sys.path.insert(0, str(ROOT / "src"))
from fureton.paths import project_root, repository_path


class PathTests(unittest.TestCase):
    def make_checkout(self, target):
        (target / "configs").mkdir(parents=True)
        (target / "scripts").mkdir()
        for name in ("pyproject.toml", "configs/project.toml", "configs/search.toml",
                     "scripts/run_searches.py"):
            shutil.copyfile(ROOT / name, target / name)
        shutil.copytree(ROOT / "src/fureton", target / "src/fureton",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return target

    def test_default_root_uses_module_location_not_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkout(Path(temporary) / "checkout with spaces")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            env.pop("PROJECT_ROOT", None)
            result = subprocess.run(
                [sys.executable, str(root / "scripts/run_searches.py")],
                cwd=temporary, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["inputs"]["fasta"], str(root / "data/inputs/full_pool.fasta"))
            self.assertFalse(plan["will_execute"])
            self.assertFalse((root / "local").exists())

    def test_environment_and_explicit_root_work_for_relocated_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkout(Path(temporary) / "checkout with spaces")
            env = dict(os.environ, PROJECT_ROOT=str(root), PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_searches.py")],
                cwd=temporary, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["inputs"]["fasta"],
                             str(root / "data/inputs/full_pool.fasta"))
            with patch.dict(os.environ, {"PROJECT_ROOT": str(root)}):
                self.assertEqual(project_root(), root)
                self.assertEqual(project_root(ROOT), ROOT)

    def test_invalid_root_fails_without_creating_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"
            with self.assertRaises(ValueError):
                project_root(missing)
            self.assertFalse(missing.exists())

    def test_paths_must_be_normalized_and_inside_repository(self):
        for value in ("../escape", "/absolute", "data/../../escape", "C:\\models",
                      "data//x", "data/./x", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                repository_path(ROOT, value)

    def test_symlink_ancestor_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "root"
            outside = Path(temporary) / "outside"
            root.mkdir()
            outside.mkdir()
            (root / "link").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                repository_path(root, "link/payload.json")


if __name__ == "__main__":
    unittest.main()
