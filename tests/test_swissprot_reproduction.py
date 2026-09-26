"""Swiss-Prot extraction, exact JSONL reproduction, and output audit checks."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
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
from fureton.text.descriptions import description_bytes, read_descriptions


DAT = """ID   EXAMPLE Reviewed;
AC   P1;
DE   RecName: Full=Protein α;
DE   AltName: Full=Alias;
CC   -!- FUNCTION: First  function.
CC       Repeated fragment.
CC       Repeated fragment.
CC   -!- SUBUNIT: Header excluded.
CC       Subunit continuation.
DR   GO; GO:0000001; excluded cross reference;
KW   Reference proteome.
//
"""
DESCRIPTIONS = {"P1": "Protein α Alias First  function. Repeated fragment. Repeated fragment. Subunit continuation. Reference proteome"}


def load_cli():
    spec = importlib.util.spec_from_file_location("swissprot_build_cli", ROOT / "scripts/build_descriptions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SwissProtReproductionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "configs").mkdir()
        (self.root / "configs/project.toml").write_text('[project]\nname="FURETON"\n')
        (self.root / "pyproject.toml").write_text('[project]\nname="example"\n')
        (self.root / "input.dat").write_text(DAT, encoding="utf-8")
        (self.root / "ids.txt").write_text("P1\n")
        self.cli = load_cli()

    def args(self, *extra):
        return ["--project-root", str(self.root), "--source", "swissprot", "--input", "input.dat",
                "--accessions", "ids.txt", *extra]

    def run_cli(self, arguments):
        with redirect_stdout(io.StringIO()) as stream:
            code = self.cli.main(arguments)
        self.assertEqual(code, 0)
        return json.loads(stream.getvalue())

    def test_extracts_exact_text_and_records_input_code_and_output_hashes(self):
        result = self.run_cli(self.args("--build"))
        directory = self.root / "local/text/descriptions"
        expected = description_bytes(DESCRIPTIONS)
        self.assertEqual((directory / "descriptions.jsonl").read_bytes(), expected)
        provenance = json.loads((directory / "provenance.json").read_text())
        self.assertEqual(provenance["sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(provenance["descriptions_sha256"], provenance["sha256"])
        self.assertFalse(provenance["relevance_labels_used"])
        self.assertEqual(provenance["source_sha256"], hashlib.sha256(DAT.encode()).hexdigest())
        self.assertEqual(result["annotation_policy"], "dat_all_full_names_function_and_later_cc_continuations_keywords")
        self.assertEqual(provenance["annotation_policy"], result["annotation_policy"])
        for name, digest in provenance["source_code_sha256"].items():
            self.assertEqual(digest, hashlib.sha256((ROOT / name).read_bytes()).hexdigest())

    def test_reproduction_matches_previous_records_byte_for_byte(self):
        expected = description_bytes(DESCRIPTIONS)
        (self.root / "previous.jsonl").write_bytes(expected)
        result = self.run_cli(self.args("--previous", "previous.jsonl", "--build"))
        directory = self.root / "local/text/descriptions"
        self.assertEqual((directory / "descriptions.jsonl").read_bytes(), expected)
        self.assertEqual(read_descriptions(directory / "descriptions.jsonl"), DESCRIPTIONS)
        audit = json.loads((directory / "audit.json").read_text())
        self.assertEqual(result["changed"], 0)
        self.assertTrue(audit["compared_with_previous"])
        self.assertEqual(audit["changed"], [])
        self.assertEqual(audit["added"], [])
        self.assertEqual(audit["removed"], [])

    def test_updated_annotation_requires_accepting_text_change(self):
        (self.root / "previous.jsonl").write_bytes(description_bytes(DESCRIPTIONS))
        (self.root / "input.dat").write_text(DAT.replace("Full=Alias;", "Full=Updated alias;"))
        args = self.args("--previous", "previous.jsonl", "--build")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli.main(args)
        self.assertFalse((self.root / "local").exists())
        result = self.run_cli(args + ["--accept-text-changes"])
        directory = self.root / "local/text/descriptions"
        self.assertEqual(read_descriptions(directory / "descriptions.jsonl"), {
            "P1": DESCRIPTIONS["P1"].replace("Alias", "Updated alias")})
        self.assertEqual(result["changed"], 1)

    def test_requested_missing_accession_is_reported_without_filling_text(self):
        (self.root / "ids.txt").write_text("P1\nMISSING\n")
        result = self.run_cli(self.args("--build"))
        directory = self.root / "local/text/descriptions"
        self.assertEqual(read_descriptions(directory / "descriptions.jsonl"), DESCRIPTIONS)
        audit = json.loads((directory / "audit.json").read_text())
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing"], 1)
        self.assertEqual(audit["missing"], ["MISSING"])

    def test_preview_explains_extraction_without_opening_any_input(self):
        with patch.object(self.cli, "source_identity", side_effect=AssertionError("input read")):
            result = self.run_cli(self.args())
        self.assertEqual(result["action"], "preview")
        self.assertEqual(result["annotation_policy"], "dat_all_full_names_function_and_later_cc_continuations_keywords")
        self.assertFalse(result["will_read_source_inputs"])
        self.assertFalse(result["will_write"])
        self.assertFalse((self.root / "local").exists())

    def test_reproduction_cannot_overwrite_frozen_or_existing_outputs(self):
        protected = self.args("--output-dir", "data/text", "--build")
        with patch.object(self.cli, "source_identity", side_effect=AssertionError("input read")), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli.main(protected)
        self.run_cli(self.args("--build"))
        before = (self.root / "local/text/descriptions/descriptions.jsonl").read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli.main(self.args("--build"))
        self.assertEqual((self.root / "local/text/descriptions/descriptions.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
