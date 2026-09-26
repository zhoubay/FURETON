"""Small annotation allowlist, exact-change and output-boundary fixtures."""
from contextlib import redirect_stderr, redirect_stdout
import gzip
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
from fureton.text.descriptions import (audit_descriptions, description_bytes, descriptions_sha256, parse_interproscan_tsv,
                                      parse_swissprot_dat, read_descriptions,
                                      write_descriptions)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkout(path):
    (path / "configs").mkdir()
    (path / "configs/project.toml").write_text('[project]\nname = "FURETON"\n')
    (path / "pyproject.toml").write_text('[project]\nname = "test"\n')


class DescriptionTests(unittest.TestCase):
    def test_round_trip_preserves_unicode_whitespace_sorted_rows_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "descriptions.jsonl"
            records = {"B": "β hydrolysis\n  reaction", "A": "  binds RNA "}
            result = write_descriptions(path, records)
            self.assertEqual(read_descriptions(path), records)
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["accession"], "A")
            self.assertEqual(result["sha256"], descriptions_sha256(records))
            self.assertEqual(result["size_bytes"], path.stat().st_size)
            with self.assertRaises(FileExistsError):
                write_descriptions(path, records)

    def test_serialization_preserves_exact_utf8_bytes(self):
        records = {"Z": "β  binds\nRNA", "A": " Enzyme "}
        expected = ('{"accession":"A","description":" Enzyme "}\n'
                    '{"accession":"Z","description":"β  binds\\nRNA"}\n').encode("utf-8")
        self.assertEqual(description_bytes(records), expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "descriptions.jsonl"
            result = write_descriptions(path, records)
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(read_descriptions(path), records)
            self.assertEqual(result["sha256"], hashlib.sha256(expected).hexdigest())
            self.assertEqual(result["descriptions_sha256"], result["sha256"])
            self.assertEqual(result["size_bytes"], len(expected))
        with self.assertRaisesRegex(ValueError, "without whitespace"):
            description_bytes({" A": "text"})

    def test_duplicates_and_invalid_rows_never_silently_drop(self):
        cases = ['{"accession":"A","description":"x"}\n' * 2,
                 '{"accession":"A","description":"x","description":"y"}',
                 '{"accession":"A","description":null}',
                 '{"accession":"A B","description":"x"}', 'not JSON', '[]',
                 '{"accession":"A","description":"x","GO":"GO:0000001"}']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            for value in cases:
                with self.subTest(value=value):
                    path.write_text(value)
                    with self.assertRaises(ValueError):
                        read_descriptions(path)

    def test_missing_empty_short_and_exact_rerun_changes(self):
        data = {"A": "ATP binding", "B": "", "C": "new  function", "X": "extra text"}
        report = audit_descriptions(data, ["A", "B", "C", "D"], {"A": "ATP binding", "C": "new function", "OLD": "old"})
        self.assertEqual(report["missing"], ["D"])
        self.assertEqual(report["empty"], ["B"])
        self.assertEqual(report["extra"], ["X"])
        self.assertEqual(report["changed"], ["C"])
        self.assertEqual(report["added"], ["B", "X"])
        self.assertEqual(report["removed"], ["OLD"])
        self.assertFalse(report["complete"])
        self.assertIn("A", report["short"])
        self.assertEqual(data["B"], "")
        self.assertEqual(descriptions_sha256(data), descriptions_sha256(dict(reversed(list(data.items())))))
        with self.assertRaises(ValueError):
            audit_descriptions(data, ["A", "A"])

    def test_interproscan_only_two_annotation_fields_and_stable_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.tsv"
            row = ["P1", "md5", "100", "Pfam", "PF1", "RNA binding", "1", "99", "0", "T", "date",
                   "IPR1", "Ribonuclease", "GO:0003677|mapped GO label", "Reactome:pathway label"]
            second = row.copy(); second[12] = "RNA binding"
            path.write_text("\t".join(row) + "\n" + "\t".join(second) + "\n")
            self.assertEqual(parse_interproscan_tsv(path), {"P1": "RNA binding Ribonuclease"})
            row[5] = "RNA GO:0003677"
            path.write_text("\t".join(row) + "\n")
            with self.assertRaisesRegex(ValueError, "GO identifiers"):
                parse_interproscan_tsv(path)
            row[5] = "RNA GO_0003677"
            path.write_text("\t".join(row) + "\n")
            with self.assertRaisesRegex(ValueError, "GO identifiers"):
                parse_interproscan_tsv(path)
            path.write_text("P1\ttoo short\n")
            with self.assertRaises(ValueError):
                parse_interproscan_tsv(path)

    def test_swissprot_dat_exact_fields_group_order_whitespace_and_repeated_fragments(self):
        dat = """ID   TEST Reviewed;
AC   P1;
CC       BEFORE_FUNCTION_IGNORED
DE   RecName: Full=ATP  hydrolase {ECO:0000313};
KW   Hydrolase; ATP-binding.
CC   -!- FUNCTION: Hydrolyzes  ATP {ECO:0000269}.
CC       Requires magnesium.
DE   AltName: Full=Other  name;
DE   SubName: Full=Other  name;
CC   -!- SUBUNIT: HEADER_IGNORED
CC       Retained  subunit continuation.
CC   -!- SUBCELLULAR LOCATION: HEADER_IGNORED
CC       Retained location continuation.
CC   -!- FUNCTION: Hydrolyzes  ATP {ECO:0000269}.
CC       -!- SEVEN_SPACE_HEADER_IGNORED
CC       Still retained.
DR   GO; GO:0000001; CROSSREF_IGNORED
SQ   SEQUENCE   4 AA;
     AAAA
KW   Hydrolase; ATP-binding.
//
"""
        expected = ("ATP  hydrolase Other  name Other  name "
                    "Hydrolyzes  ATP {ECO:0000269}. Requires magnesium. "
                    "Retained  subunit continuation. Retained location continuation. "
                    "Hydrolyzes  ATP {ECO:0000269}. Still retained. "
                    "Hydrolase; ATP-binding Hydrolase; ATP-binding")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uniprot.dat"
            path.write_text(dat)
            self.assertEqual(parse_swissprot_dat(path), {"P1": expected})

    def test_swissprot_dat_empty_function_does_not_activate_continuations(self):
        dat = """AC   P1;
DE   RecName: Full=Enzyme;
CC   -!- FUNCTION:
CC       IGNORED_EMPTY_FUNCTION_CONTINUATION
CC   -!- SUBUNIT: IGNORED_HEADER
CC       IGNORED_SUBUNIT_CONTINUATION
CC   -!- FUNCTION: Actual function.
CC   -!- FUNCTION:
CC       Retained after earlier nonempty function.
//
AC   P2;
DE   RecName: Full=Second enzyme;
CC       IGNORED_AFTER_RECORD_RESET
//
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uniprot.dat"
            path.write_text(dat)
            self.assertEqual(parse_swissprot_dat(path), {
                "P1": "Enzyme Actual function. Retained after earlier nonempty function.",
                "P2": "Second enzyme"})

    def test_swissprot_dat_accession_selection_and_last_record_selection(self):
        dat = """AC   P1; P2;
AC   P3;P4;
DE   RecName: Full=First name;
//
AC   EMPTY;
//
DE   RecName: Full=NO_ACCESSION_IGNORED;
//
AC   P1;
DE   RecName: Full=Latest name;
//
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uniprot.dat"
            path.write_text(dat)
            self.assertEqual(parse_swissprot_dat(path), {
                "P1": "Latest name", " P2": "First name", "P3": "First name", "P4": "First name"})
            self.assertEqual(parse_swissprot_dat(path, ["P2", "P3", "MISSING"]), {"P3": "First name"})
            self.assertEqual(parse_swissprot_dat(path, []), {})

    def test_swissprot_dat_flushes_eof_and_replaces_invalid_utf8_in_plain_and_gzip(self):
        payload = b"AC   P1;\nDE   RecName: Full=Enzyme \xff;\nCC   -!- FUNCTION: Binds RNA.\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uniprot.dat"
            compressed = Path(tmp) / "uniprot.dat.gz"
            path.write_bytes(payload)
            compressed.write_bytes(gzip.compress(payload))
            expected = {"P1": "Enzyme \ufffd Binds RNA."}
            self.assertEqual(parse_swissprot_dat(path), expected)
            self.assertEqual(parse_swissprot_dat(compressed), expected)


class DescriptionCLITests(unittest.TestCase):
    def test_preview_does_not_open_sources_and_protected_output_fails_first(self):
        cli = load_script("build_descriptions")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkout(root)
            with patch.object(cli, "read_descriptions", side_effect=AssertionError("source read")), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--project-root", str(root), "--input", "missing.jsonl"]), 0)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main(["--project-root", str(root), "--input", "missing.jsonl", "--output-dir", "paper/migration/phase0/new", "--build"])
            self.assertFalse((root / "local").exists())

    def test_changed_rerun_requires_explicit_new_candidate(self):
        cli = load_script("build_descriptions")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkout(root)
            write_descriptions(root / "old.jsonl", {"A": "old function"})
            write_descriptions(root / "new.jsonl", {"A": "new function"})
            args = ["--project-root", str(root), "--input", "new.jsonl", "--previous", "old.jsonl", "--build"]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(args)
            self.assertFalse((root / "local").exists())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args + ["--accept-text-changes"]), 0)
            self.assertEqual(read_descriptions(root / "local/text/descriptions/descriptions.jsonl"), {"A": "new function"})
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(args + ["--accept-text-changes"])

    def test_interproscan_command_never_requests_go_or_pathway_outputs(self):
        cli = load_script("run_interproscan")
        command = cli.interproscan_command("protein.fasta", "database", "output")
        self.assertNotIn("--goterms", command)
        self.assertNotIn("--pathways", command)
        self.assertIn("--pull=never", command)
        self.assertEqual(command[command.index("--formats") + 1], "TSV")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkout(root)
            with patch.object(cli.subprocess, "run", side_effect=AssertionError("Docker run")), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--project-root", str(root)]), 0)
            self.assertFalse((root / "local").exists())

    def test_source_changed_after_read_is_rejected_before_output(self):
        cli = load_script("build_descriptions")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkout(root)
            path = root / "input.jsonl"
            write_descriptions(path, {"A": "old text"})

            def changing_read(source, **kwargs):
                records = read_descriptions(source, **kwargs)
                path.write_text('{"accession":"A","description":"changed"}\n')
                return records

            with patch.object(cli, "read_descriptions", side_effect=changing_read), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["--project-root", str(root), "--input", "input.jsonl", "--build"])
            self.assertFalse((root / "local").exists())

    def test_interproscan_changed_fasta_cannot_receive_success_metadata(self):
        cli = load_script("run_interproscan")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkout(root)
            fasta = root / "input.fasta"
            fasta.write_text(">A\nAAAA\n")
            (root / "database").mkdir()

            def changing_run(*args, **kwargs):
                fasta.write_text(">A\nCCCC\n")

            with patch.object(cli.subprocess, "run", side_effect=changing_run), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["--project-root", str(root), "--fasta", "input.fasta", "--data-dir", "database", "--run"])
            self.assertFalse((root / "local/text/interproscan/run.metadata.json").exists())


if __name__ == "__main__":
    unittest.main()
