"""Streaming FASTA inputs retain exact identifiers and sequence contents."""
import gzip
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data.corpus import iter_fasta


class FastaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fasta(self, text, name="sequences.fa"):
        path = self.root / name
        if path.suffix == ".gz":
            with gzip.open(path, "wt") as stream:
                stream.write(text)
        else:
            path.write_text(text)
        return path

    def test_streaming_plain_gzip_and_exact_accessions(self):
        text = ">sp|B-2|ENTRY words\n AA\nCC \n>bare notes\nxy\n>tr|T|ENTRY\nZ\n"
        expected = [("B-2", "AACC", True), ("bare", "xy", False), ("T", "Z", False)]
        for name in ("plain.fa", "compressed.fa.gz"):
            records = iter_fasta(self.fasta(text, name))
            self.assertIs(iter(records), records)
            self.assertEqual([(r.accession, r.sequence, r.reviewed) for r in records], expected)

    def test_malformed_fasta_is_rejected(self):
        for text in ("SEQUENCE\n>A\nAA\n", ">\nAA\n", ">sp||NAME\nAA\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(iter_fasta(self.fasta(text)))


if __name__ == "__main__":
    unittest.main()
