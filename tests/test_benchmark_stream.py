"""Small-fixture coverage of incremental benchmark JSON parsing."""
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data.benchmark_stream import BenchmarkReader


def fixture():
    return {
        "version": "final",
        "config": {
            "ic_threshold": 3.0,
            "note": "中文；µ；🙂；escaped \"quote\" and backslash \\",
            "numbers": [0, -12, 12345678901234567890, 1.25, 1e-12, -2.5e30],
        },
        "split": {"train": ["A", "B", "C"], "val": ["V"], "test": ["T"]},
        "pairs": {
            "train": [
                {"query": "A", "candidate": "B", "shared": {"MF": ["GO:1", "GO:2"], "BP": ["GO:3"]}},
                {"query": "A", "candidate": "C", "shared": {"CC": ["GO:4"]}},
            ],
            "val": [],
            "test": [{"query": "T", "candidate": "V", "shared": {"MF": ["GO:1"]}}],
        },
        "stats": {"n_pairs": {"train": 2, "val": 0, "test": 1}},
    }


class BenchmarkStreamTests(unittest.TestCase):
    def assertMatchesJSON(self, document, chunk_size):
        expected = json.loads(document)
        # A real UTF-8 decoder sits below the reader; chunk_size counts text
        # characters, not bytes, as it does when opening a UTF-8 source file.
        with io.TextIOWrapper(io.BytesIO(document.encode("utf-8")), encoding="utf-8") as stream:
            reader = BenchmarkReader(stream, chunk_size=chunk_size)
            actual = list(reader.pairs())
        records = [(name, record) for name in ("train", "val", "test") for record in expected["pairs"][name]]
        self.assertEqual(actual, records)
        self.assertEqual(reader.metadata, {key: value for key, value in expected.items() if key != "pairs"})

    def assertRejected(self, document, chunks=(1, 2, 7, 65536)):
        for chunk_size in chunks:
            with self.subTest(chunk_size=chunk_size), self.assertRaises(ValueError):
                list(BenchmarkReader(io.StringIO(document), chunk_size=chunk_size).pairs())

    def test_utf8_escapes_numbers_and_whitespace_match_json_loads_at_small_chunks(self):
        for ensure_ascii in (True, False):
            for indent in (None, 2):
                document = " \t\r\n" + json.dumps(fixture(), ensure_ascii=ensure_ascii, indent=indent) + "\n\t "
                for chunk_size in (1, 2, 3, 5, 7, 17, 64, 65536):
                    with self.subTest(ensure_ascii=ensure_ascii, indent=indent, chunk_size=chunk_size):
                        self.assertMatchesJSON(document, chunk_size)

    def test_every_small_chunk_alignment_matches_json_loads(self):
        document = json.dumps(fixture(), ensure_ascii=False, separators=(",", ":"))
        for chunk_size in range(1, 35):
            with self.subTest(chunk_size=chunk_size):
                self.assertMatchesJSON(document, chunk_size)

    def test_empty_arrays_and_metadata_after_pairs(self):
        data = fixture()
        data["pairs"] = {"train": [], "val": [], "test": []}
        data = {key: data[key] for key in ("pairs", "stats", "split", "config", "version")}
        for chunk_size in (1, 2, 5, 65536):
            with self.subTest(chunk_size=chunk_size):
                self.assertMatchesJSON(json.dumps(data, ensure_ascii=False), chunk_size)

    def test_metadata_is_completed_only_when_stream_is_exhausted(self):
        data = fixture()
        data = {key: data[key] for key in ("pairs", "version", "config", "split", "stats")}
        reader = BenchmarkReader(io.StringIO(json.dumps(data)), chunk_size=1)
        pairs = reader.pairs()
        self.assertEqual(next(pairs), ("train", data["pairs"]["train"][0]))
        self.assertEqual(reader.metadata, {})
        self.assertEqual(len(list(pairs)), 2)
        self.assertEqual(reader.metadata, {key: value for key, value in data.items() if key != "pairs"})

    def test_preserves_record_order_without_claiming_semantic_sort_validation(self):
        data = fixture()
        data["pairs"]["train"].reverse()
        self.assertMatchesJSON(json.dumps(data), 1)

    def test_top_level_numeric_values_do_not_depend_on_chunk_boundaries(self):
        # The reader parses metadata values; version-type validation belongs
        # to the benchmark schema consumer, so valid JSON must parse uniformly.
        for token in ("1.25", "1e-3", "-2.5e+30", "12345678901234567890"):
            document = json.dumps(fixture()).replace('"version": "final"', '"version": ' + token)
            for chunk_size in (1, 2, 3, 7, 65536):
                with self.subTest(token=token, chunk_size=chunk_size):
                    self.assertMatchesJSON(document, chunk_size)

    def test_duplicate_keys_are_rejected_at_every_object_level(self):
        document = json.dumps(fixture())
        changes = [
            ('"version": "final"', '"version": "final", "version": "again"'),
            ('"ic_threshold": 3.0', '"ic_threshold": 3.0, "ic_threshold": 4.0'),
            ('"query": "A"', '"query": "A", "query": "B"'),
            ('"MF": ["GO:1", "GO:2"]', '"MF": ["GO:1"], "MF": ["GO:2"]'),
            ('"n_pairs": {', '"n_pairs": {}, "n_pairs": {'),
        ]
        for old, new in changes:
            with self.subTest(duplicate=old):
                changed = document.replace(old, new, 1)
                json.loads(changed)  # JSON's default last-key-wins is deliberately rejected.
                self.assertRejected(changed)
        self.assertRejected('{"pairs":{"train":[],"train":[],"val":[],"test":[]},"version":"final","config":{},"split":{},"stats":{}}')

    def test_missing_or_extra_top_level_and_pair_fields_are_rejected(self):
        for key in fixture():
            data = fixture()
            del data[key]
            with self.subTest(missing=key):
                self.assertRejected(json.dumps(data))
        data = fixture()
        data["extra"] = None
        self.assertRejected(json.dumps(data))
        for key in ("train", "val", "test"):
            data = fixture()
            del data["pairs"][key]
            with self.subTest(missing_pair_split=key):
                self.assertRejected(json.dumps(data))
        data = fixture()
        data["pairs"]["extra"] = []
        self.assertRejected(json.dumps(data))

    def test_nonfinite_literals_and_float_overflow_are_rejected(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e400", "-1e400"):
            for old, new in (
                ('"ic_threshold": 3.0', '"ic_threshold": ' + token),
                ('"version": "final"', '"version": ' + token),
                ('"query": "T"', '"query": "T", "nonfinite": ' + token),
            ):
                with self.subTest(token=token, location=old):
                    self.assertRejected(json.dumps(fixture()).replace(old, new, 1))

    def test_all_truncated_prefixes_are_rejected(self):
        data = fixture()
        data["config"] = {"note": "中文 and \\\" end"}
        data["pairs"]["train"] = data["pairs"]["train"][:1]
        document = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        for end in range(len(document)):
            with self.subTest(end=end):
                self.assertRejected(document[:end], chunks=(1, 7))

    def test_trailing_json_or_garbage_is_rejected(self):
        document = json.dumps(fixture())
        for suffix in ("{}", " null", "[]", "x", ",", "\x00", "\ufeff"):
            with self.subTest(suffix=suffix):
                self.assertRejected(document + suffix)

    def test_malformed_numeric_tokens_are_rejected_at_chunk_boundaries(self):
        for token in ("1e", "1e+", "1e-", "1.", "01", "-01", "+1", ".5", "1.2.3", "1e-3.0"):
            document = json.dumps(fixture()).replace('"version": "final"', '"version": ' + token)
            with self.subTest(token=token):
                with self.assertRaises(json.JSONDecodeError):
                    json.loads(document)
                self.assertRejected(document)

    def test_wrong_outer_types_pair_containers_and_split_order_are_rejected(self):
        for document in ("[]", "null", "1", '"benchmark"'):
            self.assertRejected(document)
        for value in ([], None, 3, "pairs"):
            data = fixture()
            data["pairs"] = value
            with self.subTest(pair_container=value):
                self.assertRejected(json.dumps(data))
        for name in ("train", "val", "test"):
            for value in ({}, None, 3, "array"):
                data = fixture()
                data["pairs"][name] = value
                with self.subTest(split=name, value=value):
                    self.assertRejected(json.dumps(data))
        for order in (("val", "train", "test"), ("test", "val", "train"), ("train", "test", "val")):
            data = fixture()
            data["pairs"] = {name: data["pairs"][name] for name in order}
            with self.subTest(order=order):
                self.assertRejected(json.dumps(data))

    def test_nonobject_pair_records_and_malformed_separators_are_rejected(self):
        for value in ([], None, 3, "record", True):
            data = fixture()
            data["pairs"]["train"] = [value]
            with self.subTest(record=value):
                self.assertRejected(json.dumps(data))
        document = json.dumps(fixture())
        malformed = (
            document.replace('"version":', '"version"', 1),
            document.replace('"val": []', '"val": [,]', 1),
            document.replace('"val": []', '"val": [{},]', 1),
            document.replace('"train": [', '"train": [,', 1),
            document[:-1] + ",}",
            document.replace('"version": "final",', '"version": "final"', 1),
        )
        for index, value in enumerate(malformed):
            with self.subTest(malformed=index):
                self.assertRejected(value)

    def test_nonpositive_chunks_are_rejected(self):
        for size in (0, -1):
            with self.subTest(chunk_size=size), self.assertRaises(ValueError):
                BenchmarkReader(io.StringIO(""), chunk_size=size)


if __name__ == "__main__":
    unittest.main()
