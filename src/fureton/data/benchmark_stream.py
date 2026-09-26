"""Read frozen benchmark relations without loading all pair arrays into memory."""
import json
import math


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return result


class BenchmarkReader:
    """Yield (split, record) in train/val/test order; fill metadata at exhaustion.

    The published schema has three sorted pair arrays. This reader preserves
    array order and rejects missing/extra fields, duplicate keys, truncated
    JSON and trailing content. Memory holds a read buffer and one record;
    the small config, accession split and statistics objects are retained.
    """

    def __init__(self, stream, chunk_size=65536):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.stream, self.chunk_size = stream, chunk_size
        self.buffer, self.position, self.eof = "", 0, False
        self.metadata = {}
        self.decoder = json.JSONDecoder(object_pairs_hook=_unique_object,
                                        parse_constant=_reject_constant, parse_float=_finite_float)

    def _fill(self):
        chunk = self.stream.read(self.chunk_size)
        self.buffer = self.buffer[self.position:] + chunk
        self.position = 0
        self.eof = not chunk

    def _peek(self):
        while True:
            while self.position < len(self.buffer) and self.buffer[self.position] in " \t\r\n":
                self.position += 1
            if self.position < len(self.buffer):
                return self.buffer[self.position]
            if self.eof:
                return ""
            self._fill()

    def _take(self, token):
        if self._peek() != token:
            raise ValueError(f"Expected JSON token {token!r}")
        self.position += 1

    def _value(self):
        if not self._peek():
            raise ValueError("Truncated benchmark JSON")
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError as exc:
                if self.eof:
                    raise ValueError("Invalid or truncated benchmark JSON") from exc
                self._fill()
                continue
            # A numeric token at the buffer boundary may continue in the next
            # chunk. Do not accept that prefix as a complete JSON value.
            if end == len(self.buffer) and not self.eof:
                self._fill()
                continue
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and end < len(self.buffer) and self.buffer[end] in ".eE+-0123456789"):
                if self.eof:
                    raise ValueError("Invalid JSON numeric token")
                self._fill()
                continue
            self.position = end
            return value

    def pairs(self, *, stop_after=None):
        """Optionally read a hash-authenticated training/validation prefix only.

        Prefix mode requires metadata before pairs and deliberately does not
        parse later labels or validate the suffix. Callers must authenticate
        the complete frozen file separately before using this mode.
        """
        if stop_after not in {None, "train", "val"}:
            raise ValueError("A benchmark prefix may end only after train or val")
        self._take("{")
        seen = set()
        while self._peek() != "}":
            if seen:
                self._take(",")
            key = self._value()
            if not isinstance(key, str) or key not in {"version", "config", "split", "pairs", "stats"} or key in seen:
                raise ValueError("Unexpected or duplicate benchmark field")
            seen.add(key)
            self._take(":")
            if key != "pairs":
                self.metadata[key] = self._value()
                continue
            if stop_after is not None and not {"version", "config", "split"} <= self.metadata.keys():
                raise ValueError("Prefix reading requires version/config/split before pairs")
            self._take("{")
            for index, split in enumerate(("train", "val", "test")):
                if index:
                    self._take(",")
                if self._value() != split:
                    raise ValueError("Benchmark pairs must have train, val, test arrays in that order")
                self._take(":")
                self._take("[")
                first = True
                while self._peek() != "]":
                    if not first:
                        self._take(",")
                    first = False
                    record = self._value()
                    if not isinstance(record, dict):
                        raise ValueError("Benchmark pair must be an object")
                    yield split, record
                self._take("]")
                if split == stop_after:
                    return
            self._take("}")
        self._take("}")
        if seen != {"version", "config", "split", "pairs", "stats"} or self._peek():
            raise ValueError("Missing benchmark fields or trailing JSON content")
