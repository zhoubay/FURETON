"""Exact description records and annotation extraction for retrieval inputs.

Descriptions are never benchmark relevance labels. Malformed or duplicate JSONL
records are rejected without silently dropping rows.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re


GO_IDENTIFIER = re.compile(r"\bGO\s*[:_]\s*\d+\b", re.IGNORECASE)


def _accession(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError("Accessions must be nonempty strings without whitespace")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _validate(mapping):
    if not isinstance(mapping, dict):
        raise ValueError("Descriptions must be an accession-to-string mapping")
    for acc, value in mapping.items():
        _accession(acc)
        if not isinstance(value, str):
            raise ValueError(f"Description must be a string: {acc}")
    return mapping


def read_accessions(path):
    accessions = tuple(line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())
    for acc in accessions:
        _accession(acc)
    if len(set(accessions)) != len(accessions):
        raise ValueError("Duplicate accession in the requested accession list")
    return accessions


def read_descriptions(path):
    """Read ``{accession, description}`` JSONL without altering text."""
    output = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_object)
                if not isinstance(row, dict):
                    raise ValueError("Description row must be an object")
                if set(row) != {"accession", "description"}:
                    raise ValueError("Description rows require only accession and description")
                acc, description = row["accession"], row["description"]
                _validate({acc: description})
                if acc in output:
                    raise ValueError(f"Duplicate description accession: {acc}")
                output[acc] = description
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid description row {number}: {exc}") from exc
    return output


def description_bytes(descriptions):
    """Serialize sorted accession/description records without changing strings."""
    _validate(descriptions)
    return b"".join((json.dumps({"accession": acc, "description": descriptions[acc]},
                              ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    for acc in sorted(descriptions))


def descriptions_sha256(descriptions):
    """Hash the sorted canonical records; row order does not hide text changes."""
    return hashlib.sha256(description_bytes(descriptions)).hexdigest()


def write_descriptions(path, descriptions):
    """Create sorted JSONL, preserving exact strings and refusing reuse."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Description output already exists; choose a new path")
    payload = description_bytes(descriptions)
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with path.open("xb") as stream:
            created = True
            stream.write(payload)
    except BaseException:
        if created:
            path.unlink(missing_ok=True)
        raise
    digest = hashlib.sha256(payload).hexdigest()
    return {"path": path.name, "size_bytes": len(payload), "sha256": digest,
            "count": len(descriptions), "descriptions_sha256": digest}


def audit_descriptions(descriptions, expected_accessions=None, previous=None, min_chars=20):
    """Report coverage, short/empty text and exact changes, without dropping rows.

    The character threshold flags review candidates, not invalid biology. Only
    absent/empty descriptions prevent complete-coverage embedding. Per-text
    hashes fingerprint UTF-8 strings exactly, including internal whitespace.
    """
    _validate(descriptions)
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
        raise ValueError("min_chars must be a nonnegative integer")
    requested = tuple(expected_accessions) if expected_accessions is not None else tuple(descriptions)
    for acc in requested:
        _accession(acc)
    if len(requested) != len(set(requested)):
        raise ValueError("Expected accessions contain duplicates")
    expected, present = set(requested), set(descriptions)
    empty = sorted(acc for acc, text in descriptions.items() if not text.strip())
    short = sorted(acc for acc, text in descriptions.items() if 0 < len(text.strip()) < min_chars)
    missing = sorted(expected - present)
    result = {"count": len(descriptions), "expected_count": len(expected),
              "missing": missing, "empty": empty, "short": short,
              "extra": sorted(present - expected), "min_chars": min_chars,
              "complete": not missing and not (expected & set(empty)),
              "descriptions_sha256": descriptions_sha256(descriptions),
              "description_sha256": {acc: hashlib.sha256(descriptions[acc].encode("utf-8")).hexdigest()
                                     for acc in sorted(descriptions)},
              "compared_with_previous": previous is not None,
              "changed": [], "added": [], "removed": []}
    if previous is not None:
        _validate(previous)
        before = set(previous)
        result.update(changed=sorted(acc for acc in present & before if descriptions[acc] != previous[acc]),
                      added=sorted(present - before), removed=sorted(before - present))
    return result


def _annotation_fragment(value):
    if not isinstance(value, str):
        raise ValueError("Annotation fragments must be strings")
    text = " ".join(value.split())
    if GO_IDENTIFIER.search(text):
        raise ValueError("GO identifiers are forbidden in annotation-derived descriptions")
    return text if text != "-" else ""


def _join_fragments(fragments):
    return " ".join(dict.fromkeys(text for fragment in fragments if (text := _annotation_fragment(fragment))))


def parse_interproscan_tsv(path):
    """Use only signature description (6) and InterPro description (13).

    Optional GO/pathway columns, identifiers and cross-references are ignored;
    there is no GO mapping, expansion, or benchmark-label input.
    """
    fragments = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip() or line.startswith("#"):
                continue
            row = line.rstrip("\r\n").split("\t")
            if len(row) < 13:
                raise ValueError(f"InterProScan row {number} needs at least 13 TSV columns")
            acc = _accession(row[0].strip())
            fragments.setdefault(acc, []).extend((row[5], row[12]))
    return {acc: _join_fragments(values) for acc, values in fragments.items()}


def parse_swissprot_dat(path, only=None):
    """Extract benchmark descriptions from local Swiss-Prot DAT or DAT.gz.

    Collect all DE ``Full=`` names, nonempty CC FUNCTION text and subsequent
    seven-space CC continuation lines, and KW keywords. Later CC section
    headers are skipped while their continuation lines are included. Join
    groups as DE + CC + KW, preserving repeats and internal whitespace.

    AC tokens are matched literally against ``only``; spaces before secondary
    identifiers are retained. Use the benchmark accession list for exact
    selection. The last record is flushed at EOF, and later records replace
    earlier descriptions of the same accession. DR cross-references, sequence
    rows, GPAD, and benchmark relevance labels are not read.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    selected = set(only) if only is not None else None
    output = {}
    accessions, names, functions, keywords = [], [], [], []

    def flush():
        if accessions and (names or functions or keywords):
            text = " ".join(names + functions + keywords).strip()
            if text:
                for acc in accessions:
                    if selected is None or acc in selected:
                        output[acc] = text

    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("//"):
                flush()
                accessions, names, functions, keywords = [], [], [], []
                continue
            if line.startswith("AC   "):
                accessions.extend(token.rstrip(";") for token in line[5:].split(";") if token.strip())
            elif line.startswith("DE   ") and "Full=" in line:
                value = line[5:].strip()
                name = value.split("Full=", 1)[1].split(";")[0].split(" {")[0].strip()
                if name:
                    names.append(name)
            elif line.startswith("CC   -!- FUNCTION:"):
                value = line[5:].replace("-!- FUNCTION:", "").strip()
                if value:
                    functions.append(value)
            elif line.startswith("CC       ") and functions:
                value = line[5:].strip()
                if value and not value.startswith("-!-"):
                    functions.append(value)
            elif line.startswith("KW   "):
                value = line[5:].strip().rstrip(".")
                if value:
                    keywords.append(value)
        flush()
    return output


def local_output(root, value, *, directory=False):
    """Resolve a new CLI destination under local/, before reading large inputs."""
    from fureton.paths import repository_path
    if not isinstance(value, str) or not value.startswith("local/"):
        raise ValueError("Candidate output must be a new path under local/")
    path = repository_path(root, value)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Candidate output already exists; choose a new path")
    if directory and path.suffix:
        raise ValueError("Expected a new output directory")
    return path


def input_path(root, value):
    from fureton.paths import repository_path
    path = Path(value).expanduser()
    return path if path.is_absolute() else repository_path(root, value)


def source_identity(path):
    """Capture a stable local input before reading it; identities contain no path."""
    from fureton.data.artifacts import sha256_file
    path = Path(path)
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise ValueError("Source changed while its identity was being recorded")
    return {"sha256": digest, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
            "ctime_ns": after.st_ctime_ns, "device": after.st_dev, "inode": after.st_ino}


def verify_source_identity(path, expected):
    if source_identity(path) != expected:
        raise ValueError("Source changed during candidate generation; no output may be published")
