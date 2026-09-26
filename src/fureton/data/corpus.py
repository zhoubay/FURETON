"""Read protein FASTA inputs for embedding and description generation."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import gzip
from pathlib import Path


@dataclass(frozen=True)
class FastaRecord:
    accession: str
    sequence: str
    reviewed: bool


def iter_fasta(path: str | Path) -> Iterator[FastaRecord]:
    """Read one record at a time from plain or gzip FASTA.

    Bare accessions and ``sp|ACCESSION|NAME`` / ``tr|ACCESSION|NAME`` headers
    retain the exact accession, including suffixes. Sequence line wrapping and
    surrounding whitespace are removed; sequence case and internal characters
    are otherwise preserved. Only ``sp|`` records are marked reviewed.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        accession = None
        reviewed = False
        fragments: list[str] = []
        for line_number, line in enumerate(stream, 1):
            if line.startswith(">"):
                if accession is not None:
                    yield FastaRecord(accession, "".join(fragments), reviewed)
                header = line[1:].split()
                if not header:
                    raise ValueError(f"Empty FASTA header at line {line_number}")
                token = header[0]
                parts = token.split("|")
                recognized = len(parts) >= 2 and parts[0] in {"sp", "tr"}
                accession = parts[1] if recognized else token
                if not accession:
                    raise ValueError(f"Empty FASTA accession at line {line_number}")
                reviewed = recognized and parts[0] == "sp"
                fragments = []
            elif line.strip():
                if accession is None:
                    raise ValueError(f"FASTA sequence precedes a header at line {line_number}")
                fragments.append(line.strip())
        if accession is not None:
            yield FastaRecord(accession, "".join(fragments), reviewed)
