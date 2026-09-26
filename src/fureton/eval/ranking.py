"""Label-free scoring and deterministic full-gallery ranking.

Scorers receive query IDs and representation/search data only. GO annotations
and relevance labels belong exclusively to the evaluator. Ties are resolved
by ascending accession, while original scores remain available for AUROC.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
from pathlib import Path
import random


def _accessions(values: Iterable[str], name: str) -> tuple[str, ...]:
    values = tuple(values)
    if any(not isinstance(value, str) or not value or any(char.isspace() for char in value) for value in values):
        raise ValueError(f"{name} requires nonempty accession strings without whitespace")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} contains duplicate accessions")
    return tuple(sorted(values))


def _score(value, *, allow_negative_infinity=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Candidate scores must be real numbers")
    value = float(value)
    if not math.isfinite(value) and not (allow_negative_infinity and value == -math.inf):
        raise ValueError("Candidate scores must be finite")
    return value


@dataclass(frozen=True)
class Ranking:
    candidates: tuple[str, ...]
    scores: tuple[float, ...]
    n_unreturned: int = 0


def rank_scores(
    gallery: Iterable[str], scores: Mapping[str, float], *, sparse_scores: bool = False,
) -> Ranking:
    """Rank a complete fixed gallery; only sparse alignment scores get a tail."""
    candidates = _accessions(gallery, "Gallery")
    if not isinstance(scores, Mapping):
        raise ValueError("Scorer must return a candidate-to-score mapping")
    gallery_set = set(candidates)
    extra = set(scores) - gallery_set
    missing = gallery_set - set(scores)
    if extra:
        raise ValueError("Scorer returned candidates outside the fixed gallery")
    if missing and not sparse_scores:
        raise ValueError(f"Scorer is missing {len(missing)} gallery candidate(s); shrinking the gallery is forbidden")
    values = {candidate: _score(value) for candidate, value in scores.items()}
    for candidate in missing:
        values[candidate] = -math.inf
    ordered = tuple(sorted(candidates, key=lambda candidate: (-values[candidate], candidate)))
    return Ranking(ordered, tuple(values[candidate] for candidate in ordered), len(missing))


def build_alignment_scorer(
    path: str | Path, queries: Iterable[str], gallery: Iterable[str], method: str,
):
    """Scan M8 once, taking maximum returned pident or alignment TM-score.

    Search filtering/cross-component graph thresholds are not ranking filters.
    Only query->gallery records are used; reverse directions are not invented.
    MMseqs pident remains in percent (a positive scale does not change metrics).
    Foldseek IDs may end in .pdb. Unreturned candidates are absent from the
    scorer mapping and rank_scores(..., sparse_scores=True) adds their -inf tail.
    """
    if method not in {"mmseqs", "foldseek"}:
        raise ValueError("Alignment method must be mmseqs or foldseek")
    query_ids, gallery_ids = _accessions(queries, "Queries"), _accessions(gallery, "Gallery")
    query_set, gallery_set = set(query_ids), set(gallery_ids)
    if query_set & gallery_set:
        raise ValueError("Queries and gallery must be disjoint")
    hits = {query: {} for query in query_ids}
    counts = {"n_records": 0, "n_matching_records": 0, "n_duplicate_records": 0}
    digest, size_bytes = hashlib.sha256(), 0
    before = Path(path).stat()
    with Path(path).open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            size_bytes += len(raw)
            line = raw.decode("utf-8")
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            counts["n_records"] += 1
            if len(fields) < 3:
                raise ValueError(f"M8 line {line_number} has fewer than three fields")
            query, candidate = fields[:2]
            if method == "foldseek":
                query, candidate = query.removesuffix(".pdb"), candidate.removesuffix(".pdb")
            if query not in query_set or candidate not in gallery_set:
                continue
            try:
                score = _score(float(fields[2]))
            except ValueError as exc:
                raise ValueError(f"Invalid alignment score on M8 line {line_number}") from exc
            upper = 100.0 if method == "mmseqs" else 1.0
            if not 0 <= score <= upper:
                raise ValueError(f"Alignment score outside [0, {upper:g}] on M8 line {line_number}")
            counts["n_matching_records"] += 1
            if candidate in hits[query]:
                counts["n_duplicate_records"] += 1
            hits[query][candidate] = max(score, hits[query].get(candidate, -math.inf))
    after = Path(path).stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size_bytes != after.st_size:
        raise ValueError("Alignment input changed while scoring records")

    def score(query):
        if query not in hits:
            raise ValueError("Query was not declared when constructing the alignment scorer")
        return hits[query]

    score.metadata = {
        "scoring": "max_pident" if method == "mmseqs" else "max_alignment_tm_score", **counts,
        "input_identity": {"sha256": digest.hexdigest(), "size_bytes": size_bytes},
    }
    return score


def build_embedding_scorer(accessions, embeddings, queries: Iterable[str], gallery: Iterable[str]):
    """Cosine scorer over a complete cache, with optional NumPy acceleration.

    Cache loading/provenance is a separate concern. This function receives
    accession IDs and a numeric matrix, never benchmark labels. Missing IDs,
    zero vectors and nonfinite entries fail before evaluating any query.
    Standard-library sequences are supported for small fixtures; a NumPy
    matrix uses vectorized scoring without loading GPU/model dependencies.
    """
    source_ids = tuple(accessions)
    _accessions(source_ids, "Embedding accessions")
    query_ids, gallery_ids = _accessions(queries, "Queries"), _accessions(gallery, "Gallery")
    if set(query_ids) & set(gallery_ids):
        raise ValueError("Queries and gallery must be disjoint")
    positions = {accession: index for index, accession in enumerate(source_ids)}
    missing = (set(query_ids) | set(gallery_ids)) - positions.keys()
    if missing:
        raise ValueError(f"Embedding cache is missing {len(missing)} required accession(s): {sorted(missing)[:5]}")
    if len(embeddings) != len(source_ids):
        raise ValueError("Embedding rows must match accession count")
    required = query_ids + gallery_ids
    # Keep NumPy optional: the standard-library branch never imports it.
    if type(embeddings).__module__.split(".")[0] == "numpy":
        import numpy as np
        if embeddings.ndim != 2 or embeddings.shape[1] < 1 or embeddings.dtype.kind not in "fiu":
            raise ValueError("Embeddings must be a nonempty-width numeric matrix")
        # Match the historical cache evaluator's float32 cast/normalization.
        selected = np.asarray(embeddings[[positions[acc] for acc in required]], dtype=np.float32)
        if not np.isfinite(selected).all():
            raise ValueError("Embeddings contain nonfinite values")
        norms = np.linalg.norm(selected, axis=1)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Embeddings contain zero or invalid norms")
        selected /= norms[:, None]
        query_vectors = selected[:len(query_ids)]
        gallery_vectors = selected[len(query_ids):]
        query_positions = {query: index for index, query in enumerate(query_ids)}

        def score(query):
            if query not in query_positions:
                raise ValueError("Query was not declared when constructing the embedding scorer")
            values = gallery_vectors @ query_vectors[query_positions[query]]
            return dict(zip(gallery_ids, values.tolist()))

        precision = "float32"
    else:
        vectors, dimension = {}, None
        for accession in required:
            row = tuple(_score(value) for value in embeddings[positions[accession]])
            if dimension is None:
                dimension = len(row)
            if not row or len(row) != dimension:
                raise ValueError("Embedding rows must have the same positive dimension")
            norm = math.sqrt(math.fsum(value * value for value in row))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Embeddings contain zero or invalid norms")
            vectors[accession] = tuple(value / norm for value in row)

        def score(query):
            if query not in query_ids:
                raise ValueError("Query was not declared when constructing the embedding scorer")
            return {candidate: math.fsum(a * b for a, b in zip(vectors[query], vectors[candidate])) for candidate in gallery_ids}

        precision = "python_float64"
    score.metadata = {"scoring": "cosine", "computation_dtype": precision, "cache_coverage": "complete", "n_required_accessions": len(required)}
    return score


def build_random_scorer(queries: Iterable[str], gallery: Iterable[str], seed: int = 42):
    """Seeded shuffles in accession-sorted query order, matching the old control.

    Consume once in that order. The evaluator does so and never calls a scorer
    once per criterion. Integer scores preserve each permutation for AUROC.
    """
    query_ids, gallery_ids = _accessions(queries, "Queries"), _accessions(gallery, "Gallery")
    if set(query_ids) & set(gallery_ids):
        raise ValueError("Queries and gallery must be disjoint")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Random seed must be an integer")
    rng, position = random.Random(seed), 0

    def score(query):
        nonlocal position
        if position >= len(query_ids) or query != query_ids[position]:
            raise ValueError("Random scorer must be consumed once in sorted query order")
        position += 1
        candidates = list(gallery_ids)
        rng.shuffle(candidates)
        return {candidate: float(len(candidates) - rank) for rank, candidate in enumerate(candidates)}

    score.metadata = {"scoring": "seeded_random_permutation", "seed": seed, "query_order": "accession_ascending"}
    return score
