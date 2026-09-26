"""Stream complete external rankings and evaluate them against fixed labels."""
from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path

from fureton.data.artifacts import sha256_file
from .evaluator import CRITERIA, EvaluationLabels, validate_evaluation_labels
from .metrics import K_VALUES, aggregate_query_metrics, compute_query_metrics


def file_signature(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant is not allowed: {value}")


def _validate_record(record, query_set, gallery_set, seen):
    if not isinstance(record, dict) or set(record) not in (
        {"query", "candidates"}, {"query", "candidates", "scores"},
    ):
        raise ValueError("Each record needs exactly query, candidates and optional scores")
    query, candidates = record["query"], record["candidates"]
    if not isinstance(query, str) or query not in query_set:
        raise ValueError("Submission query is outside the selected split")
    if query in seen:
        raise ValueError(f"Duplicate query: {query}")
    if not isinstance(candidates, list) or len(candidates) != len(gallery_set):
        raise ValueError(f"Each query must rank the full gallery of {len(gallery_set)} candidates; top-K submissions are not accepted")
    if any(not isinstance(value, str) for value in candidates):
        raise ValueError("Candidate IDs must be strings")
    candidate_set = set(candidates)
    if len(candidate_set) != len(candidates):
        raise ValueError("Submission contains duplicate candidates")
    if candidate_set != gallery_set:
        raise ValueError("Submission candidates must exactly match the fixed gallery")
    scores = record.get("scores")
    if "scores" in record:
        if not isinstance(scores, list) or len(scores) != len(candidates):
            raise ValueError("Scores must be a numeric array matching the candidate array")
        normalized = []
        for index, value in enumerate(scores):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Scores must be finite JSON numbers, not booleans or strings")
            try:
                number = float(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError("Score cannot be represented as a finite number") from exc
            if not math.isfinite(number):
                raise ValueError("Scores must be finite JSON numbers")
            if index:
                previous = normalized[-1]
                if value > previous or value == previous and candidates[index] < candidates[index - 1]:
                    raise ValueError("Scored candidates must be ordered by score descending, then accession ascending for ties")
            # Keep integer identity: converting distinct values above 2**53
            # to float can invent ties and alter AUROC. Conversion above only
            # checks the accepted finite numeric range.
            normalized.append(value)
        scores = normalized
    return query, candidates, scores


def evaluate_submission(
    labels: EvaluationLabels,
    path: str | Path,
    *,
    method: str = "submission",
    include_per_query: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Read one complete query ranking at a time; never load a model or cache.

    Every query is required, including queries excluded from macro metrics
    for having no positives. All rows use either rank-only or scored mode.
    Scores, when supplied, retain ties; rank-only input has no AUROC value.
    """
    validate_evaluation_labels(labels)
    if not isinstance(method, str) or not method.strip() or len(method) > 200 or any(ord(char) < 32 for char in method):
        raise ValueError("Submission name must be a nonempty printable string of at most 200 characters")
    path = Path(path)
    before = file_signature(path)
    query_set, gallery_set = set(labels.queries), set(labels.gallery)
    rows = {criterion: [] for criterion in CRITERIA}
    per_query = {criterion: {} for criterion in CRITERIA}
    seen, with_scores = set(), None
    digest, byte_count = hashlib.sha256(), 0
    tied_queries = tied_candidates = 0
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            byte_count += len(raw)
            try:
                record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                                    parse_constant=_reject_constant)
                query, candidates, scores = _validate_record(record, query_set, gallery_set, seen)
                current_mode = "scores" in record
                if with_scores is not None and current_mode != with_scores:
                    raise ValueError("Every record must use the same mode: all rank-only or all with scores")
                with_scores = current_mode
            except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                raise ValueError(f"Submission line {line_number}: {exc}") from exc
            seen.add(query)
            if scores is not None:
                start, tied = 0, 0
                for end in range(1, len(scores) + 1):
                    if end == len(scores) or scores[end] != scores[start]:
                        if end - start > 1:
                            tied += end - start
                        start = end
                tied_queries += tied > 0
                tied_candidates += tied
            for criterion in CRITERIA:
                relevant = labels.positives[query][criterion]
                metrics = compute_query_metrics(candidates, scores, relevant) if relevant else None
                if metrics is not None:
                    rows[criterion].append(metrics)
                if include_per_query:
                    per_query[criterion][query] = {
                        "n_relevant": len(relevant),
                        "status": "evaluated" if relevant else "no_relevant_candidates",
                        "metrics": metrics,
                    }
            if progress is not None and (len(seen) % 25 == 0 or len(seen) == len(query_set)):
                progress(f"Evaluated {len(seen)}/{len(query_set)} submitted queries")
    # File timestamps can have coarse resolution. Rehash the final bytes as
    # well, so a same-size replacement cannot retain an authenticated digest
    # for different bytes, even when its stat signature appears unchanged.
    if before != file_signature(path) or byte_count != before[2] or sha256_file(path) != digest.hexdigest():
        raise ValueError("Submission input changed during evaluation")
    if seen != query_set:
        raise ValueError(f"Submission is missing {len(query_set - seen)} required queries")
    if with_scores is None:
        raise ValueError("Submission contains no query records")
    results = {}
    for criterion in CRITERIA:
        result = aggregate_query_metrics(rows[criterion])
        result.update({"n_queries_label_eligible": sum(bool(labels.positives[q][criterion]) for q in labels.queries),
                       "n_queries_missing": 0, "gallery_size": len(labels.gallery)})
        results[criterion] = result
    report = {
        "schema_version": "1.0", "result_kind": "external_ranking_evaluation",
        "method": method, "split": labels.split_name,
        "n_queries": len(labels.queries), "pool_size": len(labels.gallery),
        "n_queries_missing": 0, "missing_queries": [],
        "submission_mode": "scored" if with_scores else "rank_only",
        "input_identity": {"sha256": digest.hexdigest(), "size_bytes": byte_count},
        "coverage": {"gallery_policy": "fixed_complete", "n_gallery_missing": 0,
                     "complete_query_coverage": True},
        "protocol": {
            "version": "external-full-gallery-scores-v1" if with_scores else "external-full-gallery-ranking-v1",
            "ranking": "score_descending_then_accession_ascending" if with_scores else "submitted_order",
            "auroc": "raw_score_positive_negative_pairs_with_half_credit_for_ties" if with_scores else "unavailable_without_scores_or_tie_groups",
            "macro_average": "queries_with_relevant_candidates; AUROC additionally requires scores and negatives",
            "all_relevance": "MF_BP_CC_union", "recall_cutoffs": list(K_VALUES),
            "missing_query_policy": "error",
        },
        "score_ties": {"n_queries_with_ties": tied_queries, "n_candidates_in_tie_groups": tied_candidates} if with_scores else None,
        "scoring": {"source": "external_submission", "model_provenance_validated": False},
        "results": results,
    }
    if include_per_query:
        report["per_query"] = {criterion: {q: per_query[criterion][q] for q in labels.queries} for criterion in CRITERIA}
    return report
