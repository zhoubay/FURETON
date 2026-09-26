"""Evaluate label-free scorers against the frozen full-gallery task."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from fureton.data.benchmark_stream import BenchmarkReader
from .metrics import K_VALUES, aggregate_query_metrics, compute_query_metrics
from .ranking import _accessions, rank_scores


ASPECTS = ("MF", "BP", "CC")
CRITERIA = (*ASPECTS, "ALL")


@dataclass(frozen=True)
class EvaluationLabels:
    split_name: str
    queries: tuple[str, ...]
    gallery: tuple[str, ...]
    positives: dict[str, dict[str, frozenset[str]]]
    metadata: dict


def load_evaluation_labels(path: str | Path, split: str = "test") -> EvaluationLabels:
    """Stream the benchmark, retaining labels for only the requested stage.

    Train records pass through the JSON reader for structural validation but
    are not accumulated. Metadata may occur after the pair arrays. Only this
    evaluator function sees shared GO terms; scoring interfaces receive IDs
    and their representation/search inputs instead.
    """
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    positives, last_pair = {}, None
    with Path(path).open(encoding="utf-8") as stream:
        reader = BenchmarkReader(stream)
        for name, record in reader.pairs():
            if name != split:
                continue
            if set(record) != {"query", "candidate", "shared"}:
                raise ValueError("Relevance record must have query, candidate and shared fields")
            query, candidate, shared = record["query"], record["candidate"], record["shared"]
            _accessions((query, candidate), "Relevance endpoints")
            key = (query, candidate)
            if last_pair is not None and key <= last_pair:
                raise ValueError("Relevance records must have strictly sorted unique query/candidate pairs")
            last_pair = key
            if not isinstance(shared, Mapping) or not shared or any(aspect not in ASPECTS for aspect in shared):
                raise ValueError("Shared relevance aspects must be nonempty MF/BP/CC subsets")
            per_aspect = positives.setdefault(query, {aspect: set() for aspect in ASPECTS})
            for aspect, terms in shared.items():
                if not isinstance(terms, list) or not terms or any(not isinstance(term, str) or not term for term in terms):
                    raise ValueError("Shared ancestor terms must be nonempty string lists")
                if terms != sorted(set(terms)):
                    raise ValueError("Shared ancestor lists must be sorted and unique")
                per_aspect[aspect].add(candidate)
    metadata = reader.metadata
    if metadata["version"] != "final" or not isinstance(metadata["split"], Mapping):
        raise ValueError("Expected a final benchmark with split metadata")
    stage_ids = {}
    all_ids = set()
    for name in ("train", "val", "test"):
        values = metadata["split"].get(name)
        if not isinstance(values, list):
            raise ValueError("Benchmark must declare train/val/test accession lists")
        stage_ids[name] = _accessions(values, f"{name} split")
        if all_ids.intersection(stage_ids[name]):
            raise ValueError("Benchmark splits overlap")
        all_ids.update(stage_ids[name])
    queries = stage_ids[split]
    gallery = tuple(sorted(stage_ids["train"] + (stage_ids["val"] if split == "test" else ())))
    gallery_set = set(gallery)
    if not set(positives) <= set(queries):
        raise ValueError("Relevance query is outside the selected split")
    for query in queries:
        aspects = positives.setdefault(query, {aspect: set() for aspect in ASPECTS})
        if any(not values <= gallery_set for values in aspects.values()):
            raise ValueError("Relevant candidate is outside the fixed gallery")
        aspects["ALL"] = set().union(*(aspects[aspect] for aspect in ASPECTS))
    frozen = {query: {aspect: frozenset(values) for aspect, values in aspects.items()} for query, aspects in positives.items()}
    return EvaluationLabels(split, queries, gallery, frozen, metadata)


def validate_evaluation_labels(labels: EvaluationLabels) -> None:
    """Validate the fixed query/gallery and four relevance criteria."""
    if tuple(sorted(labels.queries)) != labels.queries or tuple(sorted(labels.gallery)) != labels.gallery:
        raise ValueError("Evaluation query and gallery accessions must be sorted")
    _accessions(labels.queries, "Queries")
    _accessions(labels.gallery, "Gallery")
    if set(labels.queries) & set(labels.gallery):
        raise ValueError("Queries and gallery must be disjoint")
    if set(labels.positives) != set(labels.queries):
        raise ValueError("Relevance labels must cover every declared query, including empty labels")
    gallery_set = set(labels.gallery)
    for query, aspects in labels.positives.items():
        if set(aspects) != set(CRITERIA) or any(not set(values) <= gallery_set for values in aspects.values()):
            raise ValueError("Each query needs MF/BP/CC/ALL labels within the full gallery")
        if set(aspects["ALL"]) != set().union(*(aspects[aspect] for aspect in ASPECTS)):
            raise ValueError("ALL relevance must be the MF/BP/CC candidate union")


def evaluate(
    labels: EvaluationLabels,
    scorer: Callable[[str], Mapping[str, float] | None],
    *,
    method: str,
    sparse_scores: bool = False,
    missing_query_policy: str = "error",
    include_per_query: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Score each query once, then macro-average four relevance criteria.

    The gallery is immutable across methods and queries. Dense scorers must
    cover every candidate. Only alignment scorers opt into sparse_scores,
    which appends missing candidates at -inf in accession order. An explicit
    diagnostic skip policy can omit missing queries, but never gallery items;
    such output is marked as incomplete coverage.
    """
    if missing_query_policy not in {"error", "skip"}:
        raise ValueError("missing_query_policy must be error or skip")
    validate_evaluation_labels(labels)
    rows = {aspect: [] for aspect in CRITERIA}
    per_query = {aspect: {} for aspect in CRITERIA}
    missing_queries, unreturned_by_query = [], {}
    queries_with_ties, tied_candidate_count = 0, 0
    for index, query in enumerate(labels.queries):
        scores = scorer(query)
        if scores is None:
            if missing_query_policy == "error":
                raise ValueError(f"Scorer has no representation for query {query}")
            missing_queries.append(query)
            if include_per_query:
                for aspect in CRITERIA:
                    per_query[aspect][query] = {"n_relevant": len(labels.positives[query][aspect]), "status": "missing_query", "metrics": None}
            continue
        ranking = rank_scores(labels.gallery, scores, sparse_scores=sparse_scores)
        unreturned_by_query[query] = ranking.n_unreturned
        group_start, n_tied = 0, 0
        for end in range(1, len(ranking.scores) + 1):
            if end == len(ranking.scores) or ranking.scores[end] != ranking.scores[group_start]:
                if end - group_start > 1:
                    n_tied += end - group_start
                group_start = end
        queries_with_ties += n_tied > 0
        tied_candidate_count += n_tied
        for aspect in CRITERIA:
            relevant = labels.positives[query][aspect]
            metrics = compute_query_metrics(ranking.candidates, ranking.scores, relevant) if relevant else None
            if metrics is not None:
                rows[aspect].append(metrics)
            if include_per_query:
                per_query[aspect][query] = {"n_relevant": len(relevant), "status": "evaluated" if relevant else "no_relevant_candidates", "metrics": metrics}
        if progress is not None and ((index + 1) % 25 == 0 or index + 1 == len(labels.queries)):
            progress(f"Evaluated {index + 1}/{len(labels.queries)} queries")
    results = {}
    for aspect in CRITERIA:
        result = aggregate_query_metrics(rows[aspect])
        eligible = sum(bool(labels.positives[query][aspect]) for query in labels.queries)
        result.update({"n_queries_label_eligible": eligible, "n_queries_missing": sum(bool(labels.positives[query][aspect]) for query in missing_queries), "gallery_size": len(labels.gallery)})
        results[aspect] = result
    output = {
        "schema_version": "1.0",
        "method": method,
        "split": labels.split_name,
        "n_queries": len(labels.queries),
        "pool_size": len(labels.gallery),
        "n_queries_missing": len(missing_queries),
        "missing_queries": missing_queries,
        "coverage": {
            "gallery_policy": "fixed_complete",
            "n_gallery_missing": 0,
            "complete_query_coverage": not missing_queries,
            "unreturned_alignment_candidates_by_query": unreturned_by_query if sparse_scores else {},
            "n_unreturned_alignment_candidates": sum(unreturned_by_query.values()) if sparse_scores else 0,
        },
        "protocol": {
            "version": "paper-full-gallery-v1",
            "ranking": "score_descending_then_accession_ascending",
            "alignment_duplicates": "maximum_returned_score",
            "alignment_missing": "negative_infinity_accession_ordered_tail",
            "auroc": "raw_score_positive_negative_pairs_with_half_credit_for_ties",
            "macro_average": "queries_with_relevant_candidates; AUROC additionally requires negatives",
            "all_relevance": "MF_BP_CC_union",
            "recall_cutoffs": list(K_VALUES),
            "missing_query_policy": missing_query_policy,
        },
        "score_ties": {"n_queries_with_ties": queries_with_ties, "n_candidates_in_tie_groups": tied_candidate_count},
        "scoring": getattr(scorer, "metadata", {}),
        "results": results,
    }
    if include_per_query:
        output["per_query"] = per_query
    return output
