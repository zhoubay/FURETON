"""Paper metrics for complete rankings and original candidate scores.

MAP and recall use the accession-resolved ranking. AUROC uses raw score ties:
a tied positive/negative pair contributes one half, including the -inf tail
of unreturned alignment candidates.
"""
from collections.abc import Iterable, Sequence
import math


K_VALUES = (1, 5, 10, 100)


def compute_query_metrics(
    ranked: Sequence[str], scores: Sequence[float] | None, relevant: Iterable[str],
    k_values: Sequence[int] = K_VALUES,
) -> dict[str, float | None] | None:
    """Return AP, Recall@K and score-based AUROC for one full gallery.

    ``scores`` must follow ``ranked`` in nonincreasing order. If scores are
    absent, AP/recall use the submitted order and AUROC is unavailable: a
    strict ordering alone does not retain the original score ties. Empty relevance
    is excluded from every macro metric (None). With no negative candidates,
    AP/recall remain defined but AUROC is None. Relevant items outside the
    supplied gallery and duplicated candidates fail rather than reducing the
    relevance denominator or silently accepting an incomplete ranking.
    """
    if scores is not None and len(ranked) != len(scores):
        raise ValueError("Candidate and score arrays must have equal length")
    candidates = set(ranked)
    if len(candidates) != len(ranked):
        raise ValueError("Ranking contains duplicate candidates")
    positives = set(relevant)
    if not positives <= candidates:
        raise ValueError("Relevant candidates are missing from the complete gallery")
    for k in k_values:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("Recall cutoffs must be positive integers")
    previous = math.inf
    for score in scores if scores is not None else ():
        if math.isnan(score) or score == math.inf or score > previous:
            raise ValueError("Scores must be nonincreasing, finite or negative infinity")
        previous = score
    n_pos = len(positives)
    if not n_pos:
        return None

    hits, ap_sum = 0, 0.0
    recalls = {}
    cutoffs = set(k_values)
    # Average ranks within each equal-score group give the Mann-Whitney
    # AUROC directly, without enumerating positive/negative candidate pairs.
    positive_rank_sum, group_positive = 0.0, 0
    group_start, group_score = 1, scores[0] if scores is not None else None
    for rank, candidate in enumerate(ranked, 1):
        if scores is not None and scores[rank - 1] != group_score:
            positive_rank_sum += group_positive * (group_start + rank - 1) / 2
            group_start, group_score, group_positive = rank, scores[rank - 1], 0
        if candidate in positives:
            hits += 1
            ap_sum += hits / rank
            group_positive += 1
        if rank in cutoffs:
            recalls[rank] = hits / n_pos
    if scores is not None:
        positive_rank_sum += group_positive * (group_start + len(ranked)) / 2
    result = {f"R@{k}": recalls.get(k, 1.0) for k in k_values}
    result["AP"] = ap_sum / n_pos

    n_neg = len(ranked) - n_pos
    if scores is None or not n_neg:
        result["AUROC"] = None
        return result
    result["AUROC"] = 1.0 - (positive_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return result


def aggregate_query_metrics(metric_dicts: Iterable[dict[str, float | None]]) -> dict:
    """Macro-average eligible queries, with a separate AUROC denominator."""
    rows = list(metric_dicts)
    if not rows:
        return {
            "n_queries": 0, "n_queries_auroc": 0,
            "metrics": {"MAP": None, **{f"R@{k}": None for k in K_VALUES}, "AUROC": None},
        }
    keys = set(rows[0])
    if "AP" not in keys or "AUROC" not in keys or any(set(row) != keys for row in rows):
        raise ValueError("Per-query metric dictionaries must have matching AP/AUROC/recall keys")
    metrics = {key: math.fsum(row[key] for row in rows) / len(rows) for key in rows[0] if key != "AUROC"}
    metrics["MAP"] = metrics.pop("AP")
    auc = [row["AUROC"] for row in rows if row["AUROC"] is not None]
    metrics["AUROC"] = math.fsum(auc) / len(auc) if auc else None
    return {"n_queries": len(rows), "n_queries_auroc": len(auc), "metrics": metrics}
