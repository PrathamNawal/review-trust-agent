"""Scores for a ranking of reviews. y = 1 means Yelp filtered it; higher score = more likely filtered.

A review is flagged when score >= cutoff, so reviews with tied scores are always treated the same.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def summary(y, score, cutoff) -> dict:
    """Rank metrics plus the confusion at `cutoff` (None = flag nothing). Undefined values are None."""
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    flagged = np.zeros(len(y), dtype=bool) if cutoff is None else score >= cutoff
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int(y.sum()) - tp, int((y == 0).sum()) - fp
    n, both = len(y), 0 < y.sum() < len(y)
    return {
        "n": n, "positives": tp + fn, "flagged": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "accuracy": (tp + tn) / n if n else None,
        "queue_share": (tp + fp) / n if n else None,
        "auroc": float(roc_auc_score(y, score)) if both else None,
        "average_precision": float(average_precision_score(y, score)) if both else None,
    }


def cutoff_for_accuracy(y, score, floor):
    """Cutoff (flag when score >= cutoff) with the highest recall among those with accuracy >= floor.

    Ties in recall go to the higher cutoff (fewer flags). If only flagging nothing meets the floor,
    returns a cutoff just above the top score. None if not even that does. Development rows only.
    """
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    ranked, tp = score[order], np.cumsum(y[order])
    flagged = np.arange(1, len(y) + 1)
    correct = tp + (len(y) - y.sum()) - (flagged - tp)
    ends = np.append(ranked[1:] != ranked[:-1], True)  # last row of each tied block
    ok = np.flatnonzero(ends & (correct / len(y) >= floor))
    if len(ok):
        return float(ranked[ok[tp[ok] == tp[ok].max()][0]])
    return float(np.nextafter(ranked[0], np.inf)) if (y == 0).mean() >= floor else None


def _resamples(groups, n, seed):
    """Row positions of `n` resamples of whole groups."""
    codes = pd.factorize(np.asarray(groups))[0]
    rows = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])


def _interval(values):
    values = [v for v in values if np.isfinite(v)]
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_interval(y, score, groups, metric, n=1000, seed=0):
    """(value, low, high): 95% interval of metric(y, score), resampling whole reviewers (`groups`)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    values = [metric(y[take], score[take]) for take in _resamples(groups, n, seed) if 0 < y[take].sum() < len(take)]
    return (float(metric(y, score)), *_interval(values))


def paired_bootstrap(y, score_a, score_b, groups, metric, n=1000, seed=0):
    """metric(y, a) - metric(y, b) with a 95% interval, resampling whole reviewers (`groups`).

    `metric(y, score) -> float`. A score may be a 0/1 flag, so two rules with different cutoffs can be
    compared. Resamples where the metric is undefined (one class, or NaN) are skipped.
    Returns (difference, low, high).
    """
    y, a, b = np.asarray(y), np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    diffs = [metric(y[take], a[take]) - metric(y[take], b[take])
             for take in _resamples(groups, n, seed) if 0 < y[take].sum() < len(take)]
    return (float(metric(y, a) - metric(y, b)), *_interval(diffs))
