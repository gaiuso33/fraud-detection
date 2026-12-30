"""Metrics, and a decision threshold set by how many alerts a team can review."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score


def threshold_for_limit(scores: np.ndarray, limit: float) -> float:
    """The lowest score cut-off that flags at most ``limit`` (a share, e.g. 0.01) of the scores.

    Flag a transaction when score >= threshold. Call this on validation scores, never on the
    test set. Equal scores are flagged together or not at all, so a model that gives many
    transactions the same score may flag fewer than the limit. Returns ``inf`` if even the
    top score is shared by too many.
    """
    if not 0 < limit < 1:
        raise ValueError(f"limit must be between 0 and 1, got {limit}")
    scores = np.asarray(scores, dtype="float64")
    if len(scores) == 0:
        raise ValueError("Cannot choose a threshold without any scores")

    values, counts = np.unique(scores, return_counts=True)
    flagged = np.cumsum(counts[::-1])[::-1]  # how many scores are >= each distinct value
    allowed = values[flagged <= math.floor(limit * len(scores))]
    return float(allowed[0]) if len(allowed) else float("inf")


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve. Random guessing scores the fraud rate."""
    return float(average_precision_score(np.asarray(y, dtype=bool), scores))


def evaluate(
    y: np.ndarray, scores: np.ndarray, amount: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """What happens when everything scoring at or above the threshold is reviewed."""
    y, scores = np.asarray(y, dtype=bool), np.asarray(scores, dtype="float64")
    amount = np.asarray(amount, dtype="float64")
    flagged = scores >= threshold
    caught = int((y & flagged).sum())
    frauds, alerts = int(y.sum()), int(flagged.sum())
    fraud_amount = float(amount[y].sum())
    return {
        "alerts": alerts,
        "alert_rate": alerts / len(y),
        "precision": caught / alerts if alerts else 0.0,
        "recall": caught / frauds if frauds else 0.0,
        "amount_recall": float(amount[y & flagged].sum()) / fraud_amount if fraud_amount else 0.0,
        "true_positives": caught,
        "false_positives": alerts - caught,
        "false_negatives": frauds - caught,
        "true_negatives": int((~y & ~flagged).sum()),
    }
