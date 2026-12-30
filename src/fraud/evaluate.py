"""Metrics and the cost-based decision threshold."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def total_cost(y: np.ndarray, flagged: np.ndarray, amount: np.ndarray, alert_cost: float) -> float:
    """Money lost to missed fraud, plus a fixed cost for reviewing every alert."""
    y, flagged = np.asarray(y, dtype=bool), np.asarray(flagged, dtype=bool)
    return float(np.asarray(amount)[y & ~flagged].sum() + alert_cost * flagged.sum())


def choose_threshold(
    y: np.ndarray, scores: np.ndarray, amount: np.ndarray, alert_cost: float
) -> float:
    """The score cut-off with the lowest total cost. Flag a transaction when score >= threshold.

    Call this on validation data only, never on the test set. Returns ``inf`` when
    flagging nothing is cheapest.
    """
    y, scores = np.asarray(y, dtype=bool), np.asarray(scores, dtype="float64")
    amount = np.asarray(amount, dtype="float64")
    if len(scores) == 0:
        raise ValueError("Cannot choose a threshold without any scores")

    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    saved = np.cumsum(np.where(y[order], amount[order], 0.0))
    alerts = np.arange(1, len(ranked) + 1)
    cost = amount[y].sum() - saved + alert_cost * alerts

    # Equal scores are always flagged together, so only the last of each group is a real option.
    last_of_group = np.append(ranked[1:] != ranked[:-1], True)
    cost, ranked = cost[last_of_group], ranked[last_of_group]
    best = int(np.argmin(cost))
    return float(ranked[best]) if cost[best] < amount[y].sum() else float("inf")


def evaluate(
    y: np.ndarray, scores: np.ndarray, amount: np.ndarray, threshold: float, alert_cost: float
) -> dict[str, float | int]:
    """Threshold-free quality (PR-AUC) plus results at one threshold."""
    y, scores = np.asarray(y, dtype=bool), np.asarray(scores, dtype="float64")
    amount = np.asarray(amount, dtype="float64")
    flagged = scores >= threshold
    caught = int((y & flagged).sum())
    frauds, alerts = int(y.sum()), int(flagged.sum())
    return {
        "rows": len(y),
        "frauds": frauds,
        # PR-AUC of random guessing equals the fraud rate, so always read the two together.
        "fraud_rate": frauds / len(y),
        "pr_auc": float(average_precision_score(y, scores)),
        "threshold": float(threshold),
        "precision": caught / alerts if alerts else 0.0,
        "recall": caught / frauds if frauds else 0.0,
        "true_positives": caught,
        "false_positives": alerts - caught,
        "false_negatives": frauds - caught,
        "true_negatives": int((~y & ~flagged).sum()),
        "cost": total_cost(y, flagged, amount, alert_cost),
        "cost_without_model": float(amount[y].sum()),
    }
