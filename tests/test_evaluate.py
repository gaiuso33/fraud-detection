import numpy as np
import pytest

from fraud.evaluate import choose_threshold, evaluate, total_cost


def test_cost_counts_missed_fraud_and_every_alert():
    y, flagged = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    assert total_cost(y, flagged, np.array([100, 300, 50, 50]), alert_cost=10) == 300 + 2 * 10


@pytest.mark.parametrize("seed", range(20))
def test_threshold_matches_trying_every_option(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(60) < 0.3
    scores = rng.integers(0, 12, 60) / 12  # plenty of ties
    amount = rng.integers(1, 100, 60).astype(float)
    options = [*np.unique(scores), np.inf]
    best = min(total_cost(y, scores >= t, amount, 25) for t in options)
    chosen = choose_threshold(y, scores, amount, 25)
    assert total_cost(y, scores >= chosen, amount, 25) == pytest.approx(best)


def test_flags_nothing_when_alerts_cost_more_than_the_fraud():
    assert choose_threshold([1, 0], [0.9, 0.1], [5.0, 5.0], alert_cost=100) == float("inf")


def test_evaluate_counts():
    result = evaluate([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], [100.0, 300.0, 50.0, 50.0], 0.5, 10)
    assert (result["true_positives"], result["false_positives"]) == (1, 1)
    assert (result["false_negatives"], result["true_negatives"]) == (1, 1)
    assert result["precision"] == result["recall"] == 0.5
    assert result["fraud_rate"] == 0.5
    assert result["cost"] == 320
    assert result["cost_without_model"] == 400
