import numpy as np
import pytest

from fraud.evaluate import evaluate, threshold_for_limit


@pytest.mark.parametrize("seed", range(20))
def test_threshold_flags_as_many_as_possible_within_the_limit(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 40, 200) / 40  # plenty of ties
    limit = rng.uniform(0.02, 0.5)
    threshold = threshold_for_limit(scores, limit)
    options = [(scores >= t).sum() for t in [*np.unique(scores), np.inf]]
    assert (scores >= threshold).sum() == max(n for n in options if n <= limit * 200)


def test_flags_nothing_when_the_top_score_is_shared_by_too_many():
    assert threshold_for_limit([0.9] * 50 + [0.1] * 50, 0.1) == float("inf")


@pytest.mark.parametrize("limit", [0, 1, -0.1, 5])
def test_rejects_impossible_limits(limit):
    with pytest.raises(ValueError, match="limit"):
        threshold_for_limit([0.1, 0.2], limit)


def test_evaluate_counts():
    result = evaluate([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], [100.0, 300.0, 50.0, 50.0], 0.5)
    assert (result["true_positives"], result["false_positives"]) == (1, 1)
    assert (result["false_negatives"], result["true_negatives"]) == (1, 1)
    assert result["precision"] == result["recall"] == result["alert_rate"] == 0.5
    assert result["amount_recall"] == 0.25


def test_evaluate_when_nothing_is_flagged():
    result = evaluate([1, 0], [0.9, 0.1], [100.0, 50.0], float("inf"))
    assert result["alerts"] == result["precision"] == result["recall"] == 0
