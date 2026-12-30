import json

import joblib
import numpy as np
import pytest

from fraud.train import run, score


@pytest.fixture(scope="module")
def trained(paysim, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    return run(paysim, folder / "models", folder / "reports"), folder


def test_reports_every_model_and_beats_random_guessing(trained):
    results, _ = trained
    assert [(r["model"], r["features"]) for r in results] == [
        ("rule", "type and amount"),
        ("logistic", "no_balance"),
        ("xgboost", "no_balance"),
        ("logistic", "with_balance"),
        ("xgboost", "with_balance"),
    ]
    for row in results:
        assert row["test"]["pr_auc"] > 2 * row["test"]["fraud_rate"]


def test_threshold_comes_from_validation_and_is_reused_on_test(trained):
    results, _ = trained
    for row in results:
        assert row["validation"]["threshold"] == row["test"]["threshold"]


def test_changing_the_test_period_changes_no_model_or_threshold(paysim, trained, tmp_path):
    """Guards against test data leaking into training or threshold choice."""
    results, _ = trained
    altered = paysim.copy()
    late = altered["step"] > 680
    altered.loc[late, "amount"] = altered.loc[late, "amount"] * 7 + 1
    again = run(altered, tmp_path / "models", tmp_path / "reports")
    for before, after in zip(results, again, strict=True):
        assert before["validation"] == after["validation"]


def test_saved_model_gives_the_same_scores(paysim, trained):
    results, folder = trained
    saved = joblib.load(folder / "models" / "xgboost_no_balance.joblib")
    test = paysim[paysim["step"] > 680]
    flagged = score(saved["model"], test, saved["feature_set"]) >= saved["threshold"]
    row = next(r for r in results if (r["model"], r["features"]) == ("xgboost", "no_balance"))
    assert np.sum(flagged) == row["test"]["true_positives"] + row["test"]["false_positives"]


def test_writes_valid_reports(trained):
    _, folder = trained
    report = json.loads((folder / "reports" / "metrics.json").read_text())
    assert len(report["results"]) == 5
    assert "| xgboost | with_balance |" in (folder / "reports" / "results.md").read_text()


def test_refuses_a_period_without_fraud(paysim, tmp_path):
    no_late_fraud = paysim.copy()
    no_late_fraud.loc[no_late_fraud["step"] > 680, "isFraud"] = 0
    with pytest.raises(ValueError, match="test period"):
        run(no_late_fraud, tmp_path / "models", tmp_path / "reports")
