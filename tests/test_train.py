import json

import joblib
import pytest

from fraud.data import DEFAULT_TRAIN_END, DEFAULT_VAL_END
from fraud.report import (
    MAIN_LIMIT,
    RANKINGS,
    at_limit,
    rank,
    score,
    split_and_check,
    write_report,
)
from fraud.train import run


@pytest.fixture(scope="module")
def trained(paysim, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    return run(paysim, folder / "models", folder / "reports"), folder


def test_reports_every_model_and_beats_random_guessing(trained):
    report, _ = trained
    assert [(r["model"], r["features"], r["ranking"]) for r in report["results"]] == [
        ("rule", "type and amount", "amount"),
        ("logistic", "no_balance", "likelihood"),
        ("logistic", "no_balance", "expected loss"),
        ("xgboost", "no_balance", "likelihood"),
        ("xgboost", "no_balance", "expected loss"),
        ("logistic", "with_balance", "likelihood"),
        ("logistic", "with_balance", "expected loss"),
        ("xgboost", "with_balance", "likelihood"),
        ("xgboost", "with_balance", "expected loss"),
    ]
    for row in report["results"]:
        assert row["pr_auc_test"] > 2 * report["periods"]["test"]["fraud_rate"]


def test_every_model_respects_the_review_limit_on_validation(trained):
    report, _ = trained
    for row in report["results"]:
        for entry in row["limits"]:
            assert entry["validation"]["alert_rate"] <= entry["limit"]


def test_changing_the_test_period_changes_no_model_or_threshold(paysim, trained, tmp_path):
    """Guards against test data leaking into training or threshold choice."""
    report, _ = trained
    altered = paysim.copy()
    late = altered["step"] > DEFAULT_VAL_END
    altered.loc[late, "amount"] = altered.loc[late, "amount"] * 7 + 1
    again = run(altered, tmp_path / "models", tmp_path / "reports")
    for before, after in zip(report["results"], again["results"], strict=True):
        assert before["pr_auc_validation"] == after["pr_auc_validation"]
        for old, new in zip(before["limits"], after["limits"], strict=True):
            assert (old["threshold"], old["validation"]) == (new["threshold"], new["validation"])


@pytest.mark.parametrize("ranking", RANKINGS)
def test_saved_model_and_thresholds_reproduce_the_report(paysim, trained, ranking):
    report, folder = trained
    saved = joblib.load(folder / "models" / "xgboost_no_balance.joblib")
    test = paysim[paysim["step"] > DEFAULT_VAL_END]
    probability = score(saved["model"], test, saved["feature_set"])
    flagged = rank(probability, test["amount"], ranking) >= saved["thresholds"][ranking]
    row = next(r for r in report["results"] if (r["model"], r["ranking"]) == ("xgboost", ranking))
    assert flagged.sum() == at_limit(row, MAIN_LIMIT)["test"]["alerts"]


def test_expected_loss_weighs_probability_by_amount(paysim):
    amount = paysim["amount"].head(2).copy()
    amount[:] = [1_000_000.0, 100.0]
    probability = [0.1, 0.9]
    assert rank(probability, amount, "likelihood").argmax() == 1
    assert rank(probability, amount, "expected loss").tolist() == pytest.approx([100_000, 90])
    with pytest.raises(ValueError, match="ranking"):
        rank(probability, amount, "luck")


def test_report_can_be_rebuilt_without_retraining(paysim, trained):
    report, folder = trained
    split = split_and_check(paysim, DEFAULT_TRAIN_END, DEFAULT_VAL_END)
    again = write_report(split, folder / "models", folder / "again", DEFAULT_VAL_END)
    assert again == report
    assert json.loads((folder / "again" / "metrics.json").read_text()) == report
    assert "| xgboost | with_balance |" in (folder / "again" / "results.md").read_text()


def test_report_asks_for_training_when_models_are_missing(paysim, tmp_path):
    split = split_and_check(paysim, DEFAULT_TRAIN_END, DEFAULT_VAL_END)
    with pytest.raises(FileNotFoundError, match="make train"):
        write_report(split, tmp_path, tmp_path, DEFAULT_VAL_END)


def test_refuses_a_period_without_fraud(paysim, tmp_path):
    no_late_fraud = paysim.copy()
    no_late_fraud.loc[no_late_fraud["step"] > DEFAULT_VAL_END, "isFraud"] = 0
    with pytest.raises(ValueError, match="test period"):
        run(no_late_fraud, tmp_path / "models", tmp_path / "reports")
