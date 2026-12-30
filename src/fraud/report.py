"""Compare the saved models without retraining: ``make report`` or ``python -m fraud.report``.

Thresholds are set on validation for several review limits, then applied unchanged to test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud.data import (
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    SplitData,
    drop_unusable_columns,
    load_raw,
    time_split,
)
from fraud.evaluate import evaluate, pr_auc, threshold_for_limit
from fraud.features import FEATURE_SETS, build_features

RISKY_TYPES = ("TRANSFER", "CASH_OUT")
MODEL_NAMES = ("logistic", "xgboost")
# Share of all transactions a review team can check. An assumption: change it to fit the team.
REVIEW_LIMITS = (0.005, 0.01, 0.02, 0.05)
MAIN_LIMIT = 0.01
# Two ways to order payments for review, using the same model:
# - likelihood: the model's fraud probability
# - expected loss: that probability times the amount, i.e. the money likely to be lost
RANKINGS = ("likelihood", "expected loss")


def rule_scores(df: pd.DataFrame) -> np.ndarray:
    """Baseline without machine learning: the bigger a transfer or cash-out, the riskier."""
    return np.where(df["type"].astype(str).isin(RISKY_TYPES), df["amount"], 0.0)


def score(model, df: pd.DataFrame, feature_set: str) -> np.ndarray:
    return model.predict_proba(build_features(df, feature_set))[:, 1]


def rank(probability: np.ndarray, amount: pd.Series, ranking: str) -> np.ndarray:
    """Turn fraud probabilities into the score that decides what is reviewed first."""
    if ranking not in RANKINGS:
        raise ValueError(f"ranking must be one of {RANKINGS}, got {ranking!r}")
    probability = np.asarray(probability, dtype="float64")
    return probability * amount.to_numpy() if ranking == "expected loss" else probability


def model_path(models_dir: Path, name: str, feature_set: str) -> Path:
    return models_dir / f"{name}_{feature_set}.joblib"


def split_and_check(df: pd.DataFrame, train_end: int, val_end: int) -> SplitData:
    split = time_split(drop_unusable_columns(df), train_end, val_end)
    for name, part in (("train", split.train), ("validation", split.val), ("test", split.test)):
        if part["isFraud"].nunique() < 2:
            raise ValueError(f"The {name} period needs both fraud and legitimate transactions")
    return split


def assess(
    name: str, features: str, ranking: str, split: SplitData, val_scores, test_scores
) -> dict:
    limits = []
    for limit in REVIEW_LIMITS:
        threshold = threshold_for_limit(val_scores, limit)
        limits.append(
            {
                "limit": limit,
                # JSON has no infinity, which means "flag nothing".
                "threshold": threshold if np.isfinite(threshold) else None,
                "validation": evaluate(
                    split.val["isFraud"], val_scores, split.val["amount"], threshold
                ),
                "test": evaluate(
                    split.test["isFraud"], test_scores, split.test["amount"], threshold
                ),
            }
        )
    return {
        "model": name,
        "features": features,
        "ranking": ranking,
        "pr_auc_validation": pr_auc(split.val["isFraud"], val_scores),
        "pr_auc_test": pr_auc(split.test["isFraud"], test_scores),
        "limits": limits,
    }


def at_limit(row: dict, limit: float) -> dict:
    return next(entry for entry in row["limits"] if entry["limit"] == limit)


def write_report(split: SplitData, models_dir: Path, reports_dir: Path, val_end: int) -> dict:
    """Score every saved model, store its thresholds with it, and write the reports."""
    missing = [
        path.name
        for feature_set in FEATURE_SETS
        for name in MODEL_NAMES
        if not (path := model_path(models_dir, name, feature_set)).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Run `make train` first. Missing: {', '.join(missing)}")

    results = [
        assess(
            "rule",
            "type and amount",
            "amount",
            split,
            rule_scores(split.val),
            rule_scores(split.test),
        )
    ]
    for feature_set in FEATURE_SETS:
        for name in MODEL_NAMES:
            path = model_path(models_dir, name, feature_set)
            saved = joblib.load(path)
            val = score(saved["model"], split.val, feature_set)
            test = score(saved["model"], split.test, feature_set)
            thresholds = {}
            for ranking in RANKINGS:
                row = assess(
                    name,
                    feature_set,
                    ranking,
                    split,
                    rank(val, split.val["amount"], ranking),
                    rank(test, split.test["amount"], ranking),
                )
                results.append(row)
                thresholds[ranking] = at_limit(row, MAIN_LIMIT)["threshold"]
            saved.pop("threshold", None)  # written by earlier versions, for likelihood only
            joblib.dump({**saved, "thresholds": thresholds, "review_limit": MAIN_LIMIT}, path)

    report = {
        "val_end": val_end,
        "main_limit": MAIN_LIMIT,
        "periods": {
            period: {
                "rows": len(part),
                "frauds": int(part["isFraud"].sum()),
                "fraud_rate": float(part["isFraud"].mean()),
            }
            for period, part in (
                ("train", split.train),
                ("validation", split.val),
                ("test", split.test),
            )
        },
        "results": results,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (reports_dir / "results.md").write_text(results_markdown(report))
    return report


def results_markdown(report: dict) -> str:
    test, main = report["periods"]["test"], report["main_limit"]
    lines = [
        "# Model results",
        "",
        "Generated by `make train` or `make report`. Do not edit by hand.",
        "",
        f"Test period (step > {report['val_end']}): {test['rows']:,} transactions, "
        f"{test['frauds']:,} fraudulent ({test['fraud_rate']:.2%}). "
        "Random guessing would score a PR-AUC equal to that fraud rate.",
        "",
        f"## When the team can review {main:.1%} of transactions",
        "",
        "| Model | Features | Ranked by | PR-AUC (validation) | PR-AUC (test) | Alerts "
        "| Share flagged "
        "| Precision | Fraud caught | Fraud money caught | Missed frauds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        t = at_limit(row, main)["test"]
        lines.append(
            f"| {row['model']} | {row['features']} | {row['ranking']} "
            f"| {row['pr_auc_validation']:.3f} "
            f"| {row['pr_auc_test']:.3f} | {t['alerts']:,} | {t['alert_rate']:.2%} "
            f"| {t['precision']:.1%} | {t['recall']:.1%} | {t['amount_recall']:.1%} "
            f"| {t['false_negatives']:,} |"
        )
    limits = [entry["limit"] for entry in report["results"][0]["limits"]]
    lines += [
        "",
        "## At other review limits",
        "",
        "Each cell shows frauds caught / fraud money caught, then the share of test transactions "
        "flagged.",
        "",
        "| Model | Features | Ranked by | "
        + " | ".join(f"{limit:.1%} limit" for limit in limits)
        + " |",
        "|---|---|---|" + "---|" * len(limits),
    ]
    for row in report["results"]:
        cells = " | ".join(
            f"{e['test']['recall']:.0%} / {e['test']['amount_recall']:.0%} "
            f"({e['test']['alert_rate']:.2%})"
            for e in row["limits"]
        )
        lines.append(f"| {row['model']} | {row['features']} | {row['ranking']} | {cells} |")
    lines += [
        "",
        "Thresholds are set on the validation period and applied unchanged to the later test "
        "period, so the share flagged can differ from the limit.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="path to the PaySim CSV (default: the one in data/)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    print("Loading data...")
    split = split_and_check(load_raw(args.data), DEFAULT_TRAIN_END, DEFAULT_VAL_END)
    print("Scoring the saved models...")
    write_report(split, args.models_dir, args.reports_dir, DEFAULT_VAL_END)
    print((args.reports_dir / "results.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
