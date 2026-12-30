"""Train and compare the models: ``make train`` or ``python -m fraud.train``.

Models learn from the training period only. ``fraud.report`` then compares them.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.data import DEFAULT_TRAIN_END, DEFAULT_VAL_END, SplitData, load_raw
from fraud.features import FEATURE_SETS, build_features
from fraud.report import model_path, split_and_check, write_report

SEED = 42


def fit_logistic(split: SplitData, feature_set: str):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    return model.fit(build_features(split.train, feature_set), split.train["isFraud"])


def fit_xgboost(split: SplitData, feature_set: str):
    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.1,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=SEED,
        n_jobs=-1,
    )
    return model.fit(
        build_features(split.train, feature_set),
        split.train["isFraud"],
        eval_set=[(build_features(split.val, feature_set), split.val["isFraud"])],
        verbose=False,
    )


MODELS = {"logistic": fit_logistic, "xgboost": fit_xgboost}


def run(
    df: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path,
    *,
    train_end: int = DEFAULT_TRAIN_END,
    val_end: int = DEFAULT_VAL_END,
) -> dict:
    """Train and save every model, then write and return the comparison report."""
    split = split_and_check(df, train_end, val_end)
    models_dir.mkdir(parents=True, exist_ok=True)
    for feature_set in FEATURE_SETS:
        for name, fit in MODELS.items():
            started = time.perf_counter()
            model = fit(split, feature_set)
            columns = list(build_features(split.val.head(1), feature_set).columns)
            joblib.dump(
                {"model": model, "feature_set": feature_set, "columns": columns},
                model_path(models_dir, name, feature_set),
            )
            print(f"Trained {name} ({feature_set}) in {time.perf_counter() - started:.0f}s")
    return write_report(split, models_dir, reports_dir, val_end)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="path to the PaySim CSV (default: the one in data/)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    print("Loading data...")
    run(load_raw(args.data), args.models_dir, args.reports_dir)
    print((args.reports_dir / "results.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
