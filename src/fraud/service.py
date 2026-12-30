"""Loads a saved model and applies it to one payment. No web code here."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud.features import build_features
from fraud.report import rank

SERVED_FEATURES = "no_balance"
SERVED_RANKING = "expected loss"


@dataclass(frozen=True)
class FraudModel:
    model: Any
    threshold: float | None
    version: str
    review_limit: float

    @classmethod
    def load(cls, path: Path) -> FraudModel:
        """Read a model written by ``make train``. Only load files you trust: joblib runs code."""
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}. Run `make train` first.")
        saved = joblib.load(path)
        if saved.get("feature_set") != SERVED_FEATURES:
            raise ValueError(f"The API needs a {SERVED_FEATURES!r} model, got {path.name}")
        if SERVED_RANKING not in saved.get("thresholds", {}):
            raise ValueError(f"{path.name} has no expected-loss threshold. Run `make report`.")
        if hasattr(saved["model"], "n_jobs"):
            saved["model"].set_params(n_jobs=1)  # one payment at a time gains nothing from threads
        version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        threshold = saved["thresholds"][SERVED_RANKING]
        return cls(saved["model"], threshold, version, saved["review_limit"])

    def assess(self, kind: str, amount: float, hour: int) -> tuple[float, float, bool]:
        """Return the fraud probability, the expected loss and whether to review the payment."""
        # `step` counts hours from 1, and the features only use its hour of the day.
        row = pd.DataFrame({"type": [kind], "amount": [float(amount)], "step": [hour + 1]})
        probability = self.model.predict_proba(build_features(row, SERVED_FEATURES))[:, 1]
        loss = float(rank(probability, row["amount"], SERVED_RANKING)[0])
        return float(probability[0]), loss, self.threshold is not None and loss >= self.threshold
