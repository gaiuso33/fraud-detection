"""Turn PaySim rows into model inputs.

Two feature sets are kept side by side, because PaySim's balance columns make fraud
unrealistically easy to spot (see docs/MODEL_CARD.md):

- ``no_balance``: only what is known when a payment is requested, and nothing about balances.
- ``with_balance``: adds the balance columns, including the ones recorded *after* the payment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRANSACTION_TYPES: list[str] = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
BALANCE_COLUMNS: list[str] = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
FEATURE_SETS: tuple[str, ...] = ("no_balance", "with_balance")


def build_features(df: pd.DataFrame, feature_set: str = "no_balance") -> pd.DataFrame:
    """Return a float32 feature table with the same index and a fixed column order."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    kinds = df["type"].astype(str)
    unknown = set(kinds.unique()) - set(TRANSACTION_TYPES)
    if unknown:
        raise ValueError(f"Unknown transaction types: {sorted(unknown)}")

    out: dict[str, pd.Series] = {
        "amount": df["amount"],
        "log_amount": np.log1p(df["amount"]),
        # `step` itself is left out: the test period is later than anything seen in training.
        "hour": (df["step"] - 1) % 24,
    }
    for kind in TRANSACTION_TYPES:
        out[f"type_{kind}"] = kinds == kind

    if feature_set == "with_balance":
        for column in BALANCE_COLUMNS:
            out[column] = df[column]
        # How far the recorded balances are from what the amount implies.
        out["orig_error"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        out["dest_error"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    return pd.DataFrame({name: values.astype("float32") for name, values in out.items()})
