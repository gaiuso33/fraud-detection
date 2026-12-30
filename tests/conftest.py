import numpy as np
import pandas as pd
import pytest


def make_paysim(n: int, seed: int = 0, fraud_rate: float = 0.02) -> pd.DataFrame:
    """Made-up data with PaySim's columns. Fraud is larger and only in transfers and cash-outs."""
    rng = np.random.default_rng(seed)
    kinds = np.array(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
    kind = rng.choice(kinds, n, p=[0.22, 0.35, 0.01, 0.34, 0.08])
    risky = np.isin(kind, ["CASH_OUT", "TRANSFER"])
    fraud = risky & (rng.random(n) < fraud_rate / 0.43)
    amount = np.where(fraud, rng.lognormal(13, 1.3, n), rng.lognormal(11, 1.5, n))
    old_orig = np.where(fraud, amount, rng.lognormal(10, 2, n))
    old_dest = rng.lognormal(11, 2, n)
    return pd.DataFrame(
        {
            "step": np.sort(rng.integers(1, 744, n)).astype("int32"),
            "type": pd.Categorical(kind),
            "amount": amount,
            "nameOrig": "C1",
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": np.maximum(old_orig - amount, 0),
            "nameDest": "C2",
            "oldbalanceDest": old_dest,
            "newbalanceDest": np.where(fraud, old_dest, old_dest + amount),
            "isFraud": fraud.astype("int8"),
            "isFlaggedFraud": np.zeros(n, dtype="int8"),
        }
    )


@pytest.fixture(scope="session")
def paysim() -> pd.DataFrame:
    return make_paysim(20_000)
