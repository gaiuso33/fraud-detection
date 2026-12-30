"""The released model must keep giving the answers it was released with.

A failure here usually means a library upgrade changed how the saved file is read.
"""

from pathlib import Path

import pytest

from fraud.service import FraudModel

RELEASED = Path(__file__).parents[1] / "released" / "model.joblib"


@pytest.fixture(scope="module")
def model():
    return FraudModel.load(RELEASED)


def test_version_and_threshold(model):
    assert model.version == "0990a2033289"
    assert model.threshold == pytest.approx(96821.257143, abs=1e-3)


@pytest.mark.parametrize(
    ("payment", "probability", "review"),
    [
        (("TRANSFER", 1_500_000, 3), 0.8482102, True),
        (("TRANSFER", 5_000_000, 3), 0.9157337, True),
        (("CASH_OUT", 200_000, 14), 0.0004410, False),
        (("PAYMENT", 5_000, 12), 0.0000045, False),
    ],
)
def test_known_payments(model, payment, probability, review):
    got, _, flagged = model.assess(*payment)
    assert got == pytest.approx(probability, abs=1e-6)
    assert flagged is review
