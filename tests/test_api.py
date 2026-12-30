import logging

import joblib
import pytest
from fastapi.testclient import TestClient

from fraud.api import create_app
from fraud.data import DEFAULT_VAL_END
from fraud.report import MAIN_LIMIT, at_limit
from fraud.train import run

PAYMENT = {"type": "TRANSFER", "amount": 1_500_000.0, "hour": 3}


@pytest.fixture(scope="module")
def trained(paysim, tmp_path_factory):
    folder = tmp_path_factory.mktemp("api")
    return run(paysim, folder / "models", folder / "reports"), folder / "models"


@pytest.fixture(scope="module")
def client(trained):
    with TestClient(create_app(trained[1] / "xgboost_no_balance.joblib")) as client:
        yield client


def test_health_reports_the_model_version(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert len(body["model_version"]) == 12


def test_predict_returns_a_consistent_decision(client):
    response = client.post("/predict", json=PAYMENT)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["expected_loss"] == pytest.approx(body["fraud_probability"] * PAYMENT["amount"])
    assert body["review"] == (body["expected_loss"] >= body["review_threshold"])


def test_api_flags_exactly_the_payments_in_the_report(client, paysim, trained):
    """The service must reproduce the evaluated model, not a slightly different one."""
    report, _ = trained
    row = next(
        r
        for r in report["results"]
        if (r["model"], r["features"], r["ranking"]) == ("xgboost", "no_balance", "expected loss")
    )
    expected = at_limit(row, MAIN_LIMIT)["test"]
    caught = alerts = 0
    for payment in paysim[paysim["step"] > DEFAULT_VAL_END].itertuples():
        body = {"type": payment.type, "amount": payment.amount, "hour": (payment.step - 1) % 24}
        if client.post("/predict", json=body).json()["review"]:
            alerts += 1
            caught += payment.isFraud
    assert (alerts, caught) == (expected["alerts"], expected["true_positives"])
    assert alerts > 0


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"type": "CRYPTO"}, "type"),
        ({"amount": -1}, "amount"),
        ({"amount": "lots"}, "amount"),
        ({"hour": 24}, "hour"),
        ({"hour": 3.5}, "hour"),
        ({"newbalanceDest": 5}, "newbalanceDest"),
    ],
)
def test_rejects_bad_input_without_repeating_it(client, change, field):
    response = client.post("/predict", json={**PAYMENT, **change})
    assert response.status_code == 422
    assert [p["field"] for p in response.json()["detail"]] == [field]
    assert "CRYPTO" not in response.text and "lots" not in response.text


def test_docs_describe_the_real_error_format(client):
    spec = client.get("/openapi.json").json()
    error = spec["paths"]["/predict"]["post"]["responses"]["422"]
    assert error["content"]["application/json"]["schema"]["$ref"].endswith("/InvalidRequest")


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "1e400"])
def test_rejects_amounts_that_are_not_real_numbers(client, amount):
    body = f'{{"type": "TRANSFER", "amount": {amount}, "hour": 3}}'
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("missing", ["type", "amount", "hour"])
def test_every_field_is_required(client, missing):
    body = {key: value for key, value in PAYMENT.items() if key != missing}
    assert client.post("/predict", json=body).status_code == 422


def test_logs_the_decision_but_not_the_payment(client, caplog):
    with caplog.at_level(logging.INFO, logger="fraud.api"):
        body = client.post("/predict", json={**PAYMENT, "amount": 7654321.0}).json()
    text = caplog.text
    assert body["request_id"] in text and body["model_version"] in text
    assert "7654321" not in text and "TRANSFER" not in text
    assert str(int(body["expected_loss"])) not in text or body["expected_loss"] < 1000


def test_does_not_start_without_a_usable_model(trained, tmp_path):
    def start(path):
        with TestClient(create_app(path)):
            pass

    with pytest.raises(FileNotFoundError, match="make train"):
        start(tmp_path / "missing.joblib")
    with pytest.raises(ValueError, match="no_balance"):
        start(trained[1] / "xgboost_with_balance.joblib")

    saved = joblib.load(trained[1] / "xgboost_no_balance.joblib")
    del saved["thresholds"]
    joblib.dump(saved, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="make report"):
        start(tmp_path / "old.joblib")


def test_model_that_flags_nothing_never_asks_for_review(trained, tmp_path):
    saved = joblib.load(trained[1] / "xgboost_no_balance.joblib")
    saved["thresholds"]["expected loss"] = None
    joblib.dump(saved, tmp_path / "quiet.joblib")
    with TestClient(create_app(tmp_path / "quiet.joblib")) as client:
        body = client.post("/predict", json=PAYMENT).json()
    assert body["review"] is False
    assert body["review_threshold"] is None
