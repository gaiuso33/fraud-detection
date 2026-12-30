from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud.api import create_app

RELEASED = Path(__file__).parents[1] / "released" / "model.joblib"
RISKY = {"type": "TRANSFER", "amount": 1_500_000, "hour": 3}
SAFE = {"type": "PAYMENT", "amount": 5_000, "hour": 12}


@pytest.fixture
def client():
    with TestClient(create_app(RELEASED), raise_server_exceptions=False) as client:
        yield client


def lines(client) -> set[str]:
    return set(client.get("/metrics").text.splitlines())


def test_describes_the_model_and_starts_from_zero(client):
    found = lines(client)
    assert 'fraud_model_info{version="0990a2033289"} 1.0' in found
    assert "fraud_review_limit_ratio 0.01" in found
    assert {f'fraud_decisions_total{{review="{r}"}} 0.0' for r in ("yes", "no")} <= found


def test_counts_decisions_and_probabilities(client):
    for payment in (RISKY, SAFE, SAFE):
        client.post("/predict", json=payment)
    found = lines(client)
    assert 'fraud_decisions_total{review="yes"} 1.0' in found
    assert 'fraud_decisions_total{review="no"} 2.0' in found
    assert "fraud_probability_count 3.0" in found
    assert 'fraud_probability_bucket{le="0.75"} 2.0' in found
    assert 'fraud_http_requests_total{endpoint="/predict",status="200"} 3.0' in found


def test_rejected_requests_are_counted_but_not_scored(client):
    client.post("/predict", json={**SAFE, "amount": -1})
    found = lines(client)
    assert 'fraud_http_requests_total{endpoint="/predict",status="422"} 1.0' in found
    assert "fraud_probability_count 0.0" in found


def test_crashes_are_counted_as_errors(client):
    client.app.state.model = None
    assert client.post("/predict", json=SAFE).status_code == 500
    assert 'fraud_http_requests_total{endpoint="/predict",status="500"} 1.0' in lines(client)


def test_unknown_addresses_share_one_label(client):
    for path in ("/admin", "/wp-login.php"):
        client.get(path)
    found = lines(client)
    assert 'fraud_http_requests_total{endpoint="other",status="404"} 2.0' in found
    assert not any("wp-login" in line for line in found)


def test_health_checks_are_not_counted(client):
    client.get("/health")
    assert not any(line.startswith("fraud_http_requests_total{") for line in lines(client))
