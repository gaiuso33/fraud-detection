"""Numbers the API publishes at /metrics for Prometheus. Totals only: never a payment's details."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    """One set per app, so several apps (as in the tests) never share counts."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "fraud_http_requests_total",
            "Requests answered, by endpoint and status code",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "fraud_http_request_duration_seconds",
            "Time taken to answer a request",
            ["endpoint"],
            buckets=(0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registry,
        )
        self.decisions = Counter(
            "fraud_decisions_total",
            "Payments scored, by whether they were sent for review",
            ["review"],
            registry=self.registry,
        )
        self.probability = Histogram(
            "fraud_probability",
            "Fraud probabilities given by the model",
            buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1),
            registry=self.registry,
        )
        self.model = Gauge(
            "fraud_model_info",
            "Always 1. The label says which model is being served",
            ["version"],
            registry=self.registry,
        )
        self.review_limit = Gauge(
            "fraud_review_limit_ratio",
            "The share of payments the review threshold was designed to flag",
            registry=self.registry,
        )
        # Start both at zero, so the review share is right from the first payment.
        for review in ("yes", "no"):
            self.decisions.labels(review=review)

    def describe_model(self, version: str, review_limit: float) -> None:
        self.model.labels(version=version).set(1)
        self.review_limit.set(review_limit)

    def record_decision(self, probability: float, review: bool) -> None:
        self.decisions.labels(review="yes" if review else "no").inc()
        self.probability.observe(probability)

    def record_request(self, endpoint: str, status: int, seconds: float) -> None:
        self.requests.labels(endpoint=endpoint, status=str(status)).inc()
        self.duration.labels(endpoint=endpoint).observe(seconds)
