"""The fraud-scoring API: ``make serve``, then open http://127.0.0.1:8000/docs.

It has no sign-in, so do not put it on the public internet as it is.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fraud.metrics import Metrics
from fraud.schemas import Decision, Health, InvalidRequest, Payment
from fraud.service import FraudModel

DEFAULT_MODEL = "released/model.joblib"
# Checks made by machines every few seconds, which would drown out the real traffic.
UNCOUNTED = {"/health", "/metrics"}
logger = logging.getLogger("fraud.api")


def create_app(model_path: Path | None = None) -> FastAPI:
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Without a usable model the service must not start.
        path = model_path or Path(os.environ.get("FRAUD_MODEL_PATH", DEFAULT_MODEL))
        app.state.model = model = FraudModel.load(path)
        metrics.describe_model(model.version, model.review_limit)
        logger.info("model loaded version=%s", model.version)
        yield

    app = FastAPI(
        title="Fraud Detection API",
        description="Scores a payment and says whether a person should review it. Demo only: "
        "the model was trained on synthetic data.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def count_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in UNCOUNTED:
            return await call_next(request)
        started = time.perf_counter()
        status = 500  # what the caller gets if anything below raises
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Unknown addresses share one label, or a scanner could create endless metrics.
            endpoint = "/predict" if request.url.path == "/predict" else "other"
            metrics.record_request(endpoint, status, time.perf_counter() - started)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Say what is wrong without repeating the submitted values.
        problems = [
            {"field": ".".join(str(part) for part in e["loc"][1:]), "problem": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": problems})

    @app.get("/health")
    def health(request: Request) -> Health:
        return Health(status="ok", model_version=request.app.state.model.version)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", responses={422: {"model": InvalidRequest}})
    def predict(payment: Payment, request: Request) -> Decision:
        started = time.perf_counter()
        model: FraudModel = request.app.state.model
        probability, loss, review = model.assess(payment.type, payment.amount, payment.hour)
        metrics.record_decision(probability, review)
        decision = Decision(
            request_id=str(uuid.uuid4()),
            fraud_probability=probability,
            expected_loss=loss,
            review=review,
            review_threshold=model.threshold,
            model_version=model.version,
        )
        # Never log the payment. Expected loss is left out too: it would reveal the amount.
        logger.info(
            "scored request_id=%s model=%s probability=%.6f review=%s ms=%.1f",
            decision.request_id,
            model.version,
            probability,
            review,
            (time.perf_counter() - started) * 1000,
        )
        return decision

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),  # this computer only, unless told otherwise
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
