"""FastAPI inference service with Prometheus metrics."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from config.settings import settings
from serving.api.metrics import (
    FRAUD_FLAGGED,
    MODEL_VERSION_GAUGE,
    PREDICTION_COUNT,
    PREDICTION_LATENCY,
)
from serving.api.model_loader import loader
from serving.api.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    PredictionResult,
)


def _log_prediction(features: dict, proba: float, flagged: bool, version: str) -> None:
    path = settings.prediction_log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **features,
        "fraud_probability": proba,
        "predicted_fraud": int(flagged),
        "model_version": version,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    loader.load(force=True)
    yield


app = FastAPI(
    title="DriftWatch Fraud API",
    description="Production fraud detection with MLflow-backed champion model",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    state = loader.load()
    return HealthResponse(
        status="ok" if state.model else "degraded",
        model_version=state.version,
        model_loaded=state.model is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> PredictionResponse:
    state = loader.load()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    rows = [t.model_dump() for t in req.transactions]
    df = pd.DataFrame(rows)

    start = time.perf_counter()
    proba_matrix = state.model.predict_proba(df)
    proba_list = proba_matrix[:, 1].tolist()

    elapsed = time.perf_counter() - start
    PREDICTION_LATENCY.observe(elapsed)
    PREDICTION_COUNT.labels(model_version=state.version).inc(len(rows))
    MODEL_VERSION_GAUGE.labels(version=state.version).set(1)

    results: list[PredictionResult] = []
    for i, row in enumerate(rows):
        p = float(proba_list[i])
        flagged = p >= 0.5
        if flagged:
            FRAUD_FLAGGED.inc()
        _log_prediction(row, p, flagged, state.version)
        results.append(
            PredictionResult(fraud_probability=p, is_fraud=flagged, model_version=state.version)
        )

    return PredictionResponse(predictions=results, model_version=state.version)


@app.post("/reload")
def reload_model() -> dict:
    state = loader.load(force=True)
    return {"status": "reloaded", "model_version": state.version}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
