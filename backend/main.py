"""FastAPI application entrypoint for ScrollSafe."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import InferenceEngine
from backend.schemas import (
    HealthResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    SessionStats,
)
from backend.session_tracker import SessionTracker

engine = InferenceEngine()
tracker = SessionTracker()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load ML pipelines and thresholds once at startup."""
    engine.load()
    yield


app = FastAPI(
    title="ScrollSafe Inference API",
    description="Real-time local ML toxicity, emotion, and hybrid keyword filter service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service and model readiness status."""
    return HealthResponse(status="ok", models_loaded=engine.models_loaded)


@app.post("/predict-batch", response_model=PredictBatchResponse)
def predict_batch(payload: PredictBatchRequest) -> PredictBatchResponse:
    """Classify a batch of posts and update rolling session wellbeing stats."""
    if not engine.models_loaded:
        raise HTTPException(status_code=503, detail="ML models are not loaded yet.")

    predictions, triggered_per_post = engine.predict_batch(
        posts=payload.posts,
        blocked_keywords=payload.blocked_keywords,
        sensitivity=payload.sensitivity,
    )

    for pred, triggered in zip(predictions, triggered_per_post):
        pred.harm_score = tracker.record_post(
            scores=pred.scores,
            should_blur=pred.should_blur,
            triggered_categories=triggered,
        )

    return PredictBatchResponse(
        predictions=predictions,
        session=tracker.get_stats(),
    )


@app.get("/session/stats", response_model=SessionStats)
def session_stats() -> SessionStats:
    """Return current EMA wellbeing score, trend, and category counts."""
    return tracker.get_stats()


@app.post("/session/reset", response_model=SessionStats)
def session_reset() -> SessionStats:
    """Reset session counters and EMA back to 100.0."""
    return tracker.reset()
