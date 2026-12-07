"""Pydantic schemas for the ScrollSafe FastAPI inference service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SensitivityLevel = Literal["low", "medium", "high"]
TrendDirection = Literal["improving", "stable", "declining"]


class PostItem(BaseModel):
    """Single social feed post submitted for classification."""

    id: str = Field(..., min_length=1, description="Unique DOM identifier for the post")
    text: str = Field(..., description="Extracted plain text content of the post")


class PredictBatchRequest(BaseModel):
    """Batch classification request from the Chrome extension."""

    posts: list[PostItem] = Field(default_factory=list)
    blocked_keywords: list[str] = Field(default_factory=list)
    sensitivity: SensitivityLevel = "medium"


class PostPrediction(BaseModel):
    """Per-post classification, blur decision, and harm breakdown."""

    id: str
    should_blur: bool
    reasons: list[str]
    scores: dict[str, float]
    harm_score: float


class SessionStats(BaseModel):
    """Live in-memory session wellbeing statistics."""

    ema_wellbeing: float
    trend: TrendDirection
    trend_slope: float
    posts_scanned: int
    posts_blurred: int
    category_counts: dict[str, int]
    history: list[float]


class PredictBatchResponse(BaseModel):
    """Response payload for /predict-batch."""

    predictions: list[PostPrediction]
    session: SessionStats


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    models_loaded: bool
