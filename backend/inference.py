"""Model loading and batched scikit-learn inference engine for ScrollSafe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from backend.keyword_filter import match_keywords
from backend.schemas import PostItem, PostPrediction, SensitivityLevel

TOXICITY_LABELS = ["toxic", "obscene", "threat", "insult"]
EMOTION_LABELS = ["joy", "sadness"]
BLUR_ML_LABELS = ["toxic", "obscene", "threat", "insult"]

SENSITIVITY_OFFSETS: dict[SensitivityLevel, float] = {
    "low": 0.10,
    "medium": 0.00,
    "high": -0.08,
}

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"


class InferenceEngine:
    """Loads bundled sklearn Pipelines once and executes vectorized batch scoring."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.toxicity_pipe: Any = None
        self.emotion_pipe: Any = None
        self.thresholds: dict[str, float] = {}
        self.models_loaded: bool = False

    def load(self) -> None:
        """Load both joblib pipelines and tuned thresholds from disk."""
        tox_path = self.artifacts_dir / "toxicity_pipeline.joblib"
        emo_path = self.artifacts_dir / "emotion_pipeline.joblib"
        thr_path = self.artifacts_dir / "thresholds.json"

        self.toxicity_pipe = joblib.load(tox_path)
        self.emotion_pipe = joblib.load(emo_path)
        self.thresholds = json.loads(thr_path.read_text(encoding="utf-8"))
        self.models_loaded = True

    def _effective_threshold(self, label: str, sensitivity: SensitivityLevel) -> float:
        base = float(self.thresholds.get(label, 0.5))
        adjusted = base + SENSITIVITY_OFFSETS[sensitivity]
        return float(min(0.95, max(0.15, adjusted)))

    def predict_batch(
        self,
        posts: list[PostItem],
        blocked_keywords: list[str],
        sensitivity: SensitivityLevel,
    ) -> tuple[list[PostPrediction], list[list[str]]]:
        """Score a batch of posts and return PostPredictions + triggered category lists."""
        if not self.models_loaded:
            raise RuntimeError("InferenceEngine models are not loaded.")

        if not posts:
            return [], []

        texts = [p.text for p in posts]
        tox_probs = self.toxicity_pipe.predict_proba(texts)
        emo_probs = self.emotion_pipe.predict_proba(texts)

        predictions: list[PostPrediction] = []
        triggered_per_post: list[list[str]] = []

        for idx, post in enumerate(posts):
            scores: dict[str, float] = {}
            for j, label in enumerate(TOXICITY_LABELS):
                scores[label] = round(float(tox_probs[idx, j]), 4)
            for j, label in enumerate(EMOTION_LABELS):
                scores[label] = round(float(emo_probs[idx, j]), 4)

            reasons: list[str] = []
            triggered_cats: list[str] = []

            # Check toxicity blur triggers against sensitivity-adjusted thresholds
            for label in BLUR_ML_LABELS:
                if scores[label] >= self._effective_threshold(label, sensitivity):
                    reasons.append(label.capitalize())
                    triggered_cats.append(label)

            # Track emotion detections for session analytics (joy/sadness do not blur alone)
            for emo_label in EMOTION_LABELS:
                if scores[emo_label] >= float(self.thresholds.get(emo_label, 0.5)):
                    triggered_cats.append(emo_label)

            # High sensitivity also flags intense sadness if clearly distressing
            if sensitivity == "high" and scores["sadness"] >= min(
                0.90, float(self.thresholds.get("sadness", 0.5)) + 0.10
            ):
                reasons.append("Distress")

            # Hybrid keyword filter
            kw_res = match_keywords(post.text, blocked_keywords)
            if kw_res["matched"]:
                kw_list = ", ".join(kw_res["matched_keywords"])
                reasons.append(f"Keyword ({kw_list})")
                triggered_cats.append("keyword")

            should_blur = len(reasons) > 0
            predictions.append(
                PostPrediction(
                    id=post.id,
                    should_blur=should_blur,
                    reasons=reasons,
                    scores=scores,
                    harm_score=0.0,  # populated by caller after SessionTracker update
                )
            )
            triggered_per_post.append(triggered_cats)

        return predictions, triggered_per_post
