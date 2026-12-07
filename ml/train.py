"""Train TF-IDF + OneVsRest LogisticRegression pipelines and tune thresholds.

Bundles TfidfVectorizer and classifier inside sklearn.pipeline.Pipeline for both:
- Toxicity (4 classes: toxic, obscene, threat, insult)
- Emotion (2 classes: joy, sadness)

Sweeps decision thresholds from 0.30 to 0.85 (step 0.02) on the validation split
to maximize per-class F1 score and saves artifacts to `ml/artifacts/`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

TOXICITY_LABELS = ["toxic", "obscene", "threat", "insult"]
EMOTION_LABELS = ["joy", "sadness"]
THRESHOLD_GRID = np.round(np.arange(0.30, 0.851, 0.02), 2)


def build_pipeline(c_value: float = 1.5) -> Pipeline:
    """Create a lightweight sparse TF-IDF + OneVsRest LogisticRegression pipeline."""
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        strip_accents="unicode",
        dtype=np.float32,
    )
    classifier = OneVsRestClassifier(
        LogisticRegression(
            class_weight="balanced",
            C=c_value,
            max_iter=500,
            solver="liblinear",
            random_state=42,
        )
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def tune_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    """Sweep thresholds [0.30, 0.85] independently per class to maximize F1."""
    best_thresholds: dict[str, float] = {}
    for idx, label in enumerate(labels):
        col_true = y_true[:, idx]
        col_proba = y_proba[:, idx]
        best_thr = 0.50
        best_f1 = -1.0
        for thr in THRESHOLD_GRID:
            preds = (col_proba >= thr).astype(np.int8)
            score = f1_score(col_true, preds, zero_division=0)
            if score > best_f1:
                best_f1 = float(score)
                best_thr = float(thr)
        best_thresholds[label] = best_thr
        logger.info(
            "Tuned threshold for %-8s -> %.2f (val F1=%.4f)",
            label,
            best_thr,
            best_f1,
        )
    return best_thresholds


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train Toxicity Pipeline
    logger.info("Loading Jigsaw train/val splits...")
    jig_train = pd.read_parquet(DATA_DIR / "jigsaw_train.parquet")
    jig_val = pd.read_parquet(DATA_DIR / "jigsaw_val.parquet")

    t0 = time.perf_counter()
    toxicity_pipe = build_pipeline(c_value=1.5)
    toxicity_pipe.fit(
        jig_train["text"].tolist(),
        jig_train[TOXICITY_LABELS].to_numpy(dtype=np.int8),
    )
    logger.info("Trained toxicity pipeline in %.2fs", time.perf_counter() - t0)

    jig_val_proba = toxicity_pipe.predict_proba(jig_val["text"].tolist())
    toxicity_thresholds = tune_thresholds(
        jig_val[TOXICITY_LABELS].to_numpy(dtype=np.int8),
        jig_val_proba,
        TOXICITY_LABELS,
    )

    tox_path = ARTIFACTS_DIR / "toxicity_pipeline.joblib"
    joblib.dump(toxicity_pipe, tox_path, compress=3)
    logger.info("Saved %s (%.2f MB)", tox_path, tox_path.stat().st_size / (1024 * 1024))

    # 2. Train Emotion Pipeline
    logger.info("Loading Emotion train/val splits...")
    emo_train = pd.read_parquet(DATA_DIR / "emotion_train.parquet")
    emo_val = pd.read_parquet(DATA_DIR / "emotion_val.parquet")

    t0 = time.perf_counter()
    emotion_pipe = build_pipeline(c_value=1.5)
    emotion_pipe.fit(
        emo_train["text"].tolist(),
        emo_train[EMOTION_LABELS].to_numpy(dtype=np.int8),
    )
    logger.info("Trained emotion pipeline in %.2fs", time.perf_counter() - t0)

    emo_val_proba = emotion_pipe.predict_proba(emo_val["text"].tolist())
    emotion_thresholds = tune_thresholds(
        emo_val[EMOTION_LABELS].to_numpy(dtype=np.int8),
        emo_val_proba,
        EMOTION_LABELS,
    )

    emo_path = ARTIFACTS_DIR / "emotion_pipeline.joblib"
    joblib.dump(emotion_pipe, emo_path, compress=3)
    logger.info("Saved %s (%.2f MB)", emo_path, emo_path.stat().st_size / (1024 * 1024))

    # 3. Save combined thresholds
    thresholds = {**toxicity_thresholds, **emotion_thresholds}
    thr_path = ARTIFACTS_DIR / "thresholds.json"
    thr_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    logger.info("Saved %s", thr_path)


if __name__ == "__main__":
    main()
