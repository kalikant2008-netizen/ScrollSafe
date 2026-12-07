"""Evaluate trained ScrollSafe pipelines on held-out test splits and benchmark CPU latency."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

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

BENCHMARK_POSTS = [
    "Just deployed my FastAPI microservice using Docker and it runs cleanly on CPU.",
    "You are a complete idiot and nobody wants to hear your garbage opinions.",
    "I am so happy and grateful today, my thesis finally got accepted!",
    "Everything feels heavy and lonely lately, I just want to stay in bed.",
    "Shut up you pathetic loser, I swear I will find where you live and hurt you.",
    "What a refreshing morning walk in the park before starting work.",
    "This thread is full of absolute morons arguing over nothing.",
    "Thanks for sharing this helpful guide on scikit-learn pipelines!",
    "I feel hopeless after losing that opportunity, nothing seems to work.",
    "Don't talk to me again you disgusting piece of trash.",
    "Excited to catch up with old friends this weekend for dinner!",
    "Remember to check for sp0il3rs before clicking on the season finale discussion.",
    "Anyone else think this crpt0 token is just another pump and dump scheme?",
    "Great explanation of exponential moving averages and trend slopes.",
    "Why are people on the internet always so needlessly cruel and toxic?",
    "I will destroy everything you care about if you ever show up here again.",
    "Feeling deeply disappointed and sad about the news this morning.",
    "Congrats on shipping your first Chrome Manifest V3 extension!",
    "Stop spamming this bullshit everywhere you clown.",
    "Learning new things every day keeps life genuinely exciting.",
]


def evaluate_group(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: list[str],
    thresholds: dict[str, float],
) -> tuple[dict[str, dict[str, float]], float]:
    """Compute per-class Precision, Recall, F1 and group Macro-F1."""
    per_class: dict[str, dict[str, float]] = {}
    f1_list: list[float] = []

    for idx, label in enumerate(labels):
        thr = float(thresholds[label])
        preds = (y_proba[:, idx] >= thr).astype(np.int8)
        true_col = y_true[:, idx]

        prec = float(precision_score(true_col, preds, zero_division=0))
        rec = float(recall_score(true_col, preds, zero_division=0))
        f1 = float(f1_score(true_col, preds, zero_division=0))
        f1_list.append(f1)

        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "threshold": round(thr, 2),
            "support_pos": int(true_col.sum()),
        }

    macro_f1 = round(float(np.mean(f1_list)), 4)
    return per_class, macro_f1


def benchmark_latency(toxicity_pipe, emotion_pipe, runs: int = 25) -> dict[str, float]:
    """Benchmark CPU inference latency on a 20-post batch."""
    # Warm-up pass
    toxicity_pipe.predict_proba(BENCHMARK_POSTS)
    emotion_pipe.predict_proba(BENCHMARK_POSTS)

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        toxicity_pipe.predict_proba(BENCHMARK_POSTS)
        emotion_pipe.predict_proba(BENCHMARK_POSTS)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_batch_ms = float(np.mean(timings_ms))
    avg_post_ms = avg_batch_ms / len(BENCHMARK_POSTS)
    return {
        "batch_size": len(BENCHMARK_POSTS),
        "runs": runs,
        "avg_batch_ms": round(avg_batch_ms, 3),
        "avg_post_ms": round(avg_post_ms, 3),
    }


def main() -> None:
    toxicity_pipe = joblib.load(ARTIFACTS_DIR / "toxicity_pipeline.joblib")
    emotion_pipe = joblib.load(ARTIFACTS_DIR / "emotion_pipeline.joblib")
    thresholds = json.loads((ARTIFACTS_DIR / "thresholds.json").read_text(encoding="utf-8"))

    jig_test = pd.read_parquet(DATA_DIR / "jigsaw_test.parquet")
    emo_test = pd.read_parquet(DATA_DIR / "emotion_test.parquet")

    jig_proba = toxicity_pipe.predict_proba(jig_test["text"].tolist())
    emo_proba = emotion_pipe.predict_proba(emo_test["text"].tolist())

    tox_metrics, jigsaw_macro_f1 = evaluate_group(
        jig_test[TOXICITY_LABELS].to_numpy(dtype=np.int8),
        jig_proba,
        TOXICITY_LABELS,
        thresholds,
    )
    emo_metrics, emotion_macro_f1 = evaluate_group(
        emo_test[EMOTION_LABELS].to_numpy(dtype=np.int8),
        emo_proba,
        EMOTION_LABELS,
        thresholds,
    )

    latency = benchmark_latency(toxicity_pipe, emotion_pipe)
    all_classes = {**tox_metrics, **emo_metrics}

    metrics_payload = {
        "per_class": all_classes,
        "jigsaw_macro_f1": jigsaw_macro_f1,
        "emotion_macro_f1": emotion_macro_f1,
        "overall_macro_f1": round(
            float(np.mean([m["f1"] for m in all_classes.values()])), 4
        ),
        "test_counts": {
            "jigsaw_test_rows": len(jig_test),
            "emotion_test_rows": len(emo_test),
        },
        "cpu_latency": latency,
    }

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== ScrollSafe Held-Out Test Evaluation ===")
    print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Threshold':>11} {'Positives':>10}")
    print("-" * 66)
    for label in [*TOXICITY_LABELS, *EMOTION_LABELS]:
        row = all_classes[label]
        print(
            f"{label:<10} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} {row['threshold']:>11.2f} {row['support_pos']:>10d}"
        )
    print("-" * 66)
    print(f"Jigsaw Macro-F1 (4 toxicity classes): {jigsaw_macro_f1:.4f}")
    print(f"Emotion Macro-F1 (joy, sadness):      {emotion_macro_f1:.4f}")
    print(f"Overall 6-Class Macro-F1:             {metrics_payload['overall_macro_f1']:.4f}")
    print(
        f"CPU Inference Latency (batch=20):     {latency['avg_batch_ms']:.3f} ms/batch "
        f"({latency['avg_post_ms']:.3f} ms/post)"
    )
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
