"""In-memory session wellbeing tracker using weighted harm scoring, EMA, and trend slope."""

from __future__ import annotations

from collections import deque
import threading
from typing import Mapping

import numpy as np

from backend.schemas import SessionStats, TrendDirection

HARM_WEIGHTS = {
    "threat": 0.35,
    "toxic": 0.30,
    "insult": 0.20,
    "obscene": 0.15,
    "sadness": 0.10,
    "joy": -0.15,
}

EMA_ALPHA = 0.25
INITIAL_EMA = 100.0
HISTORY_WINDOW = 30
TREND_SLOPE_EPS = 0.25

ALL_CATEGORIES = ["toxic", "obscene", "threat", "insult", "joy", "sadness", "keyword"]


def compute_harm_score(scores: Mapping[str, float]) -> float:
    """Compute weighted harm score H in [0.0, 1.0] from 6 class probabilities."""
    raw = (
        HARM_WEIGHTS["threat"] * float(scores.get("threat", 0.0))
        + HARM_WEIGHTS["toxic"] * float(scores.get("toxic", 0.0))
        + HARM_WEIGHTS["insult"] * float(scores.get("insult", 0.0))
        + HARM_WEIGHTS["obscene"] * float(scores.get("obscene", 0.0))
        + HARM_WEIGHTS["sadness"] * float(scores.get("sadness", 0.0))
        + HARM_WEIGHTS["joy"] * float(scores.get("joy", 0.0))
    )
    return float(min(1.0, max(0.0, raw)))


class SessionTracker:
    """Thread-safe rolling session wellbeing tracker."""

    def __init__(self, alpha: float = EMA_ALPHA, history_len: int = HISTORY_WINDOW) -> None:
        self._alpha = alpha
        self._history: deque[float] = deque(maxlen=history_len)
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> SessionStats:
        """Reset all session metrics and EMA back to 100.0."""
        with self._lock:
            self._ema_wellbeing = INITIAL_EMA
            self._posts_scanned = 0
            self._posts_blurred = 0
            self._category_counts = {cat: 0 for cat in ALL_CATEGORIES}
            self._history.clear()
            return self._snapshot_locked()

    def record_post(
        self,
        scores: Mapping[str, float],
        should_blur: bool,
        triggered_categories: list[str],
    ) -> float:
        """Update rolling EMA, history, and category counts for one post. Returns harm_score."""
        harm = compute_harm_score(scores)
        post_wellbeing = (1.0 - harm) * 100.0

        with self._lock:
            self._posts_scanned += 1
            if should_blur:
                self._posts_blurred += 1

            self._ema_wellbeing = (
                self._alpha * post_wellbeing + (1.0 - self._alpha) * self._ema_wellbeing
            )
            self._history.append(round(self._ema_wellbeing, 2))

            for cat in set(triggered_categories):
                if cat in self._category_counts:
                    self._category_counts[cat] += 1

        return round(harm, 4)

    def get_stats(self) -> SessionStats:
        """Return a consistent snapshot of session stats."""
        with self._lock:
            return self._snapshot_locked()

    def _compute_trend_locked(self) -> tuple[TrendDirection, float]:
        if len(self._history) < 3:
            return "stable", 0.0
        x = np.arange(len(self._history), dtype=np.float64)
        y = np.array(self._history, dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0])
        if slope > TREND_SLOPE_EPS:
            direction: TrendDirection = "improving"
        elif slope < -TREND_SLOPE_EPS:
            direction = "declining"
        else:
            direction = "stable"
        return direction, round(slope, 4)

    def _snapshot_locked(self) -> SessionStats:
        trend, slope = self._compute_trend_locked()
        return SessionStats(
            ema_wellbeing=round(self._ema_wellbeing, 2),
            trend=trend,
            trend_slope=slope,
            posts_scanned=self._posts_scanned,
            posts_blurred=self._posts_blurred,
            category_counts=dict(self._category_counts),
            history=list(self._history),
        )
