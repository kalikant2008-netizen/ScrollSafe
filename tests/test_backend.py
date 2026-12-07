"""Pytest suite for ScrollSafe hybrid keyword filter, EMA tracker, and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from backend.keyword_filter import match_keywords
from backend.main import app
from backend.session_tracker import SessionTracker, compute_harm_score


class TestKeywordFilter:
    def test_exact_and_leetspeak_match(self) -> None:
        res_exact = match_keywords("Watch out for spoilers in the thread.", ["spoilers"])
        assert res_exact["matched"] is True
        assert res_exact["match_type"] == "exact"
        assert "spoilers" in res_exact["matched_keywords"]

        res_leet = match_keywords("Major sp0il3rs ahead!", ["spoilers"])
        assert res_leet["matched"] is True
        assert res_leet["match_type"] == "exact"
        assert "spoilers" in res_leet["matched_keywords"]

    def test_fuzzy_levenshtein_match(self) -> None:
        res_politiks = match_keywords("Local politiks are exhausting.", ["politics"])
        assert res_politiks["matched"] is True
        assert res_politiks["match_type"] == "fuzzy"
        assert "politics" in res_politiks["matched_keywords"]

        res_crpto = match_keywords("Avoid that crpt0 scam coin.", ["crypto"])
        assert res_crpto["matched"] is True
        assert res_crpto["match_type"] == "fuzzy"

    def test_tfidf_cosine_match(self) -> None:
        # Reordered multi-word phrase bypasses exact and Levenshtein (<0.80),
        # but char_wb (3, 5) TF-IDF cosine similarity triggers >= 0.72.
        res = match_keywords("This article is total news fake garbage.", ["fake news"])
        assert res["matched"] is True
        assert res["match_type"] == "tfidf_cosine"
        assert "fake news" in res["matched_keywords"]

    def test_no_match_on_clean_unrelated_text(self) -> None:
        res = match_keywords(
            "Building a clean FastAPI service with scikit-learn.",
            ["spoilers", "crypto", "politics"],
        )
        assert res["matched"] is False
        assert res["matched_keywords"] == []
        assert res["match_type"] is None


class TestSessionTracker:
    def test_harm_score_weights_and_clamping(self) -> None:
        high_harm = compute_harm_score(
            {"threat": 1.0, "toxic": 1.0, "insult": 1.0, "obscene": 1.0, "sadness": 1.0, "joy": 0.0}
        )
        assert high_harm == 1.0

        joy_relief = compute_harm_score(
            {"threat": 0.0, "toxic": 0.0, "insult": 0.0, "obscene": 0.0, "sadness": 0.0, "joy": 1.0}
        )
        assert joy_relief == 0.0

    def test_ema_and_declining_vs_improving_trend(self) -> None:
        tracker = SessionTracker()
        assert tracker.get_stats().ema_wellbeing == 100.0

        # Feed consecutive toxic posts -> EMA drops and trend becomes "declining"
        for _ in range(8):
            tracker.record_post(
                {"threat": 0.9, "toxic": 0.95, "insult": 0.8, "obscene": 0.7, "sadness": 0.1, "joy": 0.0},
                should_blur=True,
                triggered_categories=["toxic", "threat"],
            )
        declining_stats = tracker.get_stats()
        assert declining_stats.posts_scanned == 8
        assert declining_stats.posts_blurred == 8
        assert declining_stats.ema_wellbeing < 50.0
        assert declining_stats.trend == "declining"
        assert declining_stats.trend_slope < 0

        # Now feed many joyful/benign posts -> recent window trends "improving"
        for _ in range(30):
            tracker.record_post(
                {"threat": 0.0, "toxic": 0.0, "insult": 0.0, "obscene": 0.0, "sadness": 0.0, "joy": 0.95},
                should_blur=False,
                triggered_categories=["joy"],
            )
        improving_stats = tracker.get_stats()
        assert improving_stats.ema_wellbeing > 95.0
        assert improving_stats.trend == "improving"
        assert improving_stats.trend_slope > 0

        reset_stats = tracker.reset()
        assert reset_stats.ema_wellbeing == 100.0
        assert reset_stats.posts_scanned == 0
        assert reset_stats.posts_blurred == 0


class TestFastAPIEndpoints:
    def test_health_predict_stats_and_reset(self) -> None:
        with TestClient(app) as client:
            # Reset first for deterministic assertions
            reset_res = client.post("/session/reset")
            assert reset_res.status_code == 200
            assert reset_res.json()["ema_wellbeing"] == 100.0

            health_res = client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json() == {"status": "ok", "models_loaded": True}

            batch_payload = {
                "posts": [
                    {
                        "id": "p1",
                        "text": "I am really enjoying building this open source Python project!",
                    },
                    {
                        "id": "p2",
                        "text": "You are a stupid pathetic idiot, shut up and get lost loser.",
                    },
                    {
                        "id": "p3",
                        "text": "Warning: huge sp0il3rs for the finale below.",
                    },
                ],
                "blocked_keywords": ["spoilers"],
                "sensitivity": "medium",
            }
            pred_res = client.post("/predict-batch", json=batch_payload)
            assert pred_res.status_code == 200
            body = pred_res.json()

            preds = {p["id"]: p for p in body["predictions"]}
            assert preds["p1"]["should_blur"] is False
            assert preds["p2"]["should_blur"] is True
            assert any(r in preds["p2"]["reasons"] for r in ("Toxic", "Insult"))
            assert preds["p3"]["should_blur"] is True
            assert any("Keyword" in r for r in preds["p3"]["reasons"])

            stats_res = client.get("/session/stats")
            assert stats_res.status_code == 200
            stats = stats_res.json()
            assert stats["posts_scanned"] == 3
            assert stats["posts_blurred"] >= 2
            assert 0.0 <= stats["ema_wellbeing"] <= 100.0
