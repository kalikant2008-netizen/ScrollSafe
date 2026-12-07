"""Hybrid 3-layer keyword filter: Exact (leetspeak-normalized), Levenshtein fuzzy, and TF-IDF cosine."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MatchType = Literal["exact", "fuzzy", "tfidf_cosine"]

LEETSPEAK_TABLE = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "@": "a",
        "$": "s",
    }
)

FUZZY_THRESHOLD = 0.80
TFIDF_COSINE_THRESHOLD = 0.72
MIN_FUZZY_LEN = 4

_TOKEN_RE = re.compile(r"[a-z0-9@$]+")


def normalize_leetspeak(text: str) -> str:
    """Lowercase and map common leetspeak substitutions to ASCII letters."""
    return text.lower().translate(LEETSPEAK_TABLE)


def _extract_candidates(norm_text: str, max_ngram: int) -> list[str]:
    """Extract normalized word tokens and sliding n-grams from text."""
    tokens = [re.sub(r"[^a-z0-9]", "", tok) for tok in _TOKEN_RE.findall(norm_text)]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        return []

    candidates: list[str] = list(tokens)
    for n in range(2, min(max_ngram, len(tokens)) + 1):
        for i in range(len(tokens) - n + 1):
            candidates.append(" ".join(tokens[i : i + n]))
    return candidates


def _exact_match(norm_kw: str, norm_text: str) -> bool:
    """Layer 1: Case-insensitive, leetspeak-normalized word-boundary / substring match."""
    if not norm_kw:
        return False
    escaped = re.escape(norm_kw)
    if re.search(rf"\b{escaped}\b", norm_text):
        return True
    if len(norm_kw) >= MIN_FUZZY_LEN and norm_kw in norm_text:
        return True
    return False


def _fuzzy_match(norm_kw: str, candidates: list[str]) -> bool:
    """Layer 2: Normalized Levenshtein similarity >= 0.80 for keywords >= 4 chars."""
    if len(norm_kw) < MIN_FUZZY_LEN or not candidates:
        return False
    for cand in candidates:
        if abs(len(cand) - len(norm_kw)) > max(2, int(len(norm_kw) * 0.4)):
            continue
        sim = Levenshtein.normalized_similarity(norm_kw, cand)
        if sim >= FUZZY_THRESHOLD:
            return True
    return False


def _tfidf_cosine_match(norm_kw: str, candidates: list[str]) -> bool:
    """Layer 3: Character n-gram (3..5) TF-IDF cosine similarity >= 0.72."""
    if len(norm_kw) < 3 or not candidates:
        return False

    # Keep candidate list compact and relevant to avoid wasting CPU
    unique_cands = list(dict.fromkeys(c for c in candidates if len(c) >= 3))
    if not unique_cands:
        return False

    corpus = [norm_kw, *unique_cands]
    try:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        matrix = vec.fit_transform(corpus)
    except ValueError:
        return False

    sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    return bool(sims.size > 0 and float(np.max(sims)) >= TFIDF_COSINE_THRESHOLD)


def match_keywords(text: str, blocked_keywords: list[str]) -> dict[str, object]:
    """Check whether `text` matches any user-blocked keyword across 3 layers.

    Returns:
        {
            "matched": bool,
            "matched_keywords": list[str],
            "match_type": "exact" | "fuzzy" | "tfidf_cosine" | None,
        }
    """
    cleaned_keywords = [kw.strip() for kw in blocked_keywords if kw and kw.strip()]
    if not text or not cleaned_keywords:
        return {"matched": False, "matched_keywords": [], "match_type": None}

    norm_text = normalize_leetspeak(text)
    max_kw_words = max(len(normalize_leetspeak(kw).split()) for kw in cleaned_keywords)
    candidates = _extract_candidates(norm_text, max_ngram=max_kw_words)

    matched_keywords: list[str] = []
    priority_rank = {"exact": 3, "fuzzy": 2, "tfidf_cosine": 1}
    best_type: MatchType | None = None

    for raw_kw in cleaned_keywords:
        norm_kw = normalize_leetspeak(raw_kw)
        # Also normalize punctuation inside multi-word / single-word keywords
        compact_kw = " ".join(
            part
            for part in (re.sub(r"[^a-z0-9]", "", t) for t in norm_kw.split())
            if part
        )
        if not compact_kw:
            continue

        hit_type: MatchType | None = None
        if _exact_match(norm_kw, norm_text) or _exact_match(compact_kw, norm_text):
            hit_type = "exact"
        elif _fuzzy_match(compact_kw, candidates):
            hit_type = "fuzzy"
        elif _tfidf_cosine_match(compact_kw, candidates):
            hit_type = "tfidf_cosine"

        if hit_type is not None:
            if raw_kw not in matched_keywords:
                matched_keywords.append(raw_kw)
            if best_type is None or priority_rank[hit_type] > priority_rank[best_type]:
                best_type = hit_type

    return {
        "matched": len(matched_keywords) > 0,
        "matched_keywords": matched_keywords,
        "match_type": best_type,
    }
