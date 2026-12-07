"""Download and prepare Jigsaw Toxicity and dair-ai/emotion datasets.

Downloads both datasets from Hugging Face without requiring Kaggle credentials,
inspects schemas programmatically, normalizes labels, applies a memory-friendly
stratified subsample for Jigsaw (preserving all minority `threat` examples),
and saves train/val/test parquet splits under `ml/data/`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
TOXICITY_LABELS = ["toxic", "obscene", "threat", "insult"]
EMOTION_TARGETS = ["joy", "sadness"]

JIGSAW_CANDIDATES = [
    ("thesofakillers/jigsaw-toxic-comment-classification-challenge", None),
    ("Arsive/toxicity_classification_jigsaw", None),
    ("google/jigsaw_toxicity_pred", None),
]

TARGET_JIGSAW_ROWS = 60_000
RANDOM_STATE = 42


def _load_first_available_jigsaw() -> tuple[str, DatasetDict]:
    """Try public Hugging Face Jigsaw toxicity mirrors until one succeeds."""
    last_error: Exception | None = None
    for repo_id, config in JIGSAW_CANDIDATES:
        try:
            logger.info("Attempting to load Jigsaw dataset from %s...", repo_id)
            ds = load_dataset(repo_id, config) if config else load_dataset(repo_id)
            logger.info("Loaded %s with splits: %s", repo_id, list(ds.keys()))
            return repo_id, ds
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load %s: %s", repo_id, exc)
            last_error = exc
    raise RuntimeError(
        f"Unable to load any public Jigsaw toxicity mirror: {last_error}"
    )


def _find_text_column(columns: Iterable[str]) -> str:
    """Resolve the comment text column name."""
    cols = list(columns)
    for candidate in ("comment_text", "text", "comment"):
        if candidate in cols:
            return candidate
    raise KeyError(f"Could not find text column in {cols}")


def prepare_jigsaw_data(output_dir: Path) -> None:
    """Download, clean, stratify-subsample, and split Jigsaw toxicity data."""
    repo_id, ds = _load_first_available_jigsaw()

    frames: list[pd.DataFrame] = []
    for split_name, split_ds in ds.items():
        cols = split_ds.column_names
        logger.info("Jigsaw split '%s' columns: %s (rows=%d)", split_name, cols, len(split_ds))
        missing = [lbl for lbl in TOXICITY_LABELS if lbl not in cols]
        if missing:
            raise KeyError(f"Missing expected columns {missing} in {repo_id}:{split_name}")
        text_col = _find_text_column(cols)
        df = split_ds.select_columns([text_col, *TOXICITY_LABELS]).to_pandas()
        if text_col != "text":
            df = df.rename(columns={text_col: "text"})
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df["text"] = full_df["text"].fillna("").astype(str).str.strip()
    full_df = full_df[full_df["text"].str.len() > 0].copy()

    # Filter out unlabeled rows (e.g. Kaggle test rows marked as -1) and binarize
    for lbl in TOXICITY_LABELS:
        full_df[lbl] = pd.to_numeric(full_df[lbl], errors="coerce")
    full_df = full_df.dropna(subset=TOXICITY_LABELS).copy()
    valid_mask = (full_df[TOXICITY_LABELS] >= 0).all(axis=1)
    full_df = full_df[valid_mask].copy()

    for lbl in TOXICITY_LABELS:
        full_df[lbl] = (full_df[lbl] >= 0.5).astype(np.int8)

    full_df = full_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("Cleaned Jigsaw rows: %d", len(full_df))
    logger.info("Label positives:\n%s", full_df[TOXICITY_LABELS].sum())

    # Subsample to ~60k rows on 8GB RAM machines while preserving ALL minority `threat` rows
    if len(full_df) > TARGET_JIGSAW_ROWS:
        threat_df = full_df[full_df["threat"] == 1]
        non_threat_df = full_df[full_df["threat"] == 0]
        remaining_quota = max(1, TARGET_JIGSAW_ROWS - len(threat_df))

        strat_key = (
            non_threat_df["toxic"].astype(str)
            + "_"
            + non_threat_df["obscene"].astype(str)
            + "_"
            + non_threat_df["insult"].astype(str)
        )
        # Collapse any rare strata (< 2 rows) into "other"
        counts = strat_key.value_counts()
        strat_key = strat_key.where(strat_key.map(counts) >= 2, "other")

        sampled_non_threat, _ = train_test_split(
            non_threat_df,
            train_size=min(remaining_quota, len(non_threat_df) - 1),
            stratify=strat_key,
            random_state=RANDOM_STATE,
        )
        full_df = (
            pd.concat([threat_df, sampled_non_threat], ignore_index=True)
            .sample(frac=1.0, random_state=RANDOM_STATE)
            .reset_index(drop=True)
        )
        logger.info(
            "Subsampled Jigsaw to %d rows (preserved all %d threat rows).",
            len(full_df),
            int(full_df["threat"].sum()),
        )

    # Stratified 70 / 15 / 15 split on (threat, toxic) so all splits retain minority classes
    split_strat = (
        full_df["threat"].astype(str) + "_" + full_df["toxic"].astype(str)
    )
    train_df, temp_df = train_test_split(
        full_df,
        test_size=0.30,
        stratify=split_strat,
        random_state=RANDOM_STATE,
    )
    temp_strat = (
        temp_df["threat"].astype(str) + "_" + temp_df["toxic"].astype(str)
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_strat,
        random_state=RANDOM_STATE,
    )

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = output_dir / f"jigsaw_{name}.parquet"
        part.reset_index(drop=True).to_parquet(out_path, index=False)
        logger.info("Saved %s (%d rows) -> %s", name, len(part), out_path)


def prepare_emotion_data(output_dir: Path) -> None:
    """Download dair-ai/emotion and map labels programmatically to joy/sadness."""
    logger.info("Loading dair-ai/emotion (config='split')...")
    ds = load_dataset("dair-ai/emotion", "split")
    logger.info("Emotion splits: %s", list(ds.keys()))

    label_feature = ds["train"].features["label"]
    label_names: list[str] = list(label_feature.names)
    logger.info("Programmatic emotion label names: %s", label_names)

    missing = [target for target in EMOTION_TARGETS if target not in label_names]
    if missing:
        raise KeyError(f"Expected emotion labels {missing} not found in {label_names}")

    joy_idx = label_names.index("joy")
    sadness_idx = label_names.index("sadness")
    logger.info("Verified mapping -> joy=%d, sadness=%d", joy_idx, sadness_idx)

    split_map = {"train": "train", "validation": "val", "test": "test"}
    for hf_split, out_name in split_map.items():
        df = ds[hf_split].to_pandas()
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df = df[df["text"].str.len() > 0].copy()
        df["joy"] = (df["label"] == joy_idx).astype(np.int8)
        df["sadness"] = (df["label"] == sadness_idx).astype(np.int8)
        out_df = df[["text", "joy", "sadness"]].reset_index(drop=True)
        out_path = output_dir / f"emotion_{out_name}.parquet"
        out_df.to_parquet(out_path, index=False)
        logger.info(
            "Saved emotion %s (%d rows, joy=%d, sadness=%d) -> %s",
            out_name,
            len(out_df),
            int(out_df["joy"].sum()),
            int(out_df["sadness"].sum()),
            out_path,
        )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prepare_jigsaw_data(DATA_DIR)
    prepare_emotion_data(DATA_DIR)
    logger.info("Dataset download and preparation complete.")


if __name__ == "__main__":
    main()
