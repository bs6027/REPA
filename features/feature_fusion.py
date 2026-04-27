"""
feature_fusion.py — Component 2 / Feature Group 6
===================================================
Orchestrates all feature builders and fuses their outputs into a
single ML-ready feature matrix.

Pipeline:
  Train split  → fit_transform all builders → save train_features.parquet
  Val split    → transform only (no refit)  → save val_features.parquet
  Test split   → transform only (no refit)  → save test_features.parquet

Also saves:
  - feature_names.json  : ordered list of all feature columns (for SHAP)
  - feature_stats.json  : mean/std of each feature (for live normalisation)

Usage:
    python feature_fusion.py
    python feature_fusion.py --config config.yaml --bert-mode offline
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from features.bert_embedder    import BertEmbedder
from features.hook_scorer      import HookScorer
from features.style_classifier import StyleClassifier
from features.collab_features  import CollabFeatureBuilder
from features.temporal_features import TemporalFeatureBuilder

logger = logging.getLogger("feature_fusion")

FEATURE_DIR = "data/processed/features"


# ── Config & logging ──────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict) -> None:
    logging.basicConfig(
        level   = getattr(logging, cfg["logging"]["level"], logging.INFO),
        format  = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers= [logging.StreamHandler(sys.stdout)],
    )


# ── Feature column definitions ────────────────────────────────────────────────

def get_bert_cols() -> list[str]:
    return [f"bert_emb_{i}" for i in range(768)]


def get_engineered_cols() -> list[str]:
    """All non-BERT engineered feature columns (Component 2 outputs)."""
    return [
        # Brand voice
        "brand_voice_deviation",
        # Hook scorer
        "opening_word_type", "visual_salience", "pattern_interrupt",
        "sentence_rhythm", "curiosity_gap", "hook_score",
        # Style
        "style_axis_score", "narrative_score", "inclusivity_score",
        "specificity_score", "style_composite_score",
        # Collab
        "mention_authority_score", "niche_alignment_score",
        "collab_recency_decay", "cascade_potential", "collab_score",
        # Temporal
        "inter_post_gap_hours_log", "rolling_5post_engagement",
        "posting_frequency_7d", "audience_warmth_score",
        "topic_freshness_score", "is_peak_hour", "is_peak_day",
        "is_weekend", "content_velocity_signal", "hashtag_density",
        # From preprocessing (passthrough)
        "followers_log", "caption_words", "caption_len", "has_image",
        "hour_of_day", "day_of_week_num", "month",
        "likes_count_log", "shares_count_log",
        "comments_count_log", "impressions_log",
    ]


def get_target_cols() -> list[str]:
    return [
        "engagement_rate_log",
        "likes_count", "shares_count", "comments_count",
        "engagement_1h", "engagement_6h", "engagement_48h",
    ]


def get_id_cols() -> list[str]:
    """Non-feature columns kept for traceability."""
    return ["brand_name", "timestamp", "year", "text_content"]


# ── Per-split pipeline ────────────────────────────────────────────────────────

def build_features(
    df:           pd.DataFrame,
    bert_embedder: BertEmbedder,
    hook_scorer:   HookScorer,
    style_clf:     StyleClassifier,
    collab_builder: CollabFeatureBuilder,
    temporal_builder: TemporalFeatureBuilder,
    fit:           bool = False,
) -> pd.DataFrame:
    """
    Apply all feature builders to df.
    fit=True → fit_transform (train only)
    fit=False → transform only (val/test)
    """
    n = len(df)
    logger.info(f"{'[FIT+TRANSFORM]' if fit else '[TRANSFORM ONLY]'} {n:,} rows")

    # 1. BERT embeddings + brand voice deviation
    logger.info("  Step 1/5 — BERT embedder...")
    if fit:
        df = bert_embedder.fit_transform(df)
    else:
        df = bert_embedder.transform(df)

    # 2. Hook scorer
    logger.info("  Step 2/5 — Hook scorer...")
    df = hook_scorer.transform(df)

    # 3. Style classifier
    logger.info("  Step 3/5 — Style classifier...")
    df = style_clf.transform(df)

    # 4. Collab features
    logger.info("  Step 4/5 — Collab features...")
    df = collab_builder.transform(df)

    # 5. Temporal features
    logger.info("  Step 5/5 — Temporal features...")
    df = temporal_builder.transform(df)

    return df


# ── Feature matrix extraction ─────────────────────────────────────────────────

def extract_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Return the final feature matrix (X) containing only numeric feature columns.
    Filters to columns that actually exist in df.
    """
    bert_cols  = [c for c in get_bert_cols()        if c in df.columns]
    eng_cols   = [c for c in get_engineered_cols()  if c in df.columns]
    all_feat   = bert_cols + eng_cols

    missing = [c for c in (get_bert_cols() + get_engineered_cols()) if c not in df.columns]
    if missing:
        logger.warning(f"  {len(missing)} expected feature columns not found: {missing[:10]}...")

    return df[all_feat], all_feat


# ── Statistics for live normalisation ────────────────────────────────────────

def compute_feature_stats(X_train: pd.DataFrame) -> dict:
    """Compute mean/std of each feature on train set (for live-serving normalisation)."""
    stats = {}
    for col in X_train.columns:
        stats[col] = {
            "mean": float(X_train[col].mean()),
            "std":  float(X_train[col].std()),
            "min":  float(X_train[col].min()),
            "max":  float(X_train[col].max()),
        }
    return stats


# ── Save helpers ──────────────────────────────────────────────────────────────

def save_parquet(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
    size_mb = os.path.getsize(path) / (1024 ** 2)
    logger.info(f"  Saved → {path}  ({size_mb:.1f} MB, {len(df):,} rows, {df.shape[1]} cols)")


def save_json(obj: dict | list, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    logger.info(f"  Saved → {path}")


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run(config_path: str = "config.yaml", bert_mode: str = "offline") -> None:
    cfg = load_config(config_path)
    setup_logging(cfg)
    logger.info("══ Component 2 | feature_fusion.py — START ══")

    Path(FEATURE_DIR).mkdir(parents=True, exist_ok=True)

    # ── Load splits ───────────────────────────────────────────────────────────
    logger.info("Loading train/val/test splits...")
    df_train = pd.read_parquet(cfg["data"]["processed"]["train"])
    df_val   = pd.read_parquet(cfg["data"]["processed"]["val"])
    df_test  = pd.read_parquet(cfg["data"]["processed"]["test"])
    logger.info(f"  train={len(df_train):,}  val={len(df_val):,}  test={len(df_test):,}")

    # ── Initialise feature builders ───────────────────────────────────────────
    logger.info(f"Initialising feature builders (BERT mode: {bert_mode})...")

    brand_followers_map = (
        df_train.groupby("brand_name")["followers"].first().to_dict()
    )

    bert_embedder     = BertEmbedder(mode=bert_mode, cache=True)
    hook_scorer       = HookScorer()
    style_clf         = StyleClassifier()
    collab_builder    = CollabFeatureBuilder(brand_followers_map=brand_followers_map)
    temporal_builder  = TemporalFeatureBuilder()

    # ── Train: fit + transform ────────────────────────────────────────────────
    logger.info("━━ Processing TRAIN split...")
    df_train_feat = build_features(
        df_train, bert_embedder, hook_scorer, style_clf,
        collab_builder, temporal_builder, fit=True,
    )

    # ── Val: transform only ───────────────────────────────────────────────────
    logger.info("━━ Processing VAL split...")
    # Reset collab history for val (new collab state from scratch per split)
    collab_builder_val = CollabFeatureBuilder(brand_followers_map=brand_followers_map)
    temporal_builder_val = TemporalFeatureBuilder()
    df_val_feat = build_features(
        df_val, bert_embedder, hook_scorer, style_clf,
        collab_builder_val, temporal_builder_val, fit=False,
    )

    # ── Test: transform only ──────────────────────────────────────────────────
    logger.info("━━ Processing TEST split...")
    collab_builder_test  = CollabFeatureBuilder(brand_followers_map=brand_followers_map)
    temporal_builder_test = TemporalFeatureBuilder()
    df_test_feat = build_features(
        df_test, bert_embedder, hook_scorer, style_clf,
        collab_builder_test, temporal_builder_test, fit=False,
    )

    # ── Extract feature matrices ──────────────────────────────────────────────
    X_train, feature_names = extract_feature_matrix(df_train_feat)
    X_val,   _             = extract_feature_matrix(df_val_feat)
    X_test,  _             = extract_feature_matrix(df_test_feat)

    # ── Target columns ────────────────────────────────────────────────────────
    target_cols = [c for c in get_target_cols() if c in df_train_feat.columns]
    id_cols     = [c for c in get_id_cols()     if c in df_train_feat.columns]

    # ── Assemble final DataFrames (features + targets + ids) ──────────────────
    def assemble(feat_df, full_df):
        parts = [feat_df]
        if target_cols:
            parts.append(full_df[target_cols].reset_index(drop=True))
        if id_cols:
            parts.append(full_df[id_cols].reset_index(drop=True))
        return pd.concat(parts, axis=1)

    df_train_final = assemble(X_train.reset_index(drop=True), df_train_feat)
    df_val_final   = assemble(X_val.reset_index(drop=True),   df_val_feat)
    df_test_final  = assemble(X_test.reset_index(drop=True),  df_test_feat)

    # ── Save feature parquets ─────────────────────────────────────────────────
    save_parquet(df_train_final, os.path.join(FEATURE_DIR, "train_features.parquet"))
    save_parquet(df_val_final,   os.path.join(FEATURE_DIR, "val_features.parquet"))
    save_parquet(df_test_final,  os.path.join(FEATURE_DIR, "test_features.parquet"))

    # ── Save metadata ─────────────────────────────────────────────────────────
    save_json(feature_names,                os.path.join(FEATURE_DIR, "feature_names.json"))
    save_json(compute_feature_stats(X_train), os.path.join(FEATURE_DIR, "feature_stats.json"))

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("══ Feature Engineering Summary ══════════════════════════")
    logger.info(f"  Total features   : {len(feature_names)}")
    logger.info(f"  BERT dims        : 768")
    logger.info(f"  Engineered feats : {len(feature_names) - 768}")
    logger.info(f"  Target columns   : {target_cols}")
    logger.info(f"  Train X shape    : {X_train.shape}")
    logger.info(f"  Val   X shape    : {X_val.shape}")
    logger.info(f"  Test  X shape    : {X_test.shape}")
    logger.info("═════════════════════════════════════════════════════════")
    logger.info("══ Component 2 | feature_fusion.py — DONE ══")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="REPA Feature Fusion — Component 2")
    parser.add_argument("--config",    default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--bert-mode", default="offline",     help="offline | live")
    args = parser.parse_args()
    run(config_path=args.config, bert_mode=args.bert_mode)
