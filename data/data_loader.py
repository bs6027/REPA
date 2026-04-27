"""
data_loader.py — Component 1 / Step 1
======================================
Loads both raw CSV datasets, validates their schemas,
logs basic quality stats, and saves them as parquet for
downstream use by preprocessor.py.

Usage:
    python data_loader.py                   # uses config.yaml defaults
    python data_loader.py --config path/to/config.yaml
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import pandas as pd
import yaml

# ── Logging setup ────────────────────────────────────────────────────────────

def setup_logging(log_dir: str, log_file: str, level: str = "INFO") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("data_loader")


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Schema definitions ────────────────────────────────────────────────────────

# Minimum required columns for each dataset
REQUIRED_COLS_DF1 = {
    "post_id", "timestamp", "platform", "text_content",
    "hashtags", "sentiment_score", "sentiment_label",
    "emotion_type", "toxicity_score", "likes_count",
    "shares_count", "comments_count", "impressions",
    "engagement_rate", "brand_name",
}

REQUIRED_COLS_DF2 = {
    "caption", "likes", "comments", "repost",
    "views", "brand", "followers", "has_image",
    "engagement_rate", "caption_len", "caption_words",
    "year", "month", "low_quality_post",
}


# ── Validation helpers ────────────────────────────────────────────────────────

def validate_schema(df: pd.DataFrame, required: set, name: str, logger: logging.Logger) -> bool:
    """Check all required columns are present. Warn on extra columns."""
    present = set(df.columns)
    missing = required - present
    extra   = present - required

    if missing:
        logger.error(f"[{name}] MISSING required columns: {missing}")
        return False

    if extra:
        logger.debug(f"[{name}] Extra columns (not required but kept): {len(extra)} — {extra}")

    logger.info(f"[{name}] Schema validation passed. {len(df.columns)} columns, {len(df):,} rows.")
    return True


def log_quality_report(df: pd.DataFrame, name: str, logger: logging.Logger) -> None:
    """Log null counts, dtypes, and basic stats for key numeric columns."""
    logger.info(f"─── Quality report: {name} ───")
    logger.info(f"  Shape            : {df.shape[0]:,} rows × {df.shape[1]} cols")

    # Null summary
    null_counts = df.isnull().sum()
    null_cols   = null_counts[null_counts > 0]
    if null_cols.empty:
        logger.info("  Nulls            : None ✓")
    else:
        for col, cnt in null_cols.items():
            pct = cnt / len(df) * 100
            logger.warning(f"  Null | {col:<35} {cnt:>6,} ({pct:.1f}%)")

    # Duplicate rows
    dupes = df.duplicated().sum()
    if dupes:
        logger.warning(f"  Duplicate rows   : {dupes:,}")
    else:
        logger.info("  Duplicate rows   : 0 ✓")

    # Numeric column stats
    num_cols = df.select_dtypes("number").columns.tolist()
    if num_cols:
        stats = df[num_cols].describe().loc[["min", "mean", "max"]]
        for col in num_cols[:8]:   # cap at 8 to keep logs readable
            mn  = stats.loc["min",  col]
            avg = stats.loc["mean", col]
            mx  = stats.loc["max",  col]
            logger.info(f"  {col:<35} min={mn:.3g}  mean={avg:.3g}  max={mx:.3g}")


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_dataset1(path: str, logger: logging.Logger) -> pd.DataFrame:
    """
    Load Social_Media_Engagement_Dataset.csv (Dataset 1 — synthetic reference).
    Used only for NLP reference features (sentiment, emotion, toxicity labels).
    """
    logger.info(f"Loading Dataset 1 from: {path}")

    if not os.path.exists(path):
        logger.error(f"Dataset 1 not found at: {path}")
        raise FileNotFoundError(f"Dataset 1 not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Dataset 1 loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")

    valid = validate_schema(df, REQUIRED_COLS_DF1, "Dataset1", logger)
    if not valid:
        raise ValueError("Dataset 1 failed schema validation. Check logs.")

    log_quality_report(df, "Dataset1", logger)
    return df


def load_dataset2(path: str, logger: logging.Logger) -> pd.DataFrame:
    """
    Load cleaned_social_media_dataset1.csv (Dataset 2 — real scraped X/Twitter data).
    Primary training dataset for TwHIN-BERT + ML pipeline.
    """
    logger.info(f"Loading Dataset 2 from: {path}")

    if not os.path.exists(path):
        logger.error(f"Dataset 2 not found at: {path}")
        raise FileNotFoundError(f"Dataset 2 not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Dataset 2 loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")

    valid = validate_schema(df, REQUIRED_COLS_DF2, "Dataset2", logger)
    if not valid:
        raise ValueError("Dataset 2 failed schema validation. Check logs.")

    log_quality_report(df, "Dataset2", logger)
    return df


# ── Save helpers ──────────────────────────────────────────────────────────────

def save_parquet(df: pd.DataFrame, path: str, logger: logging.Logger) -> None:
    """Save DataFrame as parquet. Creates parent directories if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
    except Exception as exc:
        logger.warning(f"pyarrow parquet write failed, retrying with fastparquet: {exc}")
        safe_df = df.copy()
        for col in safe_df.columns:
            dtype_str = str(safe_df[col].dtype)
            if dtype_str in {"string", "str"} or "[pyarrow]" in dtype_str:
                safe_df[col] = safe_df[col].astype("object")
        safe_df.to_parquet(path, index=False, engine="fastparquet", compression="snappy")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info(f"Saved → {path}  ({size_mb:.2f} MB, {len(df):,} rows)")


# ── Dataset summary printer ──────────────────────────────────────────────────

def print_summary(df1: pd.DataFrame, df2: pd.DataFrame, logger: logging.Logger) -> None:
    logger.info("═══ Load Summary ════════════════════════════════════")
    logger.info(f"  Dataset 1  : {len(df1):>7,} rows | {df1['platform'].nunique()} platforms | {df1['brand_name'].nunique()} brands")
    logger.info(f"               Date range: {df1['timestamp'].min()} → {df1['timestamp'].max()}")
    logger.info(f"               engagement_rate: mean={df1['engagement_rate'].mean():.4f}  max={df1['engagement_rate'].max():.4f}")
    logger.info(f"  Dataset 2  : {len(df2):>7,} rows | X/Twitter only | {df2['brand'].nunique()} brands")
    yr = df2['year'].dropna().astype(int)
    logger.info(f"               Year range: {yr.min()} → {yr.max()}")
    logger.info(f"               engagement_rate: mean={df2['engagement_rate'].mean():.6f}  max={df2['engagement_rate'].max():.6f}")
    logger.info(f"               Followers: min={df2['followers'].min():,.0f}  mean={df2['followers'].mean():,.0f}  max={df2['followers'].max():,.0f}")
    logger.info("═════════════════════════════════════════════════════")


# ── Main entry point ──────────────────────────────────────────────────────────

def run(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg    = load_config(config_path)
    logger = setup_logging(
        cfg["logging"]["log_dir"],
        cfg["logging"]["log_file"],
        cfg["logging"]["level"],
    )

    logger.info("══ Component 1 | data_loader.py — START ══")

    # Load
    df1 = load_dataset1(cfg["data"]["raw"]["dataset1"], logger)
    df2 = load_dataset2(cfg["data"]["raw"]["dataset2"], logger)

    # Summary
    print_summary(df1, df2, logger)

    # Persist raw validated copies as parquet
    save_parquet(df1, cfg["data"]["processed"]["dataset1_clean"].replace("_clean", "_raw"), logger)
    save_parquet(df2, cfg["data"]["processed"]["dataset2_clean"].replace("_clean", "_raw"), logger)

    logger.info("══ Component 1 | data_loader.py — DONE ══")
    return df1, df2


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="REPA Data Loader — Component 1")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run(config_path=args.config)
