"""
preprocessor.py — Component 1 / Step 2
========================================
Cleans both datasets, imputes missing values, applies
log1p transform to skewed engagement_rate, standardises
column names, and saves clean parquet files ready for
feature engineering.

Depends on: data_loader.py (must run first)

Usage:
    python preprocessor.py
    python preprocessor.py --config path/to/config.yaml
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Config & logging helpers (mirror data_loader pattern) ────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_logger(name: str = "preprocessor") -> logging.Logger:
    return logging.getLogger(name)


# ── Dataset 1 preprocessing ───────────────────────────────────────────────────

def preprocess_dataset1(df: pd.DataFrame, cfg: dict, logger: logging.Logger) -> pd.DataFrame:
    """
    Dataset 1 is synthetic — we use it only for NLP reference features.
    Steps:
      1. Keep only the columns specified in config use_df1_columns
      2. Parse timestamp → datetime
      3. Drop exact duplicate rows
      4. Fill the only nullable column (mentions) with empty string
      5. Cap likes_count outlier ceiling (hard cap at 5000 detected earlier)
      6. Log-transform engagement_rate for consistency
    """
    logger.info("── Preprocessing Dataset 1 (synthetic reference) ──")
    original_len = len(df)

    # 1. Keep relevant columns only
    keep_cols = cfg["preprocessing"]["use_df1_columns"]
    # Always keep engagement-related and identifiers for potential cross-referencing
    extra_keep = ["post_id", "timestamp", "platform", "hashtags",
                  "likes_count", "shares_count", "comments_count",
                  "impressions", "engagement_rate", "brand_name",
                  "mentions", "user_id"]
    all_keep = list(dict.fromkeys(keep_cols + extra_keep))   # preserve order, deduplicate
    all_keep = [c for c in all_keep if c in df.columns]
    df = df[all_keep].copy()
    logger.info(f"  Kept {len(all_keep)} columns from {original_len} original columns.")

    # 2. Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    null_ts = df["timestamp"].isna().sum()
    if null_ts:
        logger.warning(f"  {null_ts} timestamps could not be parsed — dropping those rows.")
        df = df.dropna(subset=["timestamp"])

    # 3. Extract temporal components
    df["hour_of_day"]    = df["timestamp"].dt.hour
    df["day_of_week_num"]= df["timestamp"].dt.dayofweek   # 0=Mon, 6=Sun
    df["month"]          = df["timestamp"].dt.month
    df["year"]           = df["timestamp"].dt.year

    # 4. Drop exact duplicates
    dupes = df.duplicated().sum()
    if dupes:
        df = df.drop_duplicates()
        logger.info(f"  Dropped {dupes} duplicate rows.")

    # 5. Fill mentions nulls
    if "mentions" in df.columns:
        df["mentions"] = df["mentions"].fillna("").astype(str)

    # 6. Log-transform engagement_rate
    df["engagement_rate_log"] = np.log1p(df["engagement_rate"])

    logger.info(f"  Dataset 1 clean: {len(df):,} rows (removed {original_len - len(df):,}).")
    return df


# ── Dataset 2 preprocessing ───────────────────────────────────────────────────

def impute_missing_dates(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    1506 rows in Dataset 2 have null `date`.
    Strategy: build a synthetic date from year + month columns where available.
    Rows where year AND month are both null → keep null (will be excluded from
    temporal features but kept for content features).
    """
    null_date_mask = df["date"].isna()
    n_null = null_date_mask.sum()

    if n_null == 0:
        logger.info("  No missing dates found — skipping imputation.")
        return df

    logger.info(f"  Imputing {n_null:,} missing dates using year + month columns...")

    # Pandas string dtypes can reject datetime assignment; keep this column permissive.
    if str(df["date"].dtype) == "string" or "[pyarrow]" in str(df["date"].dtype):
        df["date"] = df["date"].astype("object")

    # Build synthetic date: year-month-15 (mid-month assumption)
    has_year_month = null_date_mask & df["year"].notna() & df["month"].notna()
    n_imputable = has_year_month.sum()

    imputed_dates = pd.to_datetime(
        df.loc[has_year_month, "year"].astype(int).astype(str) + "-"
        + df.loc[has_year_month, "month"].astype(int).astype(str).str.zfill(2) + "-15",
        errors="coerce",
    )
    df.loc[has_year_month, "date"] = imputed_dates.dt.strftime("%Y-%m-%d")

    still_null = df["date"].isna().sum()
    logger.info(f"  Imputed {n_imputable:,} dates. Still null after imputation: {still_null:,}.")
    return df


def standardise_columns(df: pd.DataFrame, col_map: dict, logger: logging.Logger) -> pd.DataFrame:
    """Rename df2 columns to unified internal names defined in config column_map."""
    rename_dict = {old: new for old, new in col_map.items() if old in df.columns}
    df = df.rename(columns=rename_dict)
    logger.info(f"  Standardised {len(rename_dict)} column names to unified schema.")
    return df


def preprocess_dataset2(df: pd.DataFrame, cfg: dict, logger: logging.Logger) -> pd.DataFrame:
    """
    Dataset 2 is the primary real-data training set (scraped from X/Twitter).
    Steps:
      1.  Standardise column names to unified schema
      2.  Impute missing dates
      3.  Parse date → datetime
      4.  Extract temporal features
      5.  Drop low quality posts (low_quality_post == 1)
      6.  Drop posts with 0 likes (no engagement signal at all)
      7.  Drop posts below minimum caption word count
      8.  Cap follower outliers
      9.  Log-transform engagement_rate
      10. Log-transform followers (heavy right skew)
      11. Fill missing numeric values with column medians
      12. Fill missing string values with empty string
      13. Drop exact duplicates
      14. Final null audit
    """
    logger.info("── Preprocessing Dataset 2 (real scraped X/Twitter data) ──")
    original_len = len(df)
    prep = cfg["preprocessing"]

    # 1. Impute missing dates BEFORE renaming (column is still called 'date')
    df = impute_missing_dates(df, logger)

    # 2. Standardise column names (renames 'date' → 'timestamp' etc.)
    col_map = cfg["column_map"]["dataset2"]
    df = standardise_columns(df, col_map, logger)

    # 3. Parse date → datetime (column already renamed to 'timestamp' by step 2)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_dates = df["timestamp"].isna().sum()
    if bad_dates:
        logger.warning(f"  {bad_dates:,} rows still have unparseable dates — temporal features will be null for these.")

    # 4. Extract temporal features
    df["hour_of_day"]     = df["timestamp"].dt.hour.fillna(-1).astype(int)
    df["day_of_week_num"] = df["timestamp"].dt.dayofweek.fillna(-1).astype(int)
    df["month"]           = df["timestamp"].dt.month.fillna(df.get("month", pd.Series(dtype=float))).astype("Int64")
    df["year"]            = df["timestamp"].dt.year.fillna(df.get("year",  pd.Series(dtype=float))).astype("Int64")

    # 5. Drop low quality posts
    if prep["drop_low_quality"] and "low_quality_post" in df.columns:
        n_low = (df["low_quality_post"] == 1).sum()
        df = df[df["low_quality_post"] != 1].copy()
        logger.info(f"  Dropped {n_low:,} low-quality posts.")

    # 6. Drop zero-likes rows
    if prep["drop_zero_likes"] and "likes_count" in df.columns:
        n_zero = (df["likes_count"] == 0).sum()
        df = df[df["likes_count"] > 0].copy()
        logger.info(f"  Dropped {n_zero:,} zero-like posts.")

    # 7. Drop below minimum caption length
    min_words = prep["min_caption_len"]
    if "caption_words" in df.columns:
        n_short = (df["caption_words"] < min_words).sum()
        df = df[df["caption_words"] >= min_words].copy()
        logger.info(f"  Dropped {n_short:,} posts below minimum {min_words}-word caption length.")

    # 8. Cap follower outliers
    max_followers = prep["max_followers"]
    if "followers" in df.columns:
        n_capped = (df["followers"] > max_followers).sum()
        df["followers"] = df["followers"].clip(upper=max_followers)
        if n_capped:
            logger.info(f"  Capped {n_capped:,} follower counts at {max_followers:,}.")

    # 9. Log-transform engagement_rate  (primary target)
    df["engagement_rate_log"] = np.log1p(df["engagement_rate"])
    logger.info(f"  engagement_rate_log: mean={df['engagement_rate_log'].mean():.4f}  std={df['engagement_rate_log'].std():.4f}")

    # 10. Log-transform followers
    if "followers" in df.columns:
        df["followers_log"] = np.log1p(df["followers"])

    # 11. Log-transform raw engagement counts (heavy skew)
    for col in ["likes_count", "shares_count", "comments_count", "impressions"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col])

    # 12. Fill missing numerics with column median
    num_cols = df.select_dtypes(include=[np.number]).columns
    null_before = df[num_cols].isnull().sum().sum()
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    if null_before:
        logger.info(f"  Filled {null_before:,} numeric nulls with column medians.")

    # 13. Fill missing strings with empty string
    str_cols = df.select_dtypes(include=["object"]).columns
    df[str_cols] = df[str_cols].fillna("")

    # 14. Drop exact duplicates
    dupes = df.duplicated().sum()
    if dupes:
        df = df.drop_duplicates()
        logger.info(f"  Dropped {dupes:,} duplicate rows.")

    # 15. Final null audit
    remaining_nulls = df.isnull().sum()
    remaining_nulls = remaining_nulls[remaining_nulls > 0]
    if remaining_nulls.empty:
        logger.info("  Final null audit: No nulls remaining ✓")
    else:
        for col, cnt in remaining_nulls.items():
            logger.warning(f"  Remaining null | {col}: {cnt:,}")

    removed = original_len - len(df)
    logger.info(f"  Dataset 2 clean: {len(df):,} rows (removed {removed:,} = {removed/original_len*100:.1f}%).")
    return df


# ── Synthetic curve point estimation ─────────────────────────────────────────

def estimate_curve_points(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Dataset 2 has total engagement but no time-resolved data.
    We estimate 3-point curve values (T+1h, T+6h, T+48h) using
    empirically observed engagement decay patterns from social media research:
      - ~15% of 48h total arrives in first 1 hour
      - ~55% arrives within first 6 hours
      - 100% by 48 hours

    These are approximations used to train the curve predictor.
    The real-time agent will refine these with actual observations at runtime.
    """
    logger.info("  Estimating 3-point engagement curve from total engagement...")

    DECAY_1H  = 0.15   # fraction of 48h total observed at T+1h
    DECAY_6H  = 0.55   # fraction of 48h total observed at T+6h
    NOISE_STD = 0.03   # small gaussian noise to avoid perfectly collinear targets

    total = df["engagement_rate_log"]
    rng   = np.random.default_rng(seed=42)

    df["engagement_1h"]  = total * (DECAY_1H + rng.normal(0, NOISE_STD, len(df))).clip(0.05, 0.30)
    df["engagement_6h"]  = total * (DECAY_6H + rng.normal(0, NOISE_STD, len(df))).clip(0.30, 0.75)
    df["engagement_48h"] = total.copy()   # 48h IS the full observed engagement

    logger.info(f"  Curve points estimated. 1h mean={df['engagement_1h'].mean():.4f}  "
                f"6h mean={df['engagement_6h'].mean():.4f}  48h mean={df['engagement_48h'].mean():.4f}")
    return df


# ── Save & main ───────────────────────────────────────────────────────────────

def save_parquet(df: pd.DataFrame, path: str, logger: logging.Logger) -> None:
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
    logger.info(f"  Saved → {path}  ({size_mb:.2f} MB, {len(df):,} rows)")


def run(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg    = load_config(config_path)
    logger = get_logger("preprocessor")
    logger.info("══ Component 1 | preprocessor.py — START ══")

    processed_dir = cfg["data"]["processed"]["dir"]

    # ── Load raw parquets saved by data_loader ────────────────────────────────
    raw1_path = cfg["data"]["processed"]["dataset1_clean"].replace("_clean", "_raw")
    raw2_path = cfg["data"]["processed"]["dataset2_clean"].replace("_clean", "_raw")

    logger.info(f"Reading raw parquet: {raw1_path}")
    df1_raw = pd.read_parquet(raw1_path)

    logger.info(f"Reading raw parquet: {raw2_path}")
    df2_raw = pd.read_parquet(raw2_path)

    # ── Preprocess ────────────────────────────────────────────────────────────
    df1_clean = preprocess_dataset1(df1_raw, cfg, logger)
    df2_clean = preprocess_dataset2(df2_raw, cfg, logger)

    # ── Estimate curve points for df2 ─────────────────────────────────────────
    df2_clean = estimate_curve_points(df2_clean, logger)

    # ── Save clean parquets ───────────────────────────────────────────────────
    save_parquet(df1_clean, cfg["data"]["processed"]["dataset1_clean"], logger)
    save_parquet(df2_clean, cfg["data"]["processed"]["dataset2_clean"], logger)

    # ── Final summary ─────────────────────────────────────────────────────────
    logger.info("── Preprocessing Summary ──────────────────────────────")
    logger.info(f"  Dataset 1 clean : {len(df1_clean):,} rows | {df1_clean.shape[1]} cols")
    logger.info(f"  Dataset 2 clean : {len(df2_clean):,} rows | {df2_clean.shape[1]} cols")
    logger.info(f"  Target col (df2): engagement_rate_log  mean={df2_clean['engagement_rate_log'].mean():.4f}")
    logger.info(f"  New columns added: {[c for c in df2_clean.columns if c not in df2_raw.columns]}")
    logger.info("══ Component 1 | preprocessor.py — DONE ══")

    return df1_clean, df2_clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="REPA Preprocessor — Component 1")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run(config_path=args.config)
