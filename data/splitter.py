"""
splitter.py — Component 1 / Step 3
=====================================
Performs a chronological train / validation / test split
on the clean Dataset 2.

WHY CHRONOLOGICAL, NOT RANDOM:
  Social media engagement is time-dependent. A random split
  leaks future temporal patterns into training data, causing
  inflated metrics that collapse on real deployment. We always
  split on time: train on past, validate on near-past, test
  on most recent data.

Split boundaries (from config.yaml):
  Train : 2016 – 2023
  Val   : 2024
  Test  : 2025

Depends on: preprocessor.py (must run first)

Usage:
    python splitter.py
    python splitter.py --config path/to/config.yaml
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_logger() -> logging.Logger:
    return logging.getLogger("splitter")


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


# ── Split logic ───────────────────────────────────────────────────────────────

def chronological_split(
    df: pd.DataFrame,
    train_end_year: int,
    val_year: int,
    test_year: int,
    date_col: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split df into train/val/test using year boundaries.

    Rows with null year are assigned to train by default
    (conservative — unknown time period treated as historical).
    Rows from 2026+ are included in test (future-leaning data
    is tested against, not trained on).
    """
    logger.info(f"  Splitting on column: '{date_col}'")
    logger.info(f"  Train  : year <= {train_end_year}")
    logger.info(f"  Val    : year == {val_year}")
    logger.info(f"  Test   : year >= {test_year}")

    # Cast year to numeric safely
    year_series = pd.to_numeric(df[date_col], errors="coerce")

    # Null year → goes to train (conservative)
    null_year = year_series.isna()
    if null_year.sum():
        logger.warning(f"  {null_year.sum():,} rows have null year → assigned to train.")

    train_mask = (year_series <= train_end_year) | null_year
    val_mask   = (year_series == val_year)
    test_mask  = (year_series >= test_year)

    # Sanity: masks should be mutually exclusive
    overlap_tv = (train_mask & val_mask).sum()
    overlap_vt = (val_mask  & test_mask).sum()
    overlap_tt = (train_mask & test_mask).sum()
    if overlap_tv or overlap_vt or overlap_tt:
        logger.error(f"  Split overlap detected! train∩val={overlap_tv}, val∩test={overlap_vt}, train∩test={overlap_tt}")
        raise ValueError("Split masks overlap — check year boundaries in config.")

    uncovered = (~train_mask & ~val_mask & ~test_mask).sum()
    if uncovered:
        logger.warning(f"  {uncovered:,} rows not covered by any split mask (unexpected year values) — they will be dropped.")

    df_train = df[train_mask].copy().reset_index(drop=True)
    df_val   = df[val_mask  ].copy().reset_index(drop=True)
    df_test  = df[test_mask ].copy().reset_index(drop=True)

    return df_train, df_val, df_test


# ── Diagnostics ───────────────────────────────────────────────────────────────

def split_diagnostics(
    df_train: pd.DataFrame,
    df_val:   pd.DataFrame,
    df_test:  pd.DataFrame,
    target:   str,
    logger:   logging.Logger,
) -> None:
    """
    Log key statistics per split to verify the split is valid and distributions
    are similar enough for the model to generalise.
    """
    total = len(df_train) + len(df_val) + len(df_test)
    logger.info("── Split Diagnostics ─────────────────────────────────────")

    for name, split in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        pct   = len(split) / total * 100
        yr_min = split["year"].min() if "year" in split.columns else "?"
        yr_max = split["year"].max() if "year" in split.columns else "?"

        if target in split.columns and len(split) > 0:
            tgt_mean = split[target].mean()
            tgt_std  = split[target].std()
            tgt_med  = split[target].median()
        else:
            tgt_mean = tgt_std = tgt_med = float("nan")

        brands = split["brand_name"].nunique() if "brand_name" in split.columns else "?"

        logger.info(
            f"  {name:<6}: {len(split):>6,} rows ({pct:4.1f}%) | "
            f"years {yr_min}–{yr_max} | "
            f"{target} mean={tgt_mean:.4f} std={tgt_std:.4f} med={tgt_med:.4f} | "
            f"brands={brands}"
        )

    logger.info(f"  Total  : {total:,} rows (100%)")

    # Check target distribution similarity (train vs test mean shift)
    if target in df_train.columns and target in df_test.columns and len(df_test) > 0:
        shift = abs(df_train[target].mean() - df_test[target].mean())
        if shift > 0.5:
            logger.warning(
                f"  Large target mean shift between train and test: {shift:.4f}. "
                "Consider this when interpreting test metrics — data distribution may have shifted over time."
            )
        else:
            logger.info(f"  Target mean shift train→test: {shift:.4f} ✓ (within acceptable range)")

    # Brand coverage: every brand in val/test should be in train
    if "brand_name" in df_train.columns:
        train_brands = set(df_train["brand_name"].unique())
        val_brands   = set(df_val["brand_name"].unique())   if "brand_name" in df_val.columns   else set()
        test_brands  = set(df_test["brand_name"].unique())  if "brand_name" in df_test.columns  else set()

        unseen_val  = val_brands  - train_brands
        unseen_test = test_brands - train_brands

        if unseen_val:
            logger.warning(f"  {len(unseen_val)} brands in val not seen in train: {unseen_val}")
        else:
            logger.info("  All val brands seen in train ✓")

        if unseen_test:
            logger.warning(f"  {len(unseen_test)} brands in test not seen in train: {unseen_test}")
        else:
            logger.info("  All test brands seen in train ✓")

    logger.info("─────────────────────────────────────────────────────────")


# ── Target column check ───────────────────────────────────────────────────────

def verify_targets(df: pd.DataFrame, cfg: dict, logger: logging.Logger) -> None:
    """Warn if any target columns defined in config are missing from the dataframe."""
    targets = (
        [cfg["targets"]["primary"]]
        + cfg["targets"]["secondary"]
        + cfg["targets"]["curve_points"]
    )
    missing = [t for t in targets if t not in df.columns]
    if missing:
        logger.warning(f"  Target columns not yet present in data (will be added by feature_fusion.py): {missing}")
    else:
        logger.info(f"  All {len(targets)} target columns present in data ✓")


# ── Main ──────────────────────────────────────────────────────────────────────

def run(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg    = load_config(config_path)
    logger = get_logger()
    logger.info("══ Component 1 | splitter.py — START ══")

    # Load clean Dataset 2 (primary training data)
    df2_path = cfg["data"]["processed"]["dataset2_clean"]
    logger.info(f"Loading clean Dataset 2 from: {df2_path}")
    df = pd.read_parquet(df2_path)
    logger.info(f"Loaded: {len(df):,} rows × {df.shape[1]} cols")

    # Verify target columns exist
    verify_targets(df, cfg, logger)

    # Perform split
    split_cfg = cfg["split"]
    df_train, df_val, df_test = chronological_split(
        df              = df,
        train_end_year  = split_cfg["train_end_year"],
        val_year        = split_cfg["val_year"],
        test_year       = split_cfg["test_year"],
        date_col        = split_cfg["date_col"],
        logger          = logger,
    )

    # Primary target for diagnostics
    primary_target = cfg["targets"]["primary"]
    split_diagnostics(df_train, df_val, df_test, primary_target, logger)

    # Save splits
    save_parquet(df_train, cfg["data"]["processed"]["train"], logger)
    save_parquet(df_val,   cfg["data"]["processed"]["val"],   logger)
    save_parquet(df_test,  cfg["data"]["processed"]["test"],  logger)

    # Save a quick split metadata JSON for reproducibility
    import json
    meta = {
        "train_rows"      : len(df_train),
        "val_rows"        : len(df_val),
        "test_rows"       : len(df_test),
        "train_year_range": [int(df_train["year"].min()), int(df_train["year"].max())],
        "val_year"        : int(df_val["year"].iloc[0]) if len(df_val) else None,
        "test_year_range" : [int(df_test["year"].min()),  int(df_test["year"].max())]  if len(df_test) else None,
        "target"          : primary_target,
        "train_target_mean": float(df_train[primary_target].mean()) if primary_target in df_train.columns else None,
        "val_target_mean"  : float(df_val[primary_target].mean())   if primary_target in df_val.columns   else None,
        "test_target_mean" : float(df_test[primary_target].mean())  if primary_target in df_test.columns  else None,
    }
    meta_path = os.path.join(cfg["data"]["processed"]["dir"], "split_metadata.json")
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"  Split metadata saved → {meta_path}")

    logger.info("══ Component 1 | splitter.py — DONE ══")
    return df_train, df_val, df_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="REPA Splitter — Component 1")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run(config_path=args.config)
