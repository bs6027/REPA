"""
tests/test_component1.py — Component 1 Test Suite
====================================================
Tests every requirement Component 1 was supposed to meet:

  REQ-01  Both CSVs load without errors
  REQ-02  Schema validation catches missing columns
  REQ-03  Dataset 1 retains all 12,000 rows (synthetic, no cleaning drops)
  REQ-04  Dataset 2 drops low_quality_post rows
  REQ-05  Dataset 2 drops posts below min caption word count
  REQ-06  Missing dates are imputed from year+month where possible
  REQ-07  engagement_rate_log = log1p(engagement_rate) is correct
  REQ-08  followers_log = log1p(followers) is correct
  REQ-09  No nulls in numeric columns after preprocessing
  REQ-10  engagement_rate_log is always >= 0 (log1p of non-negative)
  REQ-11  Curve points: engagement_1h < engagement_6h < engagement_48h (order preserved)
  REQ-12  Curve fractions are in expected ranges (1h ~15%, 6h ~55%)
  REQ-13  Chronological split: train years <= 2023, val == 2024, test >= 2025
  REQ-14  Split masks are mutually exclusive (no row in two splits)
  REQ-15  All val/test brands appear in train (no cold-start brands)
  REQ-16  Target mean shift between train and test is small (< 0.01)
  REQ-17  Output parquet files exist and are non-empty
  REQ-18  Split metadata JSON exists and has correct keys
  REQ-19  Column standardisation: df2 raw names renamed to unified names
  REQ-20  Config loads correctly and has all required top-level keys

Run with:
    cd /home/claude/project
    pytest tests/test_component1.py -v
    pytest tests/test_component1.py -v --tb=short 2>&1 | head -80
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

BASE_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

from data.data_loader   import load_config, load_dataset1, load_dataset2
from data.preprocessor  import (
    preprocess_dataset1, preprocess_dataset2,
    estimate_curve_points, impute_missing_dates,
)
from data.splitter      import chronological_split, split_diagnostics

# ── Silence logs during tests ─────────────────────────────────────────────────
logging.disable(logging.CRITICAL)

# ── Fixtures ──────────────────────────────────────────────────────────────────

CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")


def cfg_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)

@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_PATH)

@pytest.fixture(scope="session")
def logger():
    log = logging.getLogger("test")
    log.disabled = True
    return log

@pytest.fixture(scope="session")
def df1_raw(cfg, logger):
    return load_dataset1(cfg_path(cfg["data"]["raw"]["dataset1"]), logger)

@pytest.fixture(scope="session")
def df2_raw(cfg, logger):
    return load_dataset2(cfg_path(cfg["data"]["raw"]["dataset2"]), logger)

@pytest.fixture(scope="session")
def df1_clean(df1_raw, cfg, logger):
    return preprocess_dataset1(df1_raw.copy(), cfg, logger)

@pytest.fixture(scope="session")
def df2_clean(df2_raw, cfg, logger):
    df = preprocess_dataset2(df2_raw.copy(), cfg, logger)
    return estimate_curve_points(df, logger)

@pytest.fixture(scope="session")
def splits(df2_clean, cfg, logger):
    sc = cfg["split"]
    return chronological_split(
        df2_clean,
        train_end_year = sc["train_end_year"],
        val_year       = sc["val_year"],
        test_year      = sc["test_year"],
        date_col       = sc["date_col"],
        logger         = logger,
    )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-01  Both CSVs load without errors
# ══════════════════════════════════════════════════════════════════════════════

class TestDataLoading:

    def test_req01_dataset1_loads(self, df1_raw):
        """REQ-01a: Dataset 1 loads and is a non-empty DataFrame."""
        assert isinstance(df1_raw, pd.DataFrame), "Dataset 1 is not a DataFrame"
        assert len(df1_raw) > 0, "Dataset 1 is empty"

    def test_req01_dataset2_loads(self, df2_raw):
        """REQ-01b: Dataset 2 loads and is a non-empty DataFrame."""
        assert isinstance(df2_raw, pd.DataFrame), "Dataset 2 is not a DataFrame"
        assert len(df2_raw) > 0, "Dataset 2 is empty"

    def test_req01_dataset1_row_count(self, df1_raw):
        """REQ-01c: Dataset 1 has exactly 12,000 rows as expected."""
        assert len(df1_raw) == 12_000, f"Expected 12,000 rows, got {len(df1_raw)}"

    def test_req01_dataset2_row_count(self, df2_raw):
        """REQ-01d: Dataset 2 has exactly 13,115 rows as expected."""
        assert len(df2_raw) == 13_115, f"Expected 13,115 rows, got {len(df2_raw)}"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-02  Schema validation catches missing columns
# ══════════════════════════════════════════════════════════════════════════════

class TestSchemaValidation:

    def test_req02_df1_required_columns_present(self, df1_raw):
        """REQ-02a: Dataset 1 has all required columns."""
        required = {
            "post_id", "timestamp", "platform", "text_content",
            "hashtags", "sentiment_score", "sentiment_label",
            "emotion_type", "toxicity_score", "likes_count",
            "shares_count", "comments_count", "impressions",
            "engagement_rate", "brand_name",
        }
        missing = required - set(df1_raw.columns)
        assert not missing, f"Dataset 1 missing required columns: {missing}"

    def test_req02_df2_required_columns_present(self, df2_raw):
        """REQ-02b: Dataset 2 has all required columns."""
        required = {
            "caption", "likes", "comments", "repost",
            "views", "brand", "followers", "has_image",
            "engagement_rate", "caption_len", "caption_words",
            "year", "month", "low_quality_post",
        }
        missing = required - set(df2_raw.columns)
        assert not missing, f"Dataset 2 missing required columns: {missing}"

    def test_req02_schema_error_on_bad_df(self, logger):
        """REQ-02c: Validation raises error on a deliberately broken DataFrame."""
        from data.data_loader import validate_schema
        bad_df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4]})
        required = {"col_a", "col_b", "col_MISSING"}
        result = validate_schema(bad_df, required, "test", logger)
        assert result is False, "validate_schema should return False when columns are missing"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-03  Dataset 1 row count preserved through preprocessing
# ══════════════════════════════════════════════════════════════════════════════

class TestDataset1Preprocessing:

    def test_req03_df1_rows_preserved(self, df1_clean, df1_raw):
        """REQ-03: Dataset 1 keeps all 12,000 rows — it's reference-only, nothing dropped."""
        assert len(df1_clean) == len(df1_raw), (
            f"Dataset 1 row count changed: {len(df1_raw)} → {len(df1_clean)}"
        )

    def test_req03_df1_has_temporal_cols(self, df1_clean):
        """REQ-03b: Temporal columns extracted from timestamp."""
        for col in ["hour_of_day", "day_of_week_num", "month", "year"]:
            assert col in df1_clean.columns, f"Missing temporal column: {col}"

    def test_req03_df1_engagement_rate_log(self, df1_clean):
        """REQ-03c: engagement_rate_log added and is log1p(engagement_rate)."""
        assert "engagement_rate_log" in df1_clean.columns
        expected = np.log1p(df1_clean["engagement_rate"])
        pd.testing.assert_series_equal(
            df1_clean["engagement_rate_log"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            rtol=1e-5,
        )

    def test_req03_df1_mentions_no_nulls(self, df1_clean):
        """REQ-03d: mentions column nulls filled with empty string."""
        assert df1_clean["mentions"].isna().sum() == 0, "mentions still has nulls after preprocessing"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-04  Dataset 2 drops low_quality_post rows
# ══════════════════════════════════════════════════════════════════════════════

class TestDataset2Dropping:

    def test_req04_low_quality_dropped(self, df2_clean, df2_raw):
        """REQ-04: All low_quality_post == 1 rows are removed."""
        # low_quality_post col in raw before rename
        n_low_quality = (df2_raw["low_quality_post"] == 1).sum()
        assert n_low_quality > 0, "Test precondition: dataset must have some low-quality posts"
        # After cleaning, no low_quality_post == 1 should remain
        if "low_quality_post" in df2_clean.columns:
            remaining = (df2_clean["low_quality_post"] == 1).sum()
            assert remaining == 0, f"{remaining} low-quality posts still present after preprocessing"

    def test_req05_short_captions_dropped(self, df2_clean, cfg):
        """REQ-05: Posts below min_caption_len words are removed."""
        min_words = cfg["preprocessing"]["min_caption_len"]
        if "caption_words" in df2_clean.columns:
            below_min = (df2_clean["caption_words"] < min_words).sum()
            assert below_min == 0, f"{below_min} posts still have caption_words < {min_words}"

    def test_req04_rows_reduced(self, df2_clean, df2_raw):
        """REQ-04b: Preprocessing removed at least some rows (not a no-op)."""
        assert len(df2_clean) < len(df2_raw), (
            "Dataset 2 preprocessing removed 0 rows — expected some cleaning to occur."
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-06  Missing date imputation
# ══════════════════════════════════════════════════════════════════════════════

class TestDateImputation:

    def test_req06_imputation_fills_from_year_month(self, logger):
        """REQ-06: Rows with null date but valid year+month get a synthetic date."""
        df_test = pd.DataFrame({
            "date":  [None,       "2023-05-10"],
            "year":  [2022.0,      2023.0],
            "month": [3.0,         5.0],
        })
        result = impute_missing_dates(df_test, logger)
        # First row should now have a date (2022-03-15)
        assert pd.notna(result["date"].iloc[0]), "Date imputation failed — row still null"
        assert "2022" in str(result["date"].iloc[0]), "Imputed date has wrong year"
        assert "03"   in str(result["date"].iloc[0]), "Imputed date has wrong month"

    def test_req06_non_null_dates_unchanged(self, logger):
        """REQ-06b: Rows that already have dates are not modified."""
        df_test = pd.DataFrame({
            "date":  ["2023-05-10", "2024-01-01"],
            "year":  [2023.0,        2024.0],
            "month": [5.0,           1.0],
        })
        result = impute_missing_dates(df_test, logger)
        assert result["date"].iloc[0] == "2023-05-10", "Existing date was modified"
        assert result["date"].iloc[1] == "2024-01-01", "Existing date was modified"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-07 & REQ-08  Log transforms correct
# ══════════════════════════════════════════════════════════════════════════════

class TestLogTransforms:

    def test_req07_engagement_rate_log_correct(self, df2_clean):
        """REQ-07: engagement_rate_log == log1p(engagement_rate) for every row."""
        assert "engagement_rate_log" in df2_clean.columns
        expected = np.log1p(df2_clean["engagement_rate"])
        np.testing.assert_allclose(
            df2_clean["engagement_rate_log"].values,
            expected.values,
            rtol=1e-5,
            err_msg="engagement_rate_log does not match log1p(engagement_rate)",
        )

    def test_req08_followers_log_correct(self, df2_clean):
        """REQ-08: followers_log == log1p(followers) for every row."""
        assert "followers_log" in df2_clean.columns
        expected = np.log1p(df2_clean["followers"])
        np.testing.assert_allclose(
            df2_clean["followers_log"].values,
            expected.values,
            rtol=1e-5,
            err_msg="followers_log does not match log1p(followers)",
        )

    def test_req10_engagement_rate_log_non_negative(self, df2_clean):
        """REQ-10: log1p of non-negative input is always >= 0."""
        assert (df2_clean["engagement_rate_log"] >= 0).all(), (
            "engagement_rate_log has negative values — original engagement_rate may be negative"
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-09  No nulls in numeric columns after preprocessing
# ══════════════════════════════════════════════════════════════════════════════

class TestNoNulls:

    def test_req09_no_numeric_nulls_df2(self, df2_clean):
        """REQ-09: No null values in any numeric column of cleaned Dataset 2."""
        num_cols    = df2_clean.select_dtypes(include=[np.number]).columns
        null_counts = df2_clean[num_cols].isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        assert cols_with_nulls.empty, (
            f"Numeric nulls remain in df2 after preprocessing:\n{cols_with_nulls}"
        )

    def test_req09_no_string_nulls_df2(self, df2_clean):
        """REQ-09b: No null values in string/object columns of cleaned Dataset 2."""
        str_cols    = df2_clean.select_dtypes(include=["object"]).columns
        null_counts = df2_clean[str_cols].isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        assert cols_with_nulls.empty, (
            f"String nulls remain in df2 after preprocessing:\n{cols_with_nulls}"
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-11 & REQ-12  Engagement curve points
# ══════════════════════════════════════════════════════════════════════════════

class TestCurvePoints:

    def test_req11_curve_columns_exist(self, df2_clean):
        """REQ-11a: All 3 curve point columns exist."""
        for col in ["engagement_1h", "engagement_6h", "engagement_48h"]:
            assert col in df2_clean.columns, f"Missing curve column: {col}"

    def test_req11_curve_order_preserved(self, df2_clean):
        """REQ-11b: 1h <= 6h <= 48h for every row."""
        assert (df2_clean["engagement_1h"] <= df2_clean["engagement_6h"]).all(), (
            "Some rows have engagement_1h > engagement_6h — curve order violated"
        )
        assert (df2_clean["engagement_6h"] <= df2_clean["engagement_48h"]).all(), (
            "Some rows have engagement_6h > engagement_48h — curve order violated"
        )

    def test_req12_curve_fractions_in_range(self, df2_clean):
        """REQ-12: 1h fraction ≈ 5–30%, 6h fraction ≈ 30–75% of 48h total."""
        total = df2_clean["engagement_48h"].replace(0, np.nan)
        frac_1h = (df2_clean["engagement_1h"] / total).dropna()
        frac_6h = (df2_clean["engagement_6h"] / total).dropna()

        mean_1h = frac_1h.mean()
        mean_6h = frac_6h.mean()

        assert 0.05 <= mean_1h <= 0.30, (
            f"Mean 1h fraction {mean_1h:.3f} outside expected range [0.05, 0.30]"
        )
        assert 0.30 <= mean_6h <= 0.75, (
            f"Mean 6h fraction {mean_6h:.3f} outside expected range [0.30, 0.75]"
        )

    def test_req12_curve_no_negatives(self, df2_clean):
        """REQ-12b: All curve point values are non-negative."""
        for col in ["engagement_1h", "engagement_6h", "engagement_48h"]:
            assert (df2_clean[col] >= 0).all(), f"{col} has negative values"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-13  Chronological split year boundaries
# ══════════════════════════════════════════════════════════════════════════════

class TestSplitBoundaries:

    def test_req13_train_year_max(self, splits, cfg):
        """REQ-13a: No row in train has year > train_end_year."""
        train, _, _ = splits
        max_year = cfg["split"]["train_end_year"]
        year_col = train["year"].dropna()
        assert (year_col <= max_year).all(), (
            f"Train set contains rows with year > {max_year}: "
            f"{sorted(year_col[year_col > max_year].unique())}"
        )

    def test_req13_val_year_exact(self, splits, cfg):
        """REQ-13b: Every row in val has year == val_year."""
        _, val, _ = splits
        expected_year = cfg["split"]["val_year"]
        year_col = val["year"].dropna()
        assert (year_col == expected_year).all(), (
            f"Val set has rows with year != {expected_year}: "
            f"{sorted(year_col[year_col != expected_year].unique())}"
        )

    def test_req13_test_year_min(self, splits, cfg):
        """REQ-13c: Every row in test has year >= test_year."""
        _, _, test = splits
        min_year = cfg["split"]["test_year"]
        year_col = test["year"].dropna()
        assert (year_col >= min_year).all(), (
            f"Test set has rows with year < {min_year}: "
            f"{sorted(year_col[year_col < min_year].unique())}"
        )

    def test_req13_all_splits_non_empty(self, splits):
        """REQ-13d: All three splits are non-empty."""
        train, val, test = splits
        assert len(train) > 0, "Train split is empty"
        assert len(val)   > 0, "Val split is empty"
        assert len(test)  > 0, "Test split is empty"

    def test_req13_split_sizes_reasonable(self, splits, df2_clean):
        """REQ-13e: Train >= 60% of total data (enough to learn from)."""
        train, val, test = splits
        total = len(train) + len(val) + len(test)
        train_pct = len(train) / total
        assert train_pct >= 0.60, (
            f"Train split is only {train_pct:.1%} of data — expected >= 60%"
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-14  Split masks are mutually exclusive
# ══════════════════════════════════════════════════════════════════════════════

class TestSplitExclusivity:

    def test_req14_no_index_overlap(self, splits, df2_clean):
        """REQ-14: No post appears in more than one split."""
        train, val, test = splits

        # Use a shared unique key: brand_name + timestamp + caption_words
        def make_key(df):
            return set(
                zip(
                    df["brand_name"].astype(str),
                    df.get("timestamp", pd.Series([""] * len(df))).astype(str),
                    df["caption_words"].astype(str),
                )
            )

        k_train = make_key(train)
        k_val   = make_key(val)
        k_test  = make_key(test)

        overlap_tv = k_train & k_val
        overlap_vt = k_val   & k_test
        overlap_tt = k_train & k_test

        assert not overlap_tv, f"train ∩ val overlap: {len(overlap_tv)} rows"
        assert not overlap_vt, f"val ∩ test overlap: {len(overlap_vt)} rows"
        assert not overlap_tt, f"train ∩ test overlap: {len(overlap_tt)} rows"

    def test_req14_total_rows_preserved(self, splits, df2_clean):
        """REQ-14b: train + val + test == total clean rows (no rows lost or duplicated)."""
        train, val, test = splits
        total_splits = len(train) + len(val) + len(test)
        # Allow for uncovered rows (rows with unexpected years excluded from all splits)
        assert total_splits <= len(df2_clean), (
            f"Splits contain more rows ({total_splits}) than clean dataset ({len(df2_clean)})"
        )
        assert total_splits >= len(df2_clean) * 0.99, (
            f"More than 1% of rows lost in split: {len(df2_clean) - total_splits} missing"
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-15  No unseen brands in val/test
# ══════════════════════════════════════════════════════════════════════════════

class TestBrandCoverage:

    def test_req15_val_brands_in_train(self, splits):
        """REQ-15a: Every brand in val appears in train."""
        train, val, _ = splits
        train_brands = set(train["brand_name"].unique())
        val_brands   = set(val["brand_name"].unique())
        unseen = val_brands - train_brands
        assert not unseen, (
            f"Val contains brands not seen in train: {unseen}. "
            "Model will have no embedding history for these brands."
        )

    def test_req15_test_brands_in_train(self, splits):
        """REQ-15b: Every brand in test appears in train."""
        train, _, test = splits
        train_brands = set(train["brand_name"].unique())
        test_brands  = set(test["brand_name"].unique())
        unseen = test_brands - train_brands
        assert not unseen, (
            f"Test contains brands not seen in train: {unseen}."
        )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-16  Target distribution shift
# ══════════════════════════════════════════════════════════════════════════════

class TestTargetDistribution:

    def test_req16_target_mean_shift_small(self, splits):
        """REQ-16: Mean target shift between train and test < 0.01."""
        train, _, test = splits
        target = "engagement_rate_log"
        shift = abs(train[target].mean() - test[target].mean())
        assert shift < 0.01, (
            f"Large target distribution shift: {shift:.5f}. "
            "Model trained on train may not generalise to test."
        )

    def test_req16_target_no_negatives(self, splits):
        """REQ-16b: Target column has no negative values in any split."""
        target = "engagement_rate_log"
        for name, split in zip(["train", "val", "test"], splits):
            neg = (split[target] < 0).sum()
            assert neg == 0, f"{name} split has {neg} negative values in {target}"

    def test_req16_target_variance_reasonable(self, splits):
        """REQ-16c: Target std in train is > 0 (model has something to learn)."""
        train, _, _ = splits
        std = train["engagement_rate_log"].std()
        assert std > 0, "Target has zero variance in train — model cannot learn anything"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-17  Output parquet files exist and are non-empty
# ══════════════════════════════════════════════════════════════════════════════

class TestOutputFiles:

    def test_req17_parquet_files_exist(self, cfg):
        """REQ-17: All expected parquet output files were created."""
        expected_files = [
            cfg_path(cfg["data"]["processed"]["dataset1_clean"]),
            cfg_path(cfg["data"]["processed"]["dataset2_clean"]),
            cfg_path(cfg["data"]["processed"]["train"]),
            cfg_path(cfg["data"]["processed"]["val"]),
            cfg_path(cfg["data"]["processed"]["test"]),
        ]
        for path in expected_files:
            assert os.path.exists(path), f"Expected output file not found: {path}"

    def test_req17_parquet_files_non_empty(self, cfg):
        """REQ-17b: All parquet files have at least 1 row."""
        files = {
            "df1_clean": cfg_path(cfg["data"]["processed"]["dataset1_clean"]),
            "df2_clean": cfg_path(cfg["data"]["processed"]["dataset2_clean"]),
            "train":     cfg_path(cfg["data"]["processed"]["train"]),
            "val":       cfg_path(cfg["data"]["processed"]["val"]),
            "test":      cfg_path(cfg["data"]["processed"]["test"]),
        }
        for name, path in files.items():
            df = pd.read_parquet(path)
            assert len(df) > 0, f"{name} parquet file is empty: {path}"

    def test_req17_parquet_readable(self, cfg):
        """REQ-17c: Parquet files can be read back correctly."""
        train_path = cfg_path(cfg["data"]["processed"]["train"])
        df = pd.read_parquet(train_path)
        assert isinstance(df, pd.DataFrame)
        assert "engagement_rate_log" in df.columns, "Target column missing from saved train parquet"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-18  Split metadata JSON
# ══════════════════════════════════════════════════════════════════════════════

class TestMetadata:

    def test_req18_metadata_exists(self, cfg):
        """REQ-18: split_metadata.json was created."""
        meta_path = os.path.join(cfg_path(cfg["data"]["processed"]["dir"]), "split_metadata.json")
        assert os.path.exists(meta_path), f"split_metadata.json not found at {meta_path}"

    def test_req18_metadata_has_required_keys(self, cfg):
        """REQ-18b: Metadata JSON contains all required keys."""
        meta_path = os.path.join(cfg_path(cfg["data"]["processed"]["dir"]), "split_metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        required_keys = {
            "train_rows", "val_rows", "test_rows",
            "train_year_range", "val_year", "test_year_range",
            "target", "train_target_mean", "val_target_mean", "test_target_mean",
        }
        missing_keys = required_keys - set(meta.keys())
        assert not missing_keys, f"Metadata missing keys: {missing_keys}"

    def test_req18_metadata_values_consistent(self, cfg, splits):
        """REQ-18c: Metadata row counts match actual split sizes."""
        meta_path = os.path.join(cfg_path(cfg["data"]["processed"]["dir"]), "split_metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        train, val, test = splits
        assert meta["train_rows"] == len(train), "Metadata train_rows mismatch"
        assert meta["val_rows"]   == len(val),   "Metadata val_rows mismatch"
        assert meta["test_rows"]  == len(test),  "Metadata test_rows mismatch"

# ══════════════════════════════════════════════════════════════════════════════
# REQ-19  Column standardisation
# ══════════════════════════════════════════════════════════════════════════════

class TestColumnStandardisation:

    def test_req19_unified_column_names(self, df2_clean):
        """REQ-19: df2 raw names (likes, repost, views) renamed to unified names."""
        # Old raw names should NOT be present
        old_names = ["likes", "repost", "views", "brand", "comments"]
        for col in old_names:
            assert col not in df2_clean.columns, (
                f"Raw column '{col}' still present in df2_clean — rename failed"
            )

    def test_req19_new_column_names_present(self, df2_clean):
        """REQ-19b: Unified names are present in df2_clean."""
        new_names = ["likes_count", "shares_count", "impressions", "brand_name", "comments_count"]
        for col in new_names:
            assert col in df2_clean.columns, (
                f"Unified column '{col}' not found in df2_clean — rename failed"
            )

# ══════════════════════════════════════════════════════════════════════════════
# REQ-20  Config correctness
# ══════════════════════════════════════════════════════════════════════════════

class TestConfig:

    def test_req20_config_loads(self, cfg):
        """REQ-20: config.yaml loads as a non-empty dict."""
        assert isinstance(cfg, dict), "Config is not a dictionary"
        assert len(cfg) > 0, "Config is empty"

    def test_req20_config_top_level_keys(self, cfg):
        """REQ-20b: All required top-level sections present in config."""
        required_sections = {"project", "data", "split", "preprocessing", "targets", "features", "logging"}
        missing = required_sections - set(cfg.keys())
        assert not missing, f"Config missing top-level sections: {missing}"

    def test_req20_split_years_logical(self, cfg):
        """REQ-20c: Split year boundaries are in correct chronological order."""
        sc = cfg["split"]
        assert sc["train_end_year"] < sc["val_year"], (
            "train_end_year must be before val_year"
        )
        assert sc["val_year"] < sc["test_year"], (
            "val_year must be before test_year"
        )

    def test_req20_bert_dim_correct(self, cfg):
        """REQ-20d: TwHIN-BERT dimension is 768 (standard BERT base)."""
        assert cfg["features"]["bert_dim"] == 768, (
            f"Expected bert_dim=768, got {cfg['features']['bert_dim']}"
        )

    def test_req20_engagement_transform_is_log1p(self, cfg):
        """REQ-20e: Engagement transform is log1p as designed."""
        assert cfg["preprocessing"]["engagement_transform"] == "log1p", (
            "Engagement transform should be log1p"
        )