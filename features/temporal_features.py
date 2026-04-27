"""
temporal_features.py — Component 2 / Feature Group 5
======================================================
Computes temporal features capturing:

  A. Brand posting rhythm
     - inter_post_gap_hours    : hours since brand's last post
     - rolling_5post_engagement: avg engagement of brand's last 5 posts
     - posting_frequency_7d    : posts per day in last 7 days
     - audience_warmth_score   : composite warmth of brand's recent engagement

  B. Post timing signals
     - is_peak_hour            : posted during high-engagement hours (7-9am, 12pm, 7-9pm)
     - is_peak_day             : posted Monday–Thursday (peak engagement days)
     - is_weekend              : weekend flag

  C. Trend momentum proxy
     - topic_freshness_score   : estimated novelty of content vs recent brand posts
     - hashtag_density         : hashtags per word (more = trend-chasing signal)
     - content_velocity_signal : product/launch keywords as trend proxy

All features are computed chronologically per brand (no lookahead leakage).

Usage:
    from features.temporal_features import TemporalFeatureBuilder
    builder = TemporalFeatureBuilder()
    df = builder.transform(df)
"""

import re
import logging
import numpy as np
import pandas as pd
from collections import deque

logger = logging.getLogger("temporal_features")

# ── Constants ─────────────────────────────────────────────────────────────────

PEAK_HOURS    = {7, 8, 9, 12, 13, 19, 20, 21}   # high-engagement posting windows
PEAK_DAYS     = {0, 1, 2, 3}                      # Mon=0, Tue=1, Wed=2, Thu=3

LAUNCH_KEYWORDS = re.compile(
    r"\b(drop|launch|new|release|just|now|today|introducing|available|limited|debut|first|collab)\b",
    re.IGNORECASE,
)

HASHTAG_PATTERN = re.compile(r"#\w+")
UNICODE_ZW      = re.compile(r"[\u200b\u200c\u200d\ufeff]")


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return UNICODE_ZW.sub("", text).strip()


def hours_between(ts1: pd.Timestamp, ts2: pd.Timestamp) -> float:
    """Return absolute hours between two timestamps. NaT-safe."""
    if pd.isna(ts1) or pd.isna(ts2):
        return np.nan
    delta = abs((ts2 - ts1).total_seconds())
    return delta / 3600


# ── TemporalFeatureBuilder ────────────────────────────────────────────────────

class TemporalFeatureBuilder:
    """
    Builds temporal features per post in chronological order per brand.

    Critical: df must be sorted chronologically before calling transform.
    If df is not sorted, results will leak future data into past rows.
    """

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all temporal feature columns to df.

        Expects: timestamp, brand_name, text_content,
                 caption_words, engagement_rate_log columns.
        Returns df with new temporal feature columns.
        """
        logger.info(f"Computing temporal features for {len(df):,} posts...")

        # Sort chronologically to avoid lookahead (keep original index)
        df = df.copy()
        original_order = df.index.copy()

        has_timestamp = df["timestamp"].notna().sum() > 0
        if has_timestamp:
            df = df.sort_values("timestamp", na_position="first").reset_index(drop=True)

        # ── Compute per-brand rolling features ───────────────────────────────
        inter_post_gap      = np.full(len(df), np.nan)
        rolling_5post_eng   = np.full(len(df), np.nan)
        posting_freq_7d     = np.full(len(df), np.nan)
        audience_warmth     = np.full(len(df), np.nan)
        topic_freshness     = np.full(len(df), np.nan)

        # Per-brand state (processed chronologically)
        brand_last_ts:      dict[str, pd.Timestamp | None] = {}
        brand_recent_eng:   dict[str, deque]               = {}
        brand_recent_ts:    dict[str, deque]               = {}
        brand_recent_texts: dict[str, deque]               = {}

        timestamps   = df["timestamp"].tolist()
        brands       = df["brand_name"].fillna("unknown").tolist()
        eng_rates    = df["engagement_rate_log"].fillna(0).tolist()
        texts        = df["text_content"].fillna("").tolist()

        for i, (ts, brand, eng, text) in enumerate(
            zip(timestamps, brands, eng_rates, texts)
        ):
            if brand not in brand_last_ts:
                brand_last_ts[brand]      = None
                brand_recent_eng[brand]   = deque(maxlen=5)
                brand_recent_ts[brand]    = deque(maxlen=30)   # 7-day window
                brand_recent_texts[brand] = deque(maxlen=10)   # freshness window

            # A. Inter-post gap
            if brand_last_ts[brand] is not None and pd.notna(ts):
                inter_post_gap[i] = hours_between(brand_last_ts[brand], ts)
            else:
                inter_post_gap[i] = np.nan

            # B. Rolling 5-post engagement avg (previous posts only)
            if len(brand_recent_eng[brand]) > 0:
                rolling_5post_eng[i] = np.mean(brand_recent_eng[brand])
            else:
                rolling_5post_eng[i] = np.nan

            # C. Posting frequency (posts per day in last 7 days)
            if pd.notna(ts) and len(brand_recent_ts[brand]) > 0:
                week_ago = ts - pd.Timedelta(days=7)
                posts_in_week = sum(
                    1 for t in brand_recent_ts[brand]
                    if pd.notna(t) and t >= week_ago
                )
                posting_freq_7d[i] = posts_in_week / 7
            else:
                posting_freq_7d[i] = np.nan

            # D. Audience warmth (weighted recent engagement: most recent = higher weight)
            recent_eng_list = list(brand_recent_eng[brand])
            if recent_eng_list:
                weights = np.linspace(1.0, 2.0, len(recent_eng_list))
                audience_warmth[i] = float(np.average(recent_eng_list, weights=weights))
            else:
                audience_warmth[i] = np.nan

            # E. Topic freshness: cosine distance via word overlap vs recent texts
            recent_texts_list = list(brand_recent_texts[brand])
            if recent_texts_list and text:
                text_words   = set(re.findall(r"\b\w+\b", clean_text(text).lower()))
                freshness_scores = []
                for prev_text in recent_texts_list[-5:]:
                    prev_words = set(re.findall(r"\b\w+\b", clean_text(prev_text).lower()))
                    if not text_words or not prev_words:
                        continue
                    union        = len(text_words | prev_words)
                    intersection = len(text_words & prev_words)
                    jaccard_sim  = intersection / max(union, 1)
                    freshness_scores.append(1.0 - jaccard_sim)   # distance = freshness
                topic_freshness[i] = float(np.mean(freshness_scores)) if freshness_scores else 0.5
            else:
                topic_freshness[i] = 0.5   # no history = neutral freshness

            # Update brand state AFTER computing features (no lookahead)
            if pd.notna(ts):
                brand_last_ts[brand] = ts
            brand_recent_eng[brand].append(eng)
            if pd.notna(ts):
                brand_recent_ts[brand].append(ts)
            brand_recent_texts[brand].append(text)

        # Attach rolling features
        df["inter_post_gap_hours"]     = inter_post_gap
        df["rolling_5post_engagement"] = rolling_5post_eng
        df["posting_frequency_7d"]     = posting_freq_7d
        df["audience_warmth_score"]    = audience_warmth
        df["topic_freshness_score"]    = topic_freshness

        # ── Impute NaN rolling features — skip first post per brand ─────────────
        # Mark the first post per brand (no rolling history → keep as 0 not median)
        first_post_mask = ~df.duplicated(subset=["brand_name"], keep="first")

        for col in ["inter_post_gap_hours", "rolling_5post_engagement",
                    "posting_frequency_7d", "audience_warmth_score"]:
            if df[col].isna().any():
                # Fill non-first-post NaNs with brand median
                df[col] = df.groupby("brand_name")[col].transform(
                    lambda x: x.fillna(x.median())
                )
                global_median = df[col].median()
                df[col] = df[col].fillna(global_median if pd.notna(global_median) else 0.0)
                # Force first post per brand back to 0.0 (no prior history)
                df.loc[first_post_mask, col] = 0.0

        df["topic_freshness_score"] = df["topic_freshness_score"].fillna(0.5)

        # ── Static timing features ────────────────────────────────────────────
        df["is_peak_hour"] = df["hour_of_day"].apply(
            lambda h: int(h in PEAK_HOURS) if pd.notna(h) and h >= 0 else 0
        )
        df["is_peak_day"] = df["day_of_week_num"].apply(
            lambda d: int(d in PEAK_DAYS) if pd.notna(d) and d >= 0 else 0
        )
        df["is_weekend"] = df["day_of_week_num"].apply(
            lambda d: int(d in {5, 6}) if pd.notna(d) and d >= 0 else 0
        )

        # ── Content velocity signal ───────────────────────────────────────────
        texts_list = df["text_content"].fillna("").tolist()
        df["content_velocity_signal"] = [
            min(len(LAUNCH_KEYWORDS.findall(clean_text(t))) / 3, 1.0)
            for t in texts_list
        ]

        # ── Hashtag density ───────────────────────────────────────────────────
        df["hashtag_density"] = df.apply(
            lambda row: (
                len(HASHTAG_PATTERN.findall(str(row["text_content"])))
                / max(row["caption_words"], 1)
            ),
            axis=1,
        )
        df["hashtag_density"] = df["hashtag_density"].clip(upper=1.0)

        # ── Log-transform gap (heavy right skew) ─────────────────────────────
        df["inter_post_gap_hours_log"] = np.log1p(df["inter_post_gap_hours"])

        # ── Restore original row order ────────────────────────────────────────
        if has_timestamp:
            df = df.sort_index()

        # ── Summary ──────────────────────────────────────────────────────────
        new_cols = [
            "inter_post_gap_hours", "inter_post_gap_hours_log",
            "rolling_5post_engagement", "posting_frequency_7d",
            "audience_warmth_score", "topic_freshness_score",
            "is_peak_hour", "is_peak_day", "is_weekend",
            "content_velocity_signal", "hashtag_density",
        ]
        logger.info(
            f"Temporal features complete. "
            f"inter_post_gap mean={df['inter_post_gap_hours'].mean():.1f}h | "
            f"audience_warmth mean={df['audience_warmth_score'].mean():.4f} | "
            f"peak_hour posts: {df['is_peak_hour'].sum():,}"
        )
        logger.info(f"New temporal cols ({len(new_cols)}): {new_cols}")
        return df
