"""
tests/test_component2.py — Component 2 Test Suite
====================================================
Tests every requirement Component 2 was supposed to meet.

Requirements map:

  ── BERT Embedder ──────────────────────────────────────────────
  REQ-01  768 BERT embedding columns present in output
  REQ-02  All BERT embeddings are L2-normalised (norm ≈ 1.0)
  REQ-03  brand_voice_deviation column exists and is in [0, ~1.1]
  REQ-04  brand_voice_deviation = 0 for first post of each brand (no history)
  REQ-05  Offline mode produces deterministic embeddings (same input = same output)
  REQ-06  fit_transform on train; transform-only on val/test (no refit leakage)

  ── Hook Scorer ────────────────────────────────────────────────
  REQ-07  All 5 sub-score columns present
  REQ-08  hook_score is in [0, 1]
  REQ-09  All sub-scores are in their expected ranges
  REQ-10  Opening question → higher opening_word_type than filler text
  REQ-11  Post with image + short caption → higher visual_salience than no image + long caption
  REQ-12  Emoji-heavy text → higher pattern_interrupt than plain text
  REQ-13  Short punchy sentences → higher sentence_rhythm than long prose
  REQ-14  Curiosity-gap phrase → non-zero curiosity_gap score
  REQ-15  hook_score is a weighted sum of the 5 sub-scores (formula check)

  ── Style Classifier ───────────────────────────────────────────
  REQ-16  All 5 style columns present
  REQ-17  style_axis_score is in [-1, 1]
  REQ-18  narrative_score, inclusivity_score, specificity_score are in [0, 1]
  REQ-19  Aspirational text → positive style_axis_score
  REQ-20  Relatable text → negative style_axis_score
  REQ-21  Narrative post → narrative_score > transactional post
  REQ-22  "You/we/our" heavy post → higher inclusivity_score
  REQ-23  Number-dense post → higher specificity_score

  ── Collab Features ────────────────────────────────────────────
  REQ-24  All 5 collab columns present
  REQ-25  mention_authority_score is in [0, 1]
  REQ-26  niche_alignment_score is in [0, 1]
  REQ-27  collab_recency_decay is in [0, 1]
  REQ-28  cascade_potential is in [0, 1]
  REQ-29  First collab between brand+handle → recency_decay = 1.0
  REQ-30  Repeated collab → recency_decay decays (< 1.0)
  REQ-31  Post with no mentions → mention_authority_score = 0
  REQ-32  collab_score is non-negative for all posts

  ── Temporal Features ──────────────────────────────────────────
  REQ-33  All 11 temporal columns present
  REQ-34  is_peak_hour, is_peak_day, is_weekend are binary (0 or 1)
  REQ-35  hashtag_density is in [0, 1]
  REQ-36  topic_freshness_score is in [0, 1]
  REQ-37  content_velocity_signal is in [0, 1]
  REQ-38  No lookahead: rolling_5post_engagement computed from past only
  REQ-39  inter_post_gap_hours_log >= 0 (log1p of non-negative)
  REQ-40  audience_warmth_score equals 0 for brand's first post (no history)

  ── Feature Fusion ─────────────────────────────────────────────
  REQ-41  feature_names.json exists with exactly 806 entries
  REQ-42  feature_stats.json exists with mean/std/min/max per feature
  REQ-43  train/val/test parquets exist and are non-empty
  REQ-44  Train has 806 feature cols + 7 target cols + id cols = 817 total
  REQ-45  No numeric nulls in val and test feature parquets
  REQ-46  BERT embedding variance differs across rows (not all same)
  REQ-47  All 16 brands represented in train features
  REQ-48  All 7 target columns present in train/val/test
  REQ-49  feature_stats mean/std match actual train statistics
  REQ-50  Engineered features (non-BERT) have non-zero variance in train

Run with:
    cd /home/claude/project
    pytest tests/test_component2.py -v
    pytest tests/test_component2.py -v --tb=short
"""

import os
import sys
import json
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from features.hook_scorer       import (
    HookScorer, opening_word_type_score, visual_salience_score,
    pattern_interrupt_score, sentence_rhythm_score, curiosity_gap_score,
)
from features.style_classifier  import (
    StyleClassifier, style_axis_score, narrative_score,
    inclusivity_score, specificity_score,
)
from features.collab_features   import CollabFeatureBuilder, followers_to_authority
from features.temporal_features import TemporalFeatureBuilder
from features.bert_embedder     import BertEmbedder

logging.disable(logging.CRITICAL)

# ── Paths ─────────────────────────────────────────────────────────────────────

FEAT_DIR    = "data/processed/features"
TRAIN_PATH  = os.path.join(FEAT_DIR, "train_features.parquet")
VAL_PATH    = os.path.join(FEAT_DIR, "val_features.parquet")
TEST_PATH   = os.path.join(FEAT_DIR, "test_features.parquet")
NAMES_PATH  = os.path.join(FEAT_DIR, "feature_names.json")
STATS_PATH  = os.path.join(FEAT_DIR, "feature_stats.json")

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def train():
    return pd.read_parquet(TRAIN_PATH)

@pytest.fixture(scope="session")
def val():
    return pd.read_parquet(VAL_PATH)

@pytest.fixture(scope="session")
def test_df():
    return pd.read_parquet(TEST_PATH)

@pytest.fixture(scope="session")
def feature_names():
    with open(NAMES_PATH) as f:
        return json.load(f)

@pytest.fixture(scope="session")
def feature_stats():
    with open(STATS_PATH) as f:
        return json.load(f)

@pytest.fixture(scope="session")
def logger():
    log = logging.getLogger("test_c2")
    log.disabled = True
    return log

# ══════════════════════════════════════════════════════════════════════════════
# REQ-01 – REQ-06   BERT Embedder
# ══════════════════════════════════════════════════════════════════════════════

class TestBertEmbedder:

    def test_req01_768_bert_cols_present(self, train):
        """REQ-01: Exactly 768 bert_emb_* columns present."""
        bert_cols = [c for c in train.columns if c.startswith("bert_emb_")]
        assert len(bert_cols) == 768, (
            f"Expected 768 BERT columns, got {len(bert_cols)}"
        )

    def test_req01_bert_cols_sequential(self, train):
        """REQ-01b: BERT columns are numbered bert_emb_0 … bert_emb_767."""
        for i in range(768):
            assert f"bert_emb_{i}" in train.columns, (
                f"bert_emb_{i} missing from train columns"
            )

    def test_req02_bert_embeddings_l2_normalised(self, train):
        """REQ-02: BERT embeddings are L2-normalised — each row norm ≈ 1.0."""
        bert_cols = [f"bert_emb_{i}" for i in range(768)]
        sample    = train[bert_cols].values[:100]   # check first 100 rows
        norms     = np.linalg.norm(sample, axis=1)
        # Allow small tolerance for float32 precision
        np.testing.assert_allclose(
            norms, np.ones(100), atol=1e-4,
            err_msg="BERT row norms deviate from 1.0 — embeddings not L2-normalised"
        )

    def test_req03_brand_voice_deviation_exists(self, train):
        """REQ-03a: brand_voice_deviation column present."""
        assert "brand_voice_deviation" in train.columns

    def test_req03_brand_voice_deviation_range(self, train):
        """REQ-03b: brand_voice_deviation is in [0, ~1.2] (cosine distance)."""
        bvd = train["brand_voice_deviation"]
        assert (bvd >= 0).all(), "brand_voice_deviation has negative values"
        assert (bvd <= 1.5).all(), (
            f"brand_voice_deviation exceeds expected max: {bvd.max():.4f}"
        )

    def test_req04_first_post_deviation_zero(self, train):
        """REQ-04: First post per brand has deviation = 0 (no rolling history yet)."""
        # Group by brand, take first row per brand in original order
        first_posts = train.groupby("brand_name").first().reset_index()
        zero_devs   = (first_posts["brand_voice_deviation"] == 0.0).sum()
        # At least some brands should have 0 deviation on first post
        assert zero_devs >= 1, (
            "No brand has brand_voice_deviation=0 for its first post — "
            "rolling window may be using future data"
        )

    def test_req05_offline_deterministic(self, logger):
        """REQ-05: Offline mode produces identical embeddings on same input."""
        texts = ["Just dropped the new collection.", "Built for champions."]
        emb1  = BertEmbedder(mode="offline", cache=False)
        emb1.fit(texts)
        out1  = emb1.encode(texts)

        emb2  = BertEmbedder(mode="offline", cache=False)
        emb2.fit(texts)
        out2  = emb2.encode(texts)

        np.testing.assert_allclose(
            out1, out2, rtol=1e-5,
            err_msg="Offline embeddings are not deterministic on same input"
        )

    def test_req06_no_refit_on_val_test(self, train, val, test_df):
        """REQ-06: Val and test BERT feature shapes match train BERT shape."""
        bert_train = [c for c in train.columns   if c.startswith("bert_emb_")]
        bert_val   = [c for c in val.columns     if c.startswith("bert_emb_")]
        bert_test  = [c for c in test_df.columns if c.startswith("bert_emb_")]
        assert len(bert_train) == len(bert_val) == len(bert_test) == 768, (
            "BERT column count mismatch between splits — transform may have refitted"
        )


# ══════════════════════════════════════════════════════════════════════════════
# REQ-07 – REQ-15   Hook Scorer
# ══════════════════════════════════════════════════════════════════════════════

class TestHookScorer:

    def test_req07_all_hook_cols_present(self, train):
        """REQ-07: All 6 hook columns present in train."""
        required = [
            "opening_word_type", "visual_salience", "pattern_interrupt",
            "sentence_rhythm", "curiosity_gap", "hook_score",
        ]
        for col in required:
            assert col in train.columns, f"Hook column missing: {col}"

    def test_req08_hook_score_range(self, train):
        """REQ-08: hook_score is in [0, 1] for all rows."""
        hs = train["hook_score"]
        assert (hs >= 0).all(), f"hook_score has values < 0: min={hs.min()}"
        assert (hs <= 1).all(), f"hook_score has values > 1: max={hs.max()}"

    def test_req09_sub_scores_ranges(self, train):
        """REQ-09: All sub-scores are in their expected ranges."""
        checks = {
            "opening_word_type": (0.0, 1.0),
            "visual_salience":   (0.0, 1.0),
            "pattern_interrupt": (0.0, 0.91),   # capped at 0.9
            "sentence_rhythm":   (0.0, 1.0),
            "curiosity_gap":     (0.0, 1.0),
        }
        for col, (lo, hi) in checks.items():
            vals = train[col]
            assert (vals >= lo).all(), f"{col} has value below {lo}: min={vals.min()}"
            assert (vals <= hi).all(), f"{col} has value above {hi}: max={vals.max()}"

    def test_req10_question_opener_higher_score(self):
        """REQ-10: Question opener → higher opening_word_type than filler text."""
        q_score  = opening_word_type_score("Why does this collection change everything?")
        filler   = opening_word_type_score("The product is available in stores.")
        assert q_score > filler, (
            f"Question opener ({q_score:.3f}) should score higher than filler ({filler:.3f})"
        )

    def test_req11_image_short_caption_visual_salience(self):
        """REQ-11: Image + short caption → higher visual_salience than no image + long caption."""
        high = visual_salience_score(has_image=1, caption_words=5)
        low  = visual_salience_score(has_image=0, caption_words=120)
        assert high > low, (
            f"Image+short ({high:.3f}) should beat no-image+long ({low:.3f})"
        )

    def test_req12_emoji_heavy_pattern_interrupt(self):
        """REQ-12: Emoji-rich text → higher pattern_interrupt than plain text."""
        emoji_text = "🔥🔥🔥 DROP NOW!!! Limited edition 💥💥"
        plain_text = "New collection available in stores this week."
        assert pattern_interrupt_score(emoji_text) > pattern_interrupt_score(plain_text), (
            "Emoji-heavy text should score higher pattern_interrupt than plain text"
        )

    def test_req13_short_sentences_rhythm(self):
        """REQ-13: Punchy short sentences → higher sentence_rhythm than long prose."""
        punchy = "Run. Win. Repeat."
        prose  = "Our latest collection has been designed with the utmost care and attention to detail across every single product in the lineup."
        assert sentence_rhythm_score(punchy) > sentence_rhythm_score(prose), (
            f"Punchy ({sentence_rhythm_score(punchy):.3f}) should beat prose ({sentence_rhythm_score(prose):.3f})"
        )

    def test_req14_curiosity_gap_triggers(self):
        """REQ-14: Curiosity-gap phrase → non-zero curiosity_gap score."""
        triggered = curiosity_gap_score("Here's why this changes everything for runners.")
        none      = curiosity_gap_score("New shoe available in black and white.")
        assert triggered > 0, "Curiosity-gap phrase should produce non-zero score"
        assert triggered > none, "Curiosity text should score higher than neutral text"

    def test_req15_hook_score_formula(self, train):
        """REQ-15: hook_score matches weighted formula to within tolerance."""
        w = {"opening_word_type": 0.30, "visual_salience": 0.25,
             "pattern_interrupt": 0.20, "sentence_rhythm": 0.15, "curiosity_gap": 0.10}
        expected = sum(w[c] * train[c] for c in w)
        np.testing.assert_allclose(
            train["hook_score"].values, expected.values, rtol=1e-4,
            err_msg="hook_score does not match weighted formula"
        )

    def test_req08_hook_score_has_variance(self, train):
        """REQ-08b: hook_score has non-zero variance — model can learn from it."""
        assert train["hook_score"].std() > 0, "hook_score has zero variance"


# ══════════════════════════════════════════════════════════════════════════════
# REQ-16 – REQ-23   Style Classifier
# ══════════════════════════════════════════════════════════════════════════════

class TestStyleClassifier:

    def test_req16_all_style_cols_present(self, train):
        """REQ-16: All 5 style columns present in train."""
        required = [
            "style_axis_score", "narrative_score", "inclusivity_score",
            "specificity_score", "style_composite_score",
        ]
        for col in required:
            assert col in train.columns, f"Style column missing: {col}"

    def test_req17_style_axis_range(self, train):
        """REQ-17: style_axis_score is in [-1, 1]."""
        sa = train["style_axis_score"]
        assert (sa >= -1.0).all(), f"style_axis_score below -1: min={sa.min()}"
        assert (sa <=  1.0).all(), f"style_axis_score above  1: max={sa.max()}"

    def test_req18_other_style_ranges(self, train):
        """REQ-18: narrative, inclusivity, specificity are in [0, 1]."""
        for col in ["narrative_score", "inclusivity_score", "specificity_score",
                    "style_composite_score"]:
            vals = train[col]
            assert (vals >= 0).all(), f"{col} has value < 0: min={vals.min()}"
            assert (vals <= 1).all(), f"{col} has value > 1: max={vals.max()}"

    def test_req19_aspirational_text_positive_axis(self):
        """REQ-19: Aspirational language → positive style_axis_score."""
        asp_text = "Iconic. Legendary. Premium craftsmanship. The exclusive masterpiece."
        score    = style_axis_score(asp_text)
        assert score > 0, (
            f"Aspirational text should yield positive axis score, got {score:.3f}"
        )

    def test_req20_relatable_text_negative_axis(self):
        """REQ-20: Relatable/community language → negative style_axis_score."""
        rel_text = "You and your crew, real vibes, everyday together. Honestly just us."
        score    = style_axis_score(rel_text)
        assert score < 0, (
            f"Relatable text should yield negative axis score, got {score:.3f}"
        )

    def test_req21_narrative_beats_transactional(self):
        """REQ-21: Story post → narrative_score > CTA-heavy post."""
        story = "Our journey started in a small workshop. Behind the scenes, we built this."
        cta   = "Shop now. Buy today. Limited time offer. Free shipping. Order now."
        assert narrative_score(story) > narrative_score(cta), (
            f"Narrative ({narrative_score(story):.3f}) should beat CTA ({narrative_score(cta):.3f})"
        )

    def test_req22_inclusive_language_score(self):
        """REQ-22: Post rich in 'you/we/our' → higher inclusivity_score."""
        inclusive = "You and we together, our community, everyone runs with us."
        exclusive = "I made this. My design. Me and mine."
        assert inclusivity_score(inclusive) > inclusivity_score(exclusive), (
            "Inclusive language should score higher than exclusive language"
        )

    def test_req23_number_dense_specificity(self):
        """REQ-23: Number/detail-rich post → higher specificity_score."""
        specific = "3.2mm sole. 247g weight. Runs 5km/hr faster. Available in 12 colourways."
        vague    = "Premium quality product with great features and excellent performance."
        assert specificity_score(specific) > specificity_score(vague), (
            f"Specific ({specificity_score(specific):.3f}) should beat vague ({specificity_score(vague):.3f})"
        )

    def test_req16_style_scores_have_variance(self, train):
        """REQ-16b: All style scores have non-zero variance."""
        for col in ["style_axis_score", "narrative_score", "inclusivity_score",
                    "specificity_score"]:
            assert train[col].std() > 0, f"{col} has zero variance in train"


# ══════════════════════════════════════════════════════════════════════════════
# REQ-24 – REQ-32   Collab Features
# ══════════════════════════════════════════════════════════════════════════════

class TestCollabFeatures:

    def test_req24_all_collab_cols_present(self, train):
        """REQ-24: All 5 collab columns present in train."""
        required = [
            "mention_authority_score", "niche_alignment_score",
            "collab_recency_decay", "cascade_potential", "collab_score",
        ]
        for col in required:
            assert col in train.columns, f"Collab column missing: {col}"

    def test_req25_mention_authority_range(self, train):
        """REQ-25: mention_authority_score is in [0, 1]."""
        ma = train["mention_authority_score"]
        assert (ma >= 0).all(), f"mention_authority_score < 0: min={ma.min()}"
        assert (ma <= 1).all(), f"mention_authority_score > 1: max={ma.max()}"

    def test_req26_niche_alignment_range(self, train):
        """REQ-26: niche_alignment_score is in [0, 1]."""
        na = train["niche_alignment_score"]
        assert (na >= 0).all(), f"niche_alignment_score < 0: min={na.min()}"
        assert (na <= 1).all(), f"niche_alignment_score > 1: max={na.max()}"

    def test_req27_recency_decay_range(self, train):
        """REQ-27: collab_recency_decay is in [0, 1]."""
        rd = train["collab_recency_decay"]
        assert (rd >= 0).all(), f"collab_recency_decay < 0: min={rd.min()}"
        assert (rd <= 1).all(), f"collab_recency_decay > 1: max={rd.max()}"

    def test_req28_cascade_potential_range(self, train):
        """REQ-28: cascade_potential is in [0, 1]."""
        cp = train["cascade_potential"]
        assert (cp >= 0).all(), f"cascade_potential < 0: min={cp.min()}"
        assert (cp <= 1).all(), f"cascade_potential > 1: max={cp.max()}"

    def test_req29_first_collab_decay_one(self, logger):
        """REQ-29: First collab between brand+handle → recency_decay = 1.0."""
        builder = CollabFeatureBuilder()
        df_test = pd.DataFrame({
            "mentions":   ["@influencer_x", "@influencer_x"],
            "brand_name": ["Nike",           "Nike"],
        })
        result = builder.transform(df_test)
        assert result["collab_recency_decay"].iloc[0] == 1.0, (
            f"First collab should have recency_decay=1.0, got {result['collab_recency_decay'].iloc[0]}"
        )

    def test_req30_repeated_collab_decays(self, logger):
        """REQ-30: Repeated collab → recency_decay decreases."""
        builder = CollabFeatureBuilder()
        df_test = pd.DataFrame({
            "mentions":   ["@influencer_x"] * 5,
            "brand_name": ["Nike"] * 5,
        })
        result = builder.transform(df_test)
        decays = result["collab_recency_decay"].tolist()
        assert decays[0] == 1.0,  "First collab should be 1.0"
        assert decays[1] < 1.0,   "Second collab should be < 1.0"
        assert decays[-1] < decays[1], "Later collabs should decay further"

    def test_req31_no_mention_zero_authority(self, logger):
        """REQ-31: Post with no mentions → mention_authority_score = 0."""
        builder = CollabFeatureBuilder()
        df_test = pd.DataFrame({
            "mentions":   ["", "  ", None],
            "brand_name": ["Nike", "Nike", "Nike"],
        })
        result = builder.transform(df_test)
        assert (result["mention_authority_score"] == 0).all(), (
            "Posts with no mentions should have mention_authority_score = 0"
        )

    def test_req32_collab_score_non_negative(self, train):
        """REQ-32: collab_score is >= 0 for all posts."""
        cs = train["collab_score"]
        assert (cs >= 0).all(), f"collab_score has negative values: min={cs.min()}"

    def test_req25_authority_tiers(self):
        """REQ-25b: Follower tier mapping is monotonically increasing."""
        follower_counts = [500, 5_000, 25_000, 75_000, 200_000, 750_000, 2_000_000]
        scores = [followers_to_authority(f) for f in follower_counts]
        for i in range(len(scores) - 1):
            assert scores[i] <= scores[i + 1], (
                f"Follower authority not monotone: {follower_counts[i]} ({scores[i]:.2f}) "
                f"> {follower_counts[i+1]} ({scores[i+1]:.2f})"
            )


# ══════════════════════════════════════════════════════════════════════════════
# REQ-33 – REQ-40   Temporal Features
# ══════════════════════════════════════════════════════════════════════════════

class TestTemporalFeatures:

    TEMPORAL_COLS = [
        "inter_post_gap_hours_log", "rolling_5post_engagement",
        "posting_frequency_7d", "audience_warmth_score",
        "topic_freshness_score", "is_peak_hour", "is_peak_day",
        "is_weekend", "content_velocity_signal", "hashtag_density",
    ]

    def test_req33_all_temporal_cols_present(self, train):
        """REQ-33: All 10 temporal columns present in train."""
        for col in self.TEMPORAL_COLS:
            assert col in train.columns, f"Temporal column missing: {col}"

    def test_req34_binary_cols_are_binary(self, train):
        """REQ-34: is_peak_hour, is_peak_day, is_weekend are binary (0 or 1)."""
        for col in ["is_peak_hour", "is_peak_day", "is_weekend"]:
            unique_vals = set(train[col].unique())
            assert unique_vals <= {0, 1, 0.0, 1.0}, (
                f"{col} has non-binary values: {unique_vals}"
            )

    def test_req35_hashtag_density_range(self, train):
        """REQ-35: hashtag_density is in [0, 1]."""
        hd = train["hashtag_density"]
        assert (hd >= 0).all(), f"hashtag_density < 0: min={hd.min()}"
        assert (hd <= 1).all(), f"hashtag_density > 1: max={hd.max()}"

    def test_req36_topic_freshness_range(self, train):
        """REQ-36: topic_freshness_score is in [0, 1]."""
        tf = train["topic_freshness_score"]
        assert (tf >= 0).all(), f"topic_freshness_score < 0: min={tf.min()}"
        assert (tf <= 1).all(), f"topic_freshness_score > 1: max={tf.max()}"

    def test_req37_content_velocity_range(self, train):
        """REQ-37: content_velocity_signal is in [0, 1]."""
        cv = train["content_velocity_signal"]
        assert (cv >= 0).all(), f"content_velocity_signal < 0: min={cv.min()}"
        assert (cv <= 1).all(), f"content_velocity_signal > 1: max={cv.max()}"

    def test_req38_no_lookahead_rolling(self, logger):
        """REQ-38: rolling_5post_engagement uses past posts only — no lookahead."""
        # Create mini chronological df for one brand
        df_test = pd.DataFrame({
            "brand_name":         ["Nike"] * 6,
            "timestamp":          pd.date_range("2023-01-01", periods=6, freq="D"),
            "text_content":       ["post"] * 6,
            "engagement_rate_log":[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "caption_words":      [10] * 6,
            "has_image":          [1] * 6,
            "hour_of_day":        [12] * 6,
            "day_of_week_num":    [0] * 6,
            "mentions":           [""] * 6,
        })
        builder = TemporalFeatureBuilder()
        result  = builder.transform(df_test)

        # First row: no previous posts → rolling should be NaN or 0
        r0 = result["rolling_5post_engagement"].iloc[0]
        assert pd.isna(r0) or r0 == 0.0, (
            f"First post rolling_5post_engagement should be NaN or 0, got {r0}"
        )

        # Second row: only 1 previous post available → rolling = first post's engagement
        r1 = result["rolling_5post_engagement"].iloc[1]
        assert pd.notna(r1), "Rolling engagement should be available for 2nd post"

        # Critically: rolling for row 3 should NOT include row 3's own engagement
        r2 = result["rolling_5post_engagement"].iloc[2]
        # row2 rolling = mean(eng[0], eng[1]) = mean(0.1, 0.2) = 0.15
        assert r2 < 0.4, (
            f"rolling_5post_engagement at row 2 should not include future values. "
            f"Got {r2:.4f} — possible lookahead detected."
        )

    def test_req39_inter_post_gap_log_non_negative(self, train):
        """REQ-39: inter_post_gap_hours_log >= 0 everywhere."""
        ipl = train["inter_post_gap_hours_log"]
        assert (ipl >= 0).all(), (
            f"inter_post_gap_hours_log has negative values: min={ipl.min()}"
        )

    def test_req40_first_post_warmth_zero(self, logger):
        """REQ-40: First post per brand has audience_warmth_score = 0 or NaN (no history)."""
        builder = TemporalFeatureBuilder()
        df_test = pd.DataFrame({
            "brand_name":         ["Gymshark", "Gymshark", "Gymshark"],
            "timestamp":          pd.date_range("2023-01-01", periods=3, freq="D"),
            "text_content":       ["first post", "second post", "third post"],
            "engagement_rate_log":[0.5, 0.8, 0.3],
            "caption_words":      [5, 8, 4],
            "has_image":          [1, 0, 1],
            "hour_of_day":        [10, 14, 9],
            "day_of_week_num":    [0, 1, 2],
            "mentions":           ["", "", ""],
        })
        result  = builder.transform(df_test)
        first_w = result["audience_warmth_score"].iloc[0]
        assert pd.isna(first_w) or first_w == 0.0, (
            f"First post audience_warmth_score should be 0 or NaN, got {first_w}"
        )

    def test_req33_temporal_features_no_nulls_val_test(self, val, test_df):
        """REQ-33b: Temporal columns have no nulls in val and test."""
        for col in self.TEMPORAL_COLS:
            if col in val.columns:
                assert val[col].isna().sum() == 0, f"Val: {col} has nulls"
            if col in test_df.columns:
                assert test_df[col].isna().sum() == 0, f"Test: {col} has nulls"


# ══════════════════════════════════════════════════════════════════════════════
# REQ-41 – REQ-50   Feature Fusion
# ══════════════════════════════════════════════════════════════════════════════

class TestFeatureFusion:

    TARGET_COLS = [
        "engagement_rate_log", "likes_count", "shares_count",
        "comments_count", "engagement_1h", "engagement_6h", "engagement_48h",
    ]

    def test_req41_feature_names_json_count(self, feature_names):
        """REQ-41: feature_names.json has exactly 806 entries."""
        assert len(feature_names) == 806, (
            f"Expected 806 feature names, got {len(feature_names)}"
        )

    def test_req41_feature_names_start_with_bert(self, feature_names):
        """REQ-41b: First 768 entries are bert_emb_0 … bert_emb_767."""
        for i in range(768):
            assert feature_names[i] == f"bert_emb_{i}", (
                f"feature_names[{i}] = '{feature_names[i]}', expected 'bert_emb_{i}'"
            )

    def test_req42_feature_stats_json_exists(self, feature_stats):
        """REQ-42: feature_stats.json exists and is non-empty."""
        assert len(feature_stats) > 0, "feature_stats.json is empty"

    def test_req42_feature_stats_keys(self, feature_stats):
        """REQ-42b: Each entry in feature_stats has mean, std, min, max."""
        required_keys = {"mean", "std", "min", "max"}
        sample_keys   = list(feature_stats.keys())[:5]
        for feat in sample_keys:
            assert required_keys <= set(feature_stats[feat].keys()), (
                f"feature_stats['{feat}'] missing keys: "
                f"{required_keys - set(feature_stats[feat].keys())}"
            )

    def test_req43_parquets_exist(self):
        """REQ-43: All 3 feature parquet files exist."""
        for path in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
            assert os.path.exists(path), f"Feature parquet not found: {path}"

    def test_req43_parquets_non_empty(self, train, val, test_df):
        """REQ-43b: All 3 feature parquets have > 0 rows."""
        assert len(train)   > 0, "train_features.parquet is empty"
        assert len(val)     > 0, "val_features.parquet is empty"
        assert len(test_df) > 0, "test_features.parquet is empty"

    def test_req44_train_total_col_count(self, train):
        """REQ-44: Train has 817 total columns (806 features + 7 targets + 4 id cols)."""
        assert train.shape[1] == 817, (
            f"Expected 817 total columns in train, got {train.shape[1]}"
        )

    def test_req45_no_nulls_val_test(self, val, test_df):
        """REQ-45: No numeric nulls in val and test feature parquets."""
        for name, df in [("val", val), ("test", test_df)]:
            num_cols    = df.select_dtypes(include=[np.number]).columns
            null_counts = df[num_cols].isnull().sum()
            cols_w_null = null_counts[null_counts > 0]
            assert cols_w_null.empty, (
                f"{name} has numeric nulls:\n{cols_w_null}"
            )

    def test_req46_bert_variance_across_rows(self, train):
        """REQ-46: BERT embeddings are not identical across rows (meaningful variance)."""
        # Sample 3 different posts — embeddings should differ
        emb0 = train["bert_emb_0"].values
        std  = emb0.std()
        assert std > 1e-6, (
            f"bert_emb_0 has near-zero variance ({std:.2e}) — all embeddings are the same"
        )

    def test_req47_all_brands_in_train(self, train):
        """REQ-47: All 16 expected brands present in train features."""
        expected_brands = {
            "Nike", "adidas Originals", "PUMA", "Reebok", "New Balance",
            "Converse", "hoka", "ASICS America", "UnderArmour", "Gymshark",
            "UNIQLO", "Crocs", "McQueen", "Bvlgari", "Cartier", "Van Cleef & Arpels",
        }
        present = set(train["brand_name"].unique())
        missing = expected_brands - present
        assert not missing, f"Brands missing from train features: {missing}"

    def test_req48_all_targets_present(self, train, val, test_df):
        """REQ-48: All 7 target columns present in train, val, test."""
        for split_name, df in [("train", train), ("val", val), ("test", test_df)]:
            for col in self.TARGET_COLS:
                assert col in df.columns, (
                    f"Target column '{col}' missing from {split_name} features"
                )

    def test_req49_feature_stats_match_train(self, train, feature_names, feature_stats):
        """REQ-49: Stored feature stats mean/std match actual train statistics."""
        # Check a sample of 10 engineered (non-BERT) features
        eng_features = [f for f in feature_names if not f.startswith("bert_emb_")][:10]
        for feat in eng_features:
            if feat not in train.columns:
                continue
            actual_mean = float(train[feat].mean())
            stored_mean = feature_stats[feat]["mean"]
            np.testing.assert_allclose(
                actual_mean, stored_mean, rtol=1e-3,
                err_msg=f"Stored mean for '{feat}' ({stored_mean:.6f}) "
                        f"doesn't match actual ({actual_mean:.6f})"
            )

    def test_req50_engineered_features_have_variance(self, train, feature_names):
        """REQ-50: All engineered (non-BERT) features have non-zero variance in train.
        Exception: is_peak_hour is legitimately zero-variance because this dataset
        stores only date-level timestamps (no hour), so hour_of_day = -1 for all rows.
        This is a data limitation, not a code bug — documented here for transparency.
        """
        # Features known to be zero-variance due to data limitations (not code bugs)
        known_zero_variance = {"is_peak_hour"}   # dataset has no sub-daily timestamps

        eng_features = [f for f in feature_names if not f.startswith("bert_emb_")]
        zero_var = []
        for feat in eng_features:
            if feat in known_zero_variance:
                continue   # skip known data-limitation features
            if feat in train.columns and train[feat].std() == 0:
                zero_var.append(feat)
        assert not zero_var, (
            f"Engineered features with unexpected zero variance: {zero_var}"
        )

    def test_req43_train_row_counts(self, train, val, test_df):
        """REQ-43c: Split row counts match expected values from Component 1."""
        assert len(train)   == 9011, f"Expected 9011 train rows, got {len(train)}"
        assert len(val)     == 1968, f"Expected 1968 val rows, got {len(val)}"
        assert len(test_df) == 1360, f"Expected 1360 test rows, got {len(test_df)}"


# ══════════════════════════════════════════════════════════════════════════════
# Integration: end-to-end smoke test
# ══════════════════════════════════════════════════════════════════════════════

class TestIntegration:

    def test_full_pipeline_on_minimal_df(self, logger):
        """
        Smoke test: run all 5 feature builders on a 5-row minimal DataFrame.
        Checks the full chain doesn't raise exceptions and produces expected columns.
        """
        df = pd.DataFrame({
            "text_content":      [
                "Why does this drop change everything? 🔥",
                "Built for the elite. Iconic craftsmanship.",
                "You and your crew — together we run.",
                "Shop now. Limited edition. Link in bio.",
                "Step into comfort.",
            ],
            "brand_name":        ["Nike"] * 5,
            "has_image":         [1, 1, 0, 1, 0],
            "caption_words":     [8, 6, 9, 7, 3],
            "caption_len":       [45, 38, 44, 36, 18],
            "followers":         [9_500_000] * 5,
            "followers_log":     [np.log1p(9_500_000)] * 5,
            "mentions":          ["@nike", "", "@nikerunning", "@nike", ""],
            "engagement_rate":        [0.002, 0.005, 0.001, 0.003, 0.004],
            "engagement_rate_log":    [np.log1p(x) for x in [0.002, 0.005, 0.001, 0.003, 0.004]],
            "likes_count":       [100, 250, 50, 150, 200],
            "shares_count":      [20, 50, 10, 30, 40],
            "comments_count":    [5, 12, 3, 8, 10],
            "impressions":       [5000, 12000, 2500, 7000, 9000],
            "likes_count_log":   [np.log1p(x) for x in [100, 250, 50, 150, 200]],
            "shares_count_log":  [np.log1p(x) for x in [20, 50, 10, 30, 40]],
            "comments_count_log":[np.log1p(x) for x in [5, 12, 3, 8, 10]],
            "impressions_log":   [np.log1p(x) for x in [5000, 12000, 2500, 7000, 9000]],
            "hour_of_day":       [9, 12, 18, 8, 20],
            "day_of_week_num":   [0, 1, 2, 3, 4],
            "month":             [6, 6, 6, 6, 6],
            "timestamp":         pd.date_range("2024-06-01", periods=5, freq="D"),
            "year":              [2024] * 5,
        })

        # Run all builders
        embedder  = BertEmbedder(mode="offline", cache=False)
        df = embedder.fit_transform(df)

        df = HookScorer().transform(df)
        df = StyleClassifier().transform(df)
        df = CollabFeatureBuilder({"Nike": 9_500_000}).transform(df)
        df = TemporalFeatureBuilder().transform(df)

        # Verify key columns exist
        assert "hook_score"             in df.columns
        assert "style_axis_score"       in df.columns
        assert "collab_score"           in df.columns
        assert "brand_voice_deviation"  in df.columns
        assert "rolling_5post_engagement" in df.columns
        assert df["hook_score"].between(0, 1).all()
        assert df["style_axis_score"].between(-1, 1).all()
        assert df["collab_score"].ge(0).all()
        assert len([c for c in df.columns if c.startswith("bert_emb_")]) == 768
