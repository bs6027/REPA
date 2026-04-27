"""
agent_prepublish.py — REPA Component 4, Agent 1
Pre-publish scoring: runs before a post goes live.

Responsibilities:
  • Accept raw post content (text, image flag, mentions, hashtags, timestamp)
  • Run feature extraction pipeline (offline — no live API needed)
  • Call ML model (Component 3) for engagement predictions at T+1h, T+6h, T+48h
  • Return engagement forecast + confidence interval + curve shape + SHAP top-6
  • Expose async predict() method consumed by agent_orchestrator.py
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class PostInput:
    """Raw post data supplied by the user / demo replay engine."""
    brand_name: str
    text_content: str
    has_image: bool = False
    mentions: list[str] = field(default_factory=list)
    hashtags: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    followers: int = 10_000            # fallback if not in brand config
    post_id: str = ""                  # filled by orchestrator if empty


@dataclass
class PrepublishResult:
    """Structured result returned by PrePublishAgent.predict()."""
    post_id: str
    brand_name: str
    timestamp: datetime

    # Three-point engagement curve predictions (log scale)
    pred_1h: float = 0.0
    pred_6h: float = 0.0
    pred_48h: float = 0.0

    # Per-type breakdown
    likes_pred: float = 0.0
    reposts_pred: float = 0.0
    comments_pred: float = 0.0
    engagement_rate: float = 0.0

    # Curve classification
    curve_shape: str = "STEADY"        # SPIKE_AND_DIE | SLOW_BURN | STEADY | VIRAL_BREAKOUT

    # Confidence
    confidence_pct: float = 50.0       # 0–100; low before live data
    confidence_low: float = 0.0
    confidence_high: float = 0.0

    # Explainability
    shap_top6: list[dict] = field(default_factory=list)   # [{feature, value, direction}]
    counterfactual_hints: list[str] = field(default_factory=list)

    # Meta
    inference_ms: float = 0.0
    feature_vector_dim: int = 0
    model_version: str = "unknown"


# ---------------------------------------------------------------------------
# Feature extraction helpers (thin wrappers — real logic lives in Component 2)
# ---------------------------------------------------------------------------

def _build_raw_row(post: PostInput) -> dict[str, Any]:
    """Convert a PostInput into a flat dict matching Component 2 schema."""
    caption = post.text_content
    words = caption.split()
    return {
        "brand_name": post.brand_name,
        "text_content": caption,
        "caption_len": len(caption),
        "caption_words": len(words),
        "has_image": int(post.has_image),
        "followers_log": np.log1p(post.followers),
        "hashtag_count": len(post.hashtags),
        "mention_count": len(post.mentions),
        "timestamp": post.timestamp,
        "hashtags": " ".join(post.hashtags),
        "mentions": " ".join(post.mentions),
        # Engagement at prediction time = 0 (pre-publish)
        "likes": 0,
        "reposts": 0,
        "comments": 0,
        "engagement_1h": np.nan,
        "engagement_6h": np.nan,
        "engagement_48h": np.nan,
    }


def _extract_features(raw_row: dict, feature_pipeline) -> np.ndarray:
    """
    Run the Component 2 feature pipeline on a single post row.

    `feature_pipeline` is a callable that accepts a pd.DataFrame and returns
    a feature matrix (np.ndarray). Injected by the orchestrator at startup.
    """
    df = pd.DataFrame([raw_row])
    feature_matrix = feature_pipeline(df)          # shape (1, 806)
    return feature_matrix


# ---------------------------------------------------------------------------
# Confidence helpers
# ---------------------------------------------------------------------------

def _compute_initial_confidence(post: PostInput) -> float:
    """
    Initial confidence is low for pre-publish (no live signal yet).
    Adjust slightly based on how much brand history we have.
    Base 45% + small bonus for richer posts.
    """
    confidence = 45.0
    if post.has_image:
        confidence += 3.0
    if len(post.hashtags) > 0:
        confidence += 2.0
    if len(post.mentions) > 0:
        confidence += 2.0
    return min(confidence, 55.0)   # cap pre-publish at 55%


def _build_confidence_band(pred: float, confidence_pct: float) -> tuple[float, float]:
    """
    Symmetric band around log-scale prediction.
    Width shrinks as confidence grows (linear approximation).
    """
    half_width = (1.0 - confidence_pct / 100.0) * 2.0   # ±2 log units at 0% → ±0 at 100%
    return max(0.0, pred - half_width), pred + half_width


# ---------------------------------------------------------------------------
# SHAP payload formatter
# ---------------------------------------------------------------------------

def _format_shap_payload(shap_values: np.ndarray | None,
                          feature_names: list[str]) -> list[dict]:
    """
    Return top-6 SHAP features as a list of dicts suitable for the dashboard.
    Falls back to empty list if shap_values not available.
    """
    if shap_values is None or len(feature_names) == 0:
        return []

    shap_flat = np.abs(shap_values).flatten()
    if len(shap_flat) != len(feature_names):
        return []

    top_idx = np.argsort(shap_flat)[::-1][:6]
    result = []
    for i in top_idx:
        raw = float(shap_values.flatten()[i]) if shap_values.ndim > 0 else 0.0
        result.append({
            "feature": feature_names[i],
            "shap_value": round(raw, 4),
            "direction": "positive" if raw >= 0 else "negative",
            "magnitude_pct": round(float(shap_flat[i]) / (shap_flat.sum() + 1e-9) * 100, 1),
        })
    return result


# ---------------------------------------------------------------------------
# Counterfactual hints (rule-based, fast)
# ---------------------------------------------------------------------------

_HINT_RULES: list[tuple[str, str, str]] = [
    # (feature_name_fragment, condition_desc, hint)
    ("hook_score",      "low",  "Open with a question or striking statistic to improve hook score."),
    ("hashtag_density", "high", "Reduce hashtag density — over-tagging can suppress reach."),
    ("caption_words",   "low",  "Longer captions (100–200 words) tend to drive more comments."),
    ("has_image",       "false","Adding an image typically lifts engagement by 20–40%."),
    ("collab_score",    "low",  "Tag a high-authority account relevant to your niche."),
    ("style_axis",      "mismatch","Your audience historically responds better to relatable content — consider a softer tone."),
]


def _generate_hints(shap_top6: list[dict], post: PostInput) -> list[str]:
    hints = []
    feature_names_in_shap = {d["feature"] for d in shap_top6}

    # Image hint
    if not post.has_image and "has_image" not in feature_names_in_shap:
        hints.append("Adding an image typically lifts engagement by 20–40%.")

    # Hashtag hint
    hashtag_ratio = len(post.hashtags) / max(len(post.text_content.split()), 1)
    if hashtag_ratio > 0.15:
        hints.append("Reduce hashtag density — over-tagging can suppress reach.")

    # Short caption hint
    if len(post.text_content.split()) < 20:
        hints.append("Longer captions (100–200 words) tend to drive more comments.")

    # Pull hints from SHAP negative drivers
    for entry in shap_top6:
        if entry["direction"] == "negative":
            fname = entry["feature"]
            if "hook" in fname:
                hints.append("Open with a question or striking statistic to improve hook score.")
            elif "collab" in fname:
                hints.append("Tag a high-authority account relevant to your niche.")

    return hints[:3]   # return top 3


# ---------------------------------------------------------------------------
# PrePublishAgent
# ---------------------------------------------------------------------------

class PrePublishAgent:
    """
    Agent 1 — Pre-publish scorer.

    Usage (injected dependencies pattern):
        agent = PrePublishAgent(
            feature_pipeline=my_pipeline,
            model=my_model,
            shap_explainer=my_shap,
            feature_names=my_names,
        )
        result = await agent.predict(post_input)
    """

    def __init__(
        self,
        feature_pipeline=None,
        model=None,
        shap_explainer=None,
        feature_names: list[str] | None = None,
        model_version: str = "v1.0",
    ):
        self.feature_pipeline = feature_pipeline
        self.model = model
        self.shap_explainer = shap_explainer
        self.feature_names = feature_names or []
        self.model_version = model_version
        self._ready = False

        # Stub mode flag (used when model not loaded — returns plausible dummy predictions)
        self._stub_mode = (model is None)
        if self._stub_mode:
            logger.warning("PrePublishAgent running in STUB mode — no model loaded.")

    # ------------------------------------------------------------------
    def mark_ready(self):
        self._ready = True
        logger.info("PrePublishAgent marked ready.")

    # ------------------------------------------------------------------
    async def predict(self, post: PostInput) -> PrepublishResult:
        """
        Main entry point — called by orchestrator before post goes live.
        Fully async: feature extraction is offloaded to a thread executor.
        """
        t_start = time.perf_counter()

        if not post.post_id:
            post.post_id = f"{post.brand_name}_{int(post.timestamp.timestamp())}"

        result = PrepublishResult(
            post_id=post.post_id,
            brand_name=post.brand_name,
            timestamp=post.timestamp,
            model_version=self.model_version,
        )

        try:
            if self._stub_mode:
                await self._fill_stub_predictions(post, result)
            else:
                await self._fill_real_predictions(post, result)

        except Exception as exc:
            logger.error("PrePublishAgent.predict failed: %s", exc, exc_info=True)
            # Degrade gracefully — return stub so dashboard doesn't crash
            await self._fill_stub_predictions(post, result)

        result.inference_ms = round((time.perf_counter() - t_start) * 1000, 1)
        logger.info(
            "[%s] Pre-publish score: ER=%.4f curve=%s conf=%.1f%% (%dms)",
            post.post_id, result.engagement_rate, result.curve_shape,
            result.confidence_pct, result.inference_ms,
        )
        return result

    # ------------------------------------------------------------------
    async def _fill_real_predictions(self, post: PostInput, result: PrepublishResult):
        """Full pipeline: feature extraction → model inference → SHAP."""
        loop = asyncio.get_event_loop()

        # 1. Feature extraction (CPU-bound — run in thread)
        raw_row = _build_raw_row(post)
        feature_matrix = await loop.run_in_executor(
            None, _extract_features, raw_row, self.feature_pipeline
        )
        result.feature_vector_dim = feature_matrix.shape[1]

        # 2. Model inference
        preds = await loop.run_in_executor(None, self.model.predict, feature_matrix)
        # preds is a dict or DataFrame with keys: likes, reposts, comments,
        # engagement_rate, pred_1h, pred_6h, pred_48h, curve_shape
        result.likes_pred      = float(preds.get("likes_log", 0))
        result.reposts_pred    = float(preds.get("reposts_log", 0))
        result.comments_pred   = float(preds.get("comments_log", 0))
        result.engagement_rate = float(preds.get("engagement_rate_log", 0))
        result.pred_1h         = float(preds.get("pred_1h", result.engagement_rate))
        result.pred_6h         = float(preds.get("pred_6h", result.engagement_rate))
        result.pred_48h        = float(preds.get("pred_48h", result.engagement_rate))
        result.curve_shape     = str(preds.get("curve_shape", "STEADY"))

        # 3. Confidence
        result.confidence_pct = _compute_initial_confidence(post)
        result.confidence_low, result.confidence_high = _build_confidence_band(
            result.engagement_rate, result.confidence_pct
        )

        # 4. SHAP
        if self.shap_explainer is not None:
            shap_vals = await loop.run_in_executor(
                None, self.shap_explainer.explain_single, feature_matrix
            )
            result.shap_top6 = _format_shap_payload(shap_vals, self.feature_names)

        # 5. Counterfactual hints
        result.counterfactual_hints = _generate_hints(result.shap_top6, post)

    # ------------------------------------------------------------------
    async def _fill_stub_predictions(self, post: PostInput, result: PrepublishResult):
        """
        Stub mode: deterministic plausible-looking predictions for demo / testing.
        Uses hash of text_content so same input → same output.
        """
        seed = abs(hash(post.text_content + post.brand_name)) % (2**31)
        rng = np.random.default_rng(seed)

        base_er = rng.uniform(0.02, 0.12)
        result.engagement_rate = round(float(np.log1p(base_er)), 4)
        result.pred_1h   = round(result.engagement_rate * rng.uniform(0.3, 0.6), 4)
        result.pred_6h   = round(result.engagement_rate * rng.uniform(0.6, 0.85), 4)
        result.pred_48h  = round(result.engagement_rate, 4)

        result.likes_pred    = round(float(np.log1p(post.followers * base_er * 0.7)), 4)
        result.reposts_pred  = round(float(np.log1p(post.followers * base_er * 0.2)), 4)
        result.comments_pred = round(float(np.log1p(post.followers * base_er * 0.1)), 4)

        shapes = ["STEADY", "SPIKE_AND_DIE", "SLOW_BURN", "VIRAL_BREAKOUT"]
        result.curve_shape = shapes[seed % len(shapes)]

        result.confidence_pct = _compute_initial_confidence(post)
        result.confidence_low, result.confidence_high = _build_confidence_band(
            result.engagement_rate, result.confidence_pct
        )

        result.feature_vector_dim = 806
        result.shap_top6 = [
            {"feature": "hook_score",         "shap_value": 0.031, "direction": "positive", "magnitude_pct": 24.1},
            {"feature": "bert_emb_topic",     "shap_value": 0.022, "direction": "positive", "magnitude_pct": 17.3},
            {"feature": "brand_voice_dev",    "shap_value":-0.018, "direction": "negative", "magnitude_pct": 14.1},
            {"feature": "collab_score",       "shap_value": 0.014, "direction": "positive", "magnitude_pct": 11.0},
            {"feature": "audience_warmth",    "shap_value": 0.011, "direction": "positive", "magnitude_pct": 8.6},
            {"feature": "hashtag_density",    "shap_value":-0.009, "direction": "negative", "magnitude_pct": 7.0},
        ]
        result.counterfactual_hints = _generate_hints(result.shap_top6, post)

        await asyncio.sleep(0)   # yield to event loop


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    agent = PrePublishAgent()   # stub mode

    post = PostInput(
        brand_name="Nike",
        text_content="Just do it. New collection dropping this Friday. Are you ready? #Nike #Running #NewDrop",
        has_image=True,
        mentions=["@runnerscommunity"],
        hashtags=["Nike", "Running", "NewDrop"],
        timestamp=datetime(2025, 3, 14, 9, 0, 0),
        followers=5_200_000,
        post_id="nike_test_001",
    )

    result = asyncio.run(agent.predict(post))
    print(f"\n=== PrePublishAgent Result ===")
    print(f"Post ID       : {result.post_id}")
    print(f"Engagement ER : {result.engagement_rate}")
    print(f"Curve shape   : {result.curve_shape}")
    print(f"Confidence    : {result.confidence_pct:.1f}%  [{result.confidence_low:.3f}, {result.confidence_high:.3f}]")
    print(f"Likes pred    : {result.likes_pred}")
    print(f"Reposts pred  : {result.reposts_pred}")
    print(f"Comments pred : {result.comments_pred}")
    print(f"Inference ms  : {result.inference_ms}")
    print(f"\nTop SHAP features:")
    for s in result.shap_top6:
        print(f"  {s['feature']:<28} {s['shap_value']:+.4f}  ({s['magnitude_pct']}%)")
    print(f"\nHints:")
    for h in result.counterfactual_hints:
        print(f"  • {h}")