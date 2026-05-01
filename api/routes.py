"""
routes.py  — REPA Component 5
All REST endpoints.

Endpoint map
------------
GET  /health
GET  /brands                        — known brands from cache

POST /predict                       — single-post engagement prediction
POST /predict-batch                 — batch prediction (up to 100 posts)
POST /counterfactual                — "what-if" Panel 6

GET  /predictions                   — paginated prediction history
GET  /predictions/{post_id}         — latest prediction for a post

GET  /model/metrics                 — Component 3 eval results (RMSE, R², curve acc)
GET  /model/feature-importance      — global SHAP feature ranking

GET  /agent/status                  — live agent state + Bayesian weights
GET  /alerts                        — paginated alert history

POST /replay/start
POST /replay/pause
POST /replay/resume
POST /replay/stop
GET  /replay/state

GET  /connections                   — active WebSocket clients (admin)
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import time
from datetime import datetime, timezone
from math import ceil
from typing import Any, Dict, List, Optional

import numpy as np

from fastapi import APIRouter, HTTPException, Query, status

import cache as _cache
import db as _db
from replay_engine import DATASET2_BRANDS, _stub_predict, _stub_shap, engine as replay_engine
from schemas import (
    AgentInfo, AgentName, AgentStatus,
    AlertType,
    BatchPredictResponse,
    CounterfactualRequest, CounterfactualResponse, CounterfactualSuggestion,
    CurveShape,
    EngagementPrediction,
    FeatureImportanceItem,
    HealthResponse,
    ModelMetrics,
    PaginatedResponse,
    PostIn, PostOut,
    ReplayConfig, ReplayState,
    SHAPExplanation,
    SHAPFeature,
    WSSChannel, WSMessage,
)
from websocket_handler import manager as ws_manager

logger = logging.getLogger(__name__)
router = APIRouter()

VERSION = "1.0.0"
_start_time: float = time.time()
_rng = random.Random(99)   # for stub predictions in routes

# Cached model metrics (loaded at startup by main.py)
_model_metrics: Optional[ModelMetrics] = None
_feature_importance: Optional[List[FeatureImportanceItem]] = None
_component3_model: Any = None
_curve_classifier: Any = None
_shap_explainer: Any = None
_feature_names: Optional[List[str]] = None
_feature_defaults: Dict[str, Dict[str, float]] = {}


def set_start_time(t: float) -> None:
    global _start_time
    _start_time = t


def set_model_metrics(m: ModelMetrics) -> None:
    global _model_metrics
    _model_metrics = m


def set_feature_importance(items: List[FeatureImportanceItem]) -> None:
    global _feature_importance
    _feature_importance = items


def set_component3_runtime(
    model: Any,
    feature_names: Optional[List[str]],
    feature_defaults: Optional[Dict[str, Dict[str, float]]],
    curve_classifier: Any = None,
    shap_explainer: Any = None,
) -> None:
    """Inject loaded Component 3 runtime objects from main startup."""
    global _component3_model, _feature_names, _feature_defaults, _curve_classifier, _shap_explainer
    _component3_model = model
    _feature_names = feature_names
    _feature_defaults = feature_defaults or {}
    _curve_classifier = curve_classifier
    _shap_explainer = shap_explainer


def _stat(feature: str, key: str, fallback: float = 0.0) -> float:
    return float(_feature_defaults.get(feature, {}).get(key, fallback))


# ---------------------------------------------------------------------------
# FIX 1 + FIX 2: Safe timestamp coercion helper (used everywhere ts is needed)
# ---------------------------------------------------------------------------

def _safe_ts(raw) -> datetime:
    """
    Coerce any timestamp value to a timezone-aware datetime.
    Handles: datetime objects, ISO 8601 strings (with/without Z), None.
    """
    if raw is None:
        return datetime.now(timezone.utc)
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            pass
    return datetime.now(timezone.utc)


def _build_feature_vector(post: PostIn) -> tuple[np.ndarray, Dict[str, float]]:
    if not _feature_names:
        raise RuntimeError("Component 3 feature names are not loaded.")

    # Start from training means for all features; override what is available online.
    values: Dict[str, float] = {
        f: _stat(f, "mean", 0.0)
        for f in _feature_names
    }

    text = post.text_content or ""
    words = [w for w in text.split() if w]
    caption_words = float(len(words))
    caption_len = float(len(text))
    hashtags = post.hashtags or []
    mentions = post.mentions or []

    # FIX 2: safe followers — guards against None, 0, or float input
    followers = float(max(int(post.followers_count or 1), 1))
    followers_log = float(math.log1p(followers))

    # FIX 1: coerce timestamp from any input type (string ISO, datetime, None)
    ts = _safe_ts(post.timestamp)

    opening_word = words[0].lower() if words else ""
    question_starters = {"why", "how", "what", "when", "who"}
    opening_word_type = 1.0 if opening_word in question_starters else 0.5
    pattern_interrupt = min(1.0, text.count("!") * 0.2 + text.count("?") * 0.2)
    curiosity_gap = 1.0 if "?" in text else 0.2
    sentence_rhythm = min(1.0, caption_words / 40.0)
    visual_salience = 0.8 if post.has_image else 0.3

    inclusivity_tokens = {"you", "your", "we", "our", "us"}
    inclusivity_hits = sum(1 for w in words if w.lower().strip(".,!?") in inclusivity_tokens)
    inclusivity_score = min(1.0, inclusivity_hits / max(1.0, caption_words))

    narrative_tokens = {"story", "journey", "today", "learned", "because", "when"}
    narrative_hits = sum(1 for w in words if w.lower().strip(".,!?") in narrative_tokens)
    narrative_score = min(1.0, narrative_hits / max(1.0, caption_words / 6.0))

    numeric_chars = sum(ch.isdigit() for ch in text)
    specificity_score = min(1.0, (numeric_chars + text.count("%")) / 6.0)
    style_axis_score = float(post.style_composite_score if post.style_composite_score is not None else _stat("style_axis_score", "mean", 0.0))
    style_composite = float(post.style_composite_score if post.style_composite_score is not None else _stat("style_composite_score", "mean", 0.0))

    mention_authority = min(1.0, len(mentions) / 3.0)
    niche_alignment = 0.6 if mentions else 0.3
    collab_recency_decay = 1.0 if mentions else 0.2
    cascade_potential = min(1.0, mention_authority * niche_alignment)
    collab_score = float(
        post.collab_score
        if post.collab_score is not None
        else (mention_authority * niche_alignment * collab_recency_decay)
    )

    velocity_tokens = {
        "launch", "breaking", "just", "new", "today", "drop", "live", "trend", "viral"
    }
    velocity_hits = sum(1 for w in words if w.lower().strip(".,!?") in velocity_tokens)
    content_velocity_signal = min(1.0, velocity_hits / max(1.0, caption_words / 4.0))
    hashtag_density = min(1.0, len(hashtags) / max(1.0, caption_words))

    values.update(
        {
            "opening_word_type": opening_word_type,
            "visual_salience": visual_salience,
            "pattern_interrupt": pattern_interrupt,
            "sentence_rhythm": sentence_rhythm,
            "curiosity_gap": curiosity_gap,
            "hook_score": float(post.hook_score if post.hook_score is not None else _stat("hook_score", "mean", 0.5)),
            "style_axis_score": style_axis_score,
            "narrative_score": narrative_score,
            "inclusivity_score": inclusivity_score,
            "specificity_score": specificity_score,
            "style_composite_score": style_composite,
            "mention_authority_score": mention_authority,
            "niche_alignment_score": niche_alignment,
            "collab_recency_decay": collab_recency_decay,
            "cascade_potential": cascade_potential,
            "collab_score": collab_score,
            "content_velocity_signal": content_velocity_signal,
            "hashtag_density": hashtag_density,
            "followers_log": followers_log,
            "caption_words": caption_words,
            "caption_len": caption_len,
            "has_image": float(int(post.has_image)),
            "hour_of_day": float(ts.hour),
            "day_of_week_num": float(ts.weekday()),
            "month": float(ts.month),
            "is_peak_hour": 1.0 if ts.hour in {11, 12, 18, 19, 20, 21} else 0.0,
            "is_peak_day": 1.0 if ts.weekday() in {1, 2, 3, 4} else 0.0,
            "is_weekend": 1.0 if ts.weekday() >= 5 else 0.0,
        }
    )

    x = np.array([[float(values.get(f, 0.0)) for f in _feature_names]], dtype=np.float64)
    return x, values


def _map_curve_shape(shape: Any) -> CurveShape:
    raw = str(getattr(shape, "value", shape)).strip().upper()
    if raw in {"SPIKE_AND_DIE", "CURVESHAPE.SPIKE_AND_DIE", "SPIKE_AND_DIE"}:
        return CurveShape.SPIKE_AND_DIE
    if raw in {"SLOW_BURN", "CURVESHAPE.SLOW_BURN"}:
        return CurveShape.SLOW_BURN
    if raw in {"VIRAL_BREAKOUT", "CURVESHAPE.VIRAL_BREAKOUT"}:
        return CurveShape.VIRAL_BREAKOUT
    if raw in {"STEADY", "CURVESHAPE.STEADY"}:
        return CurveShape.STEADY
    if raw == "SPIKE_AND_DIE":
        return CurveShape.SPIKE_AND_DIE
    return CurveShape.UNKNOWN


def _build_online_explanation(
    pred: EngagementPrediction,
    post: PostIn,
    feature_values: Dict[str, float],
) -> SHAPExplanation:
    # Deterministic contribution proxy using z-scored deviation from training means.
    ranked_features = [
        "hook_score",
        "style_composite_score",
        "collab_score",
        "content_velocity_signal",
        "hashtag_density",
        "followers_log",
        "caption_words",
        "has_image",
        "narrative_score",
    ]

    contrib_rows = []
    for feat in ranked_features:
        val = float(feature_values.get(feat, _stat(feat, "mean", 0.0)))
        mean = _stat(feat, "mean", 0.0)
        std = max(_stat(feat, "std", 1.0), 1e-6)
        z = (val - mean) / std
        contribution = float(np.clip(z * 0.04, -0.35, 0.35))
        contrib_rows.append((feat, val, contribution))

    contrib_rows.sort(key=lambda row: abs(row[2]), reverse=True)
    top = contrib_rows[:6]
    total_abs = sum(abs(c) for _, _, c in top) or 1e-9

    top_features = [
        SHAPFeature(
            rank=i + 1,
            feature_name=feat,
            contribution=round(contrib, 4),
            contribution_pct=round(abs(contrib) / total_abs * 100.0, 1),
            direction="positive" if contrib >= 0 else "negative",
            current_value=round(val, 4),
            readable_label=feat.replace("_", " ").title(),
        )
        for i, (feat, val, contrib) in enumerate(top)
    ]

    return SHAPExplanation(
        post_id=pred.post_id,
        brand_name=post.brand_name,
        predicted_at=pred.predicted_at,
        engagement_rate_log=pred.engagement_rate_log,
        top_features=top_features,
        base_value=0.0,
    )


def _build_true_shap_explanation(
    pred: EngagementPrediction,
    post: PostIn,
    x: np.ndarray,
    predictions_raw: Dict[str, float],
) -> SHAPExplanation:
    if _shap_explainer is None:
        raise RuntimeError("SHAP explainer runtime not available")

    exp = _shap_explainer.explain_one(x[0], predictions_raw, top_k=6)

    aggregate: Dict[str, Dict[str, float]] = {}
    base_values: List[float] = []
    for target_exp in exp.values():
        base_values.append(float(target_exp.base_value))
        for fc in target_exp.top_features:
            slot = aggregate.setdefault(fc.feature, {"sum": 0.0, "sum_abs": 0.0, "count": 0.0})
            slot["sum"] += float(fc.shap_value)
            slot["sum_abs"] += abs(float(fc.shap_value))
            slot["count"] += 1.0

    if not aggregate:
        raise RuntimeError("No SHAP contributions produced for this sample")

    rows = []
    for feat, stats in aggregate.items():
        mean_val = stats["sum"] / max(stats["count"], 1.0)
        rows.append((feat, mean_val, stats["sum_abs"]))
    rows.sort(key=lambda r: r[2], reverse=True)
    top_rows = rows[:6]
    total_abs = sum(r[2] for r in top_rows) or 1e-9

    top_features = [
        SHAPFeature(
            rank=i + 1,
            feature_name=feat,
            contribution=round(float(mean_contrib), 4),
            contribution_pct=round(float(abs_sum) / total_abs * 100.0, 1),
            direction="positive" if mean_contrib >= 0 else "negative",
            current_value=round(float(x[0][_feature_names.index(feat)]), 4) if _feature_names and feat in _feature_names else None,
            readable_label=feat.replace("_", " ").title(),
        )
        for i, (feat, mean_contrib, abs_sum) in enumerate(top_rows)
    ]

    return SHAPExplanation(
        post_id=pred.post_id,
        brand_name=post.brand_name,
        predicted_at=pred.predicted_at,
        engagement_rate_log=pred.engagement_rate_log,
        top_features=top_features,
        base_value=float(np.mean(base_values)) if base_values else 0.0,
    )


def _predict_with_component3(post: PostIn) -> tuple[EngagementPrediction, SHAPExplanation]:
    if _component3_model is None:
        raise RuntimeError("Component 3 model is not available")

    x, feature_values = _build_feature_vector(post)

    # FIX 3: safe followers in Component 3 path
    followers = np.array([max(int(post.followers_count or 1), 1)], dtype=np.float64)
    out = _component3_model.predict(x, followers=followers).iloc[0]

    likes = float(max(out.get("likes", 0.0), 0.0))
    reposts = float(max(out.get("reposts", 0.0), 0.0))
    comments = float(max(out.get("comments", 0.0), 0.0))
    total = float(max(out.get("total_interactions", likes + reposts + comments), 0.0))

    t1h_raw = max(total * 0.20, 0.0)
    t6h_raw = max(total * 0.55, 0.0)
    t48h_raw = max(total, 0.0)

    curve_shape = CurveShape.STEADY
    curve_adj_pct = 0.0
    confidence = 0.65
    adjusted_t48 = t48h_raw

    if _curve_classifier is not None:
        cp = _curve_classifier.predict_one(t1h_raw, t6h_raw, t48h_raw)
        curve_shape = _map_curve_shape(cp.shape)
        adjusted_t48 = float(max(cp.adjusted_48h_total, 0.0))
        curve_adj_pct = (adjusted_t48 / max(t48h_raw, 1e-9) - 1.0) * 100.0
        confidence = float(np.clip(cp.shape_confidence if cp.shape_confidence else 0.65, 0.35, 0.95))

    rate_1h = t1h_raw / followers[0]
    rate_6h = t6h_raw / followers[0]
    rate_48h = adjusted_t48 / followers[0]

    engagement_rate_log = float(math.log1p(max(rate_48h, 0.0)))
    band = max(0.02, (1.0 - confidence) * max(engagement_rate_log, 0.02) * 0.7)

    pred = EngagementPrediction(
        brand_name=post.brand_name,
        likes_log=float(math.log1p(likes)),
        reposts_log=float(math.log1p(reposts)),
        comments_log=float(math.log1p(comments)),
        engagement_rate_log=engagement_rate_log,
        engagement_1h=float(math.log1p(max(rate_1h, 0.0))),
        engagement_6h=float(math.log1p(max(rate_6h, 0.0))),
        engagement_30d=engagement_rate_log,
        curve_shape=curve_shape,
        curve_adjustment_pct=float(round(curve_adj_pct, 2)),
        confidence=float(round(confidence, 3)),
        confidence_low=float(max(0.0, engagement_rate_log - band)),
        confidence_high=float(engagement_rate_log + band),
        predicted_at=datetime.now(timezone.utc),
    )

    predictions_raw = {
        "likes": likes,
        "reposts": reposts,
        "comments": comments,
    }
    try:
        shap = _build_true_shap_explanation(pred, post, x, predictions_raw)
    except Exception as exc:
        logger.warning("Falling back to proxy explanation for brand=%s: %s", post.brand_name, exc)
        shap = _build_online_explanation(pred, post, feature_values)
    return pred, shap


def predict_post_runtime_or_stub(
    post: PostIn,
    rng: random.Random,
    use_replay_rng: bool = False,
) -> tuple[EngagementPrediction, SHAPExplanation]:
    """Shared inference path used by both /predict and replay.

    Preference order:
      1) Real Component 3 model + curve + true SHAP (when runtime is loaded)
      2) Stub predictor + stub SHAP fallback

    Args:
        use_replay_rng: When True (replay engine), use the engine's stateful
            rng directly so successive ticks produce varied scores.
            When False (direct /predict), a content-hash seed makes the same
            post text always produce the same score (needed for A/B fairness).
    """
    if _component3_model is not None and _feature_names:
        try:
            return _predict_with_component3(post)
        except Exception as exc:
            logger.warning("Falling back to stub prediction for brand=%s: %s", post.brand_name, exc)

    if use_replay_rng:
        # Replay path — use the engine's stateful RNG so each tick is different
        pred = _stub_predict(post, rng)
        return pred, _stub_shap(pred, post, rng)

    # FIX 5: safe timestamp coercion in stub seed path
    ts = _safe_ts(post.timestamp)
    ts_bucket = (ts.hour * 60 + ts.minute) // 30
    full_hash = hashlib.md5(
        f"{post.text_content[:80]}:{post.brand_name}:{post.followers_count}"
        f":{round(post.hook_score or 0.5, 2)}:{post.has_image}:{ts_bucket}".encode()
    ).hexdigest()
    local_seed = int(full_hash[:8], 16)
    local_rng = random.Random(local_seed)

    pred = _stub_predict(post, local_rng)
    return pred, _stub_shap(pred, post, local_rng)


# ---------------------------------------------------------------------------
# Shared prediction helper
# ---------------------------------------------------------------------------


async def _run_prediction(post: PostIn) -> tuple[PostOut, EngagementPrediction, SHAPExplanation]:
    """
    Full prediction pipeline for one post:
    1. Persist post to DB
    2. Run model (stub until Component 3 is wired in)
    3. Compute SHAP
    4. Cache results
    5. Broadcast over WebSocket
    6. Log agent decision
    """
    post_out = await _db.insert_post(post)
    pred, shap = predict_post_runtime_or_stub(post, _rng)

    pred.post_id = post_out.id
    shap.post_id = post_out.id

    await _db.insert_prediction(post_out.id, pred, shap)
    try:
        await _cache.set_latest_prediction(pred)
        await _cache.cache_prediction(post_out.id, pred)
        await _cache.cache_shap(post_out.id, shap)
    except Exception as exc:
        logger.warning("Cache unavailable during prediction persist for post_id=%s: %s", post_out.id, exc)

    await ws_manager.broadcast_prediction(pred.model_dump())
    await ws_manager.broadcast_shap(shap.model_dump())

    await _db.log_agent_decision(
        agent_name="pre_publish",
        brand_name=post.brand_name,
        alpha=1.0, beta=0.0, gamma=0.0,
        signal="pre-publish prediction",
        post_id=post_out.id,
    )

    return post_out, pred, shap


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    redis_ok = await _cache.redis_ping()
    db_ok    = await _db.db_ping()
    return HealthResponse(
        status="ok" if (redis_ok and db_ok) else "degraded",
        version=VERSION,
        redis_ok=redis_ok,
        db_ok=db_ok,
        model_loaded=_model_metrics is not None,
        uptime_seconds=round(time.time() - _start_time, 2),
    )


# ---------------------------------------------------------------------------
# Brands
# ---------------------------------------------------------------------------


@router.get("/brands", tags=["brands"])
async def list_brands():
    """Return all brand names seen in predictions (from Redis cache)."""
    try:
        latest = await _cache.get_all_latest_predictions()
    except Exception as exc:
        logger.warning("Could not read brand cache (falling back to dataset brands): %s", exc)
        latest = {}
    known  = sorted(latest.keys()) if latest else sorted(DATASET2_BRANDS)
    return {"brands": known, "count": len(known)}


# ---------------------------------------------------------------------------
# Scrape Post Metadata
# ---------------------------------------------------------------------------

import os as os
import re
import urllib.request
import urllib.parse
import json as _json

from pydantic import BaseModel as _BaseModel


class ScrapeRequest(_BaseModel):
    url: str


class ScrapeResponse(_BaseModel):
    platform: str = ""
    caption: str = ""
    brand: str = ""
    handle: str = ""
    followers: int = 0
    likes: int = 0
    reposts: int = 0
    comments: int = 0
    has_media: bool = False
    media_url: str = ""
    profile_image: str = ""
    error: str = ""


# Runtime Gemini API key storage
_gemini_api_key: Optional[str] = os.environ.get("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))


class GeminiKeyRequest(_BaseModel):
    api_key: str


@router.get("/config/gemini-key", tags=["config"])
async def get_gemini_key_status():
    """Check if Gemini API key is configured."""
    return {"configured": bool(_gemini_api_key), "key_preview": _gemini_api_key[:8] + "…" if _gemini_api_key else ""}


@router.post("/config/gemini-key", tags=["config"])
async def set_gemini_key(req: GeminiKeyRequest):
    """Set the Gemini API key at runtime."""
    global _gemini_api_key
    _gemini_api_key = req.api_key.strip()
    return {"configured": bool(_gemini_api_key), "message": "Gemini API key updated"}


class ImageScrapeRequest(_BaseModel):
    image_base64: str  # base64-encoded image data (with or without data: prefix)


# ---------------------------------------------------------------------------
# Gemini call helper with retry + model fallback
# ---------------------------------------------------------------------------
_GEMINI_MODEL_CHAIN = ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-flash-8b"]


def _call_gemini(prompt: str, *, image=None, max_retries: int = 2):
    """
    Call Gemini with automatic retry on 429 errors and model fallback.
    Tries each model in _GEMINI_MODEL_CHAIN before giving up.
    """
    import google.generativeai as genai
    import time as _time

    genai.configure(api_key=_gemini_api_key)

    last_error = None
    for model_name in _GEMINI_MODEL_CHAIN:
        model = genai.GenerativeModel(model_name)
        for attempt in range(max_retries + 1):
            try:
                content = [prompt, image] if image else prompt
                response = model.generate_content(content)
                logger.info(f"Gemini call succeeded with model={model_name} (attempt {attempt + 1})")
                return response
            except Exception as e:
                last_error = e
                err_str = str(e)
                is_rate_limit = "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower()
                if is_rate_limit and attempt < max_retries:
                    wait = 2 ** (attempt + 1)  # 2s, 4s
                    logger.info(f"Rate limited on {model_name} (attempt {attempt + 1}), retrying in {wait}s...")
                    _time.sleep(wait)
                elif is_rate_limit:
                    logger.warning(f"Model {model_name} quota exhausted, trying next model...")
                    break  # move to next model
                else:
                    raise  # non-rate-limit error, raise immediately

    raise last_error  # all models exhausted


@router.post("/scrape/image", tags=["scrape"])
async def scrape_image(req: ImageScrapeRequest):
    """
    Analyze a screenshot of a social media post using Gemini Vision.
    Extracts caption, brand, followers, engagement counts from the image.
    """
    if not _gemini_api_key:
        return ScrapeResponse(
            error="Gemini API key not configured. Set GOOGLE_API_KEY env var or use POST /config/gemini-key"
        )

    try:
        import base64
        from PIL import Image
        import io

        # Strip data URL prefix if present
        img_data = req.image_base64
        if "," in img_data:
            img_data = img_data.split(",", 1)[1]

        # Decode and prepare image
        image_bytes = base64.b64decode(img_data)
        image = Image.open(io.BytesIO(image_bytes))

        prompt = """Analyze this screenshot of a social media post. Extract the following information and return it as valid JSON only (no markdown, no code fences):
{
  "platform": "Twitter/X or Instagram or Facebook or LinkedIn or TikTok or YouTube or Unknown",
  "caption": "the full post text/caption",
  "brand": "the account/brand name (display name, not handle)",
  "handle": "the @handle/username without @",
  "followers": 0,
  "likes": 0,
  "reposts": 0,
  "comments": 0,
  "has_media": true,
  "views": 0
}

Rules:
- For followers, convert shorthand like "3.6M" to 3600000, "125K" to 125000
- For engagement counts (likes, reposts, comments, views), do the same conversion
- If a value is not visible, use 0
- For caption, extract the full text of the post
- For brand, use the display name shown on the post
- Return ONLY valid JSON, no other text"""

        response = _call_gemini(prompt, image=image)

        # Parse the response
        response_text = response.text.strip()
        # Remove any markdown fences
        if response_text.startswith("```"):
            response_text = re.sub(r'^```\w*\n?', '', response_text)
            response_text = re.sub(r'\n?```$', '', response_text)

        data = _json.loads(response_text)

        return ScrapeResponse(
            platform=data.get("platform", ""),
            caption=data.get("caption", ""),
            brand=data.get("brand", ""),
            handle=data.get("handle", ""),
            followers=int(data.get("followers", 0)),
            likes=int(data.get("likes", 0)),
            reposts=int(data.get("reposts", 0)),
            comments=int(data.get("comments", 0)),
            has_media=data.get("has_media", True),
        )

    except _json.JSONDecodeError as e:
        logger.warning(f"Gemini response parse error: {e}")
        return ScrapeResponse(error=f"Could not parse Gemini response: {e}")
    except Exception as e:
        logger.warning(f"Image scrape failed: {e}")
        return ScrapeResponse(error=f"Image analysis failed: {str(e)}")


# ---------------------------------------------------------------------------
# Suggest Improvements (Gemini-powered)
# ---------------------------------------------------------------------------

class SuggestRequest(_BaseModel):
    caption: str = ""
    brand: str = ""
    followers: int = 0
    has_image: bool = False
    hashtags: list = []
    mentions: list = []
    engagement_rate: float = 0.0
    likes: int = 0
    reposts: int = 0
    comments: int = 0
    curve_shape: str = ""
    confidence: float = 0.0
    shap_features: list = []   # [{feature_name, contribution, direction, readable_label}, ...]


@router.post("/suggest", tags=["suggest"])
async def suggest_improvements(req: SuggestRequest):
    """
    Generate AI-powered suggestions to improve post engagement.
    Uses Gemini to analyze the prediction context and SHAP drivers,
    with a rule-based fallback if Gemini is unavailable.
    """

    # ── Build a context summary for Gemini ──
    shap_summary = ""
    for f in (req.shap_features or [])[:10]:
        name = f.get("readable_label") or f.get("feature_name", "?")
        direction = f.get("direction", "")
        contrib = f.get("contribution", 0)
        shap_summary += f"  - {name}: {'+' if direction == 'positive' else '-'}{abs(contrib):.4f} ({direction})\n"

    context = f"""Post Analysis Context:
- Caption ({len(req.caption)} chars): "{req.caption[:300]}"
- Brand: {req.brand or 'Unknown'}
- Followers: {req.followers:,}
- Has image/media: {req.has_image}
- Hashtags used: {len(req.hashtags)} → {', '.join(req.hashtags[:8]) if req.hashtags else 'none'}
- Mentions used: {len(req.mentions)} → {', '.join(req.mentions[:5]) if req.mentions else 'none'}

Predicted Engagement:
- Engagement rate: {req.engagement_rate:.2f}%
- Likes: {req.likes:,}  |  Reposts: {req.reposts:,}  |  Comments: {req.comments:,}
- Curve shape: {req.curve_shape}
- Confidence: {req.confidence * 100:.0f}%

Top SHAP Drivers (what most affects the score):
{shap_summary if shap_summary else '  (no SHAP data available)'}
"""

    # ── Try Gemini-powered suggestions ──
    if _gemini_api_key:
        try:
            prompt = f"""You are an expert social media strategist. Based on the following prediction analysis, suggest exactly 5 actionable improvements to boost engagement.

{context}

Return ONLY valid JSON (no markdown, no fences) in this exact format:
{{
  "suggestions": [
    {{
      "title": "Short actionable title (max 8 words)",
      "description": "One concise sentence explaining what to do and why",
      "impact": "high" or "medium" or "low",
      "category": "content" or "timing" or "hashtags" or "media" or "audience" or "format"
    }}
  ]
}}

Rules:
- Focus on factors that the SHAP analysis shows are hurting engagement (negative direction)
- Suggest concrete, specific actions (not generic advice)
- Consider the brand identity and audience when suggesting
- Order by expected impact (highest first)
- If the post already scores well on a factor, suggest amplifying strengths instead
- Make suggestions practical and immediately actionable"""

            response = _call_gemini(prompt)
            text = response.text.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)

            data = _json.loads(text)
            return {"suggestions": data.get("suggestions", []), "source": "gemini"}

        except Exception as e:
            logger.warning(f"Gemini suggest failed, falling back to rules: {e}")

    # ── Dynamic SHAP-driven fallback ──
    suggestions = []
    caption_len = len(req.caption)
    hashtag_count = len(req.hashtags)
    mention_count = len(req.mentions)
    brand = req.brand or "your brand"

    # Build a map of SHAP feature → contribution for smart suggestions
    shap_map = {}
    negative_drivers = []
    positive_drivers = []
    for sf in (req.shap_features or []):
        name = (sf.get("feature_name") or "").lower()
        label = sf.get("readable_label") or sf.get("feature_name") or ""
        contrib = sf.get("contribution", 0)
        direction = sf.get("direction", "")
        shap_map[name] = {"contribution": contrib, "direction": direction, "label": label}
        if direction == "negative" or contrib < 0:
            negative_drivers.append({"name": name, "label": label, "contrib": abs(contrib)})
        else:
            positive_drivers.append({"name": name, "label": label, "contrib": abs(contrib)})

    # Sort by absolute contribution
    negative_drivers.sort(key=lambda x: x["contrib"], reverse=True)
    positive_drivers.sort(key=lambda x: x["contrib"], reverse=True)

    # ── SHAP-specific suggestions based on what's hurting the score ──
    for drv in negative_drivers[:5]:
        n = drv["name"]
        label = drv["label"]
        impact_val = "high" if drv["contrib"] > 0.01 else "medium" if drv["contrib"] > 0.005 else "low"

        # Timing-related features
        if any(k in n for k in ["hour", "day_of_week", "time", "posted_at"]):
            suggestions.append({
                "title": f"Optimize posting time for {brand}",
                "description": f"'{label}' is hurting your score (−{drv['contrib']:.4f}). Analyze {brand}'s audience activity — try posting between 9–11 AM or 7–9 PM in their timezone for peak visibility.",
                "impact": impact_val,
                "category": "timing"
            })
        # Likes/engagement count features
        elif any(k in n for k in ["likes", "like_count"]):
            suggestions.append({
                "title": "Boost early like velocity",
                "description": f"'{label}' is a negative driver (−{drv['contrib']:.4f}). Encourage immediate likes by adding a compelling hook in the first line and asking followers to double-tap if they agree.",
                "impact": impact_val,
                "category": "content"
            })
        # Comments features
        elif any(k in n for k in ["comment", "reply"]):
            suggestions.append({
                "title": "Drive conversation with questions",
                "description": f"'{label}' is dragging engagement (−{drv['contrib']:.4f}). Add an open-ended question like 'Which one would you pick?' or 'What's your take?' to spark comment threads.",
                "impact": impact_val,
                "category": "content"
            })
        # Shares/reposts features
        elif any(k in n for k in ["share", "repost", "retweet"]):
            suggestions.append({
                "title": "Create share-worthy content",
                "description": f"'{label}' is underperforming (−{drv['contrib']:.4f}). Make the post inherently shareable — use bold statements, relatable memes, or exclusive drops that followers want to repost.",
                "impact": impact_val,
                "category": "content"
            })
        # Impression/reach features
        elif any(k in n for k in ["impression", "reach", "view"]):
            suggestions.append({
                "title": f"Expand {brand}'s organic reach",
                "description": f"'{label}' is limiting reach (−{drv['contrib']:.4f}). Broaden discoverability by using 3–5 trending hashtags, tagging relevant accounts, and posting during peak hours.",
                "impact": impact_val,
                "category": "audience"
            })
        # Hashtag features
        elif any(k in n for k in ["hashtag", "tag_count"]):
            if hashtag_count == 0:
                suggestions.append({
                    "title": f"Add strategic hashtags for {brand}",
                    "description": f"'{label}' is a negative driver (−{drv['contrib']:.4f}) and you have 0 hashtags. Add 3–5 targeted hashtags mixing niche ({brand}-specific) and trending tags.",
                    "impact": impact_val,
                    "category": "hashtags"
                })
            else:
                suggestions.append({
                    "title": "Refine your hashtag strategy",
                    "description": f"'{label}' is hurting the score (−{drv['contrib']:.4f}) despite having {hashtag_count} hashtags. Replace low-performing tags with trending, niche-specific alternatives.",
                    "impact": impact_val,
                    "category": "hashtags"
                })
        # Collab/mention features
        elif any(k in n for k in ["collab", "mention", "tagged"]):
            suggestions.append({
                "title": "Strengthen collaboration signals",
                "description": f"'{label}' is underperforming (−{drv['contrib']:.4f}). Tag complementary brands or influencers in {brand}'s niche to unlock cross-promotion and algorithmic boosts.",
                "impact": impact_val,
                "category": "audience"
            })
        # Caption/text length features
        elif any(k in n for k in ["caption", "text_len", "char_count", "word"]):
            if caption_len < 50:
                suggestions.append({
                    "title": "Expand your caption with storytelling",
                    "description": f"'{label}' is negative (−{drv['contrib']:.4f}). Your {caption_len}-char caption is too short. Add context, a mini-story, or a CTA to give followers a reason to engage.",
                    "impact": impact_val,
                    "category": "content"
                })
            else:
                suggestions.append({
                    "title": "Restructure caption for impact",
                    "description": f"'{label}' is hurting your score (−{drv['contrib']:.4f}). Lead with a hook in the first 125 chars, use line breaks, and end with a clear call-to-action.",
                    "impact": impact_val,
                    "category": "content"
                })
        # Media/image features
        elif any(k in n for k in ["image", "media", "photo", "video", "visual"]):
            suggestions.append({
                "title": "Upgrade your visual content",
                "description": f"'{label}' is a negative factor (−{drv['contrib']:.4f}). Use high-resolution branded visuals, carousel posts (1.4x more reach), or short-form video to capture attention.",
                "impact": impact_val,
                "category": "media"
            })
        # Follower features
        elif any(k in n for k in ["follower", "audience_size"]):
            suggestions.append({
                "title": f"Leverage {brand}'s audience size",
                "description": f"'{label}' contribution is (−{drv['contrib']:.4f}). Run engagement-first campaigns — polls, giveaways, or 'tag a friend' CTAs to activate your {req.followers:,} followers.",
                "impact": impact_val,
                "category": "audience"
            })
        # Generic fallback for unrecognized SHAP features
        else:
            suggestions.append({
                "title": f"Address '{label}' performance gap",
                "description": f"This feature is reducing your predicted engagement by {drv['contrib']:.4f}. Review how {brand}'s top-performing posts handle this factor and align your strategy.",
                "impact": impact_val,
                "category": "content"
            })

    # ── Add context-aware suggestions if we still need more ──
    # Deduplicate by title
    seen_titles = {s["title"] for s in suggestions}

    if caption_len < 30 and not any("caption" in s.get("title", "").lower() for s in suggestions):
        suggestions.append({
            "title": f"Your {caption_len}-char caption needs depth",
            "description": f"Short captions underperform for {brand}. Add a narrative, behind-the-scenes insight, or a question to give followers a reason to stop scrolling.",
            "impact": "high",
            "category": "content"
        })

    if hashtag_count == 0 and not any("hashtag" in s.get("title", "").lower() for s in suggestions):
        suggestions.append({
            "title": f"Zero hashtags detected for {brand}",
            "description": f"You're missing free reach. Add 3–5 hashtags mixing branded (#{brand.replace(' ', '')}) and trending tags relevant to this post.",
            "impact": "high",
            "category": "hashtags"
        })

    if mention_count == 0 and not any("collab" in s.get("title", "").lower() or "tag" in s.get("title", "").lower() for s in suggestions):
        suggestions.append({
            "title": f"Tag collaborators to amplify {brand}",
            "description": "Zero mentions detected. Tagging relevant brands, creators, or team members increases visibility through cross-promotion notifications.",
            "impact": "medium",
            "category": "audience"
        })

    if "?" not in req.caption and not any("question" in s.get("title", "").lower() for s in suggestions):
        suggestions.append({
            "title": "Add a question to spark comments",
            "description": f"No questions found in your caption. Posts with questions generate 2x more comments. Try: 'Which style is your favorite?' or 'Would you rock this?'",
            "impact": "medium",
            "category": "content"
        })

    # Amplify strengths if we have positive drivers
    if len(suggestions) < 5 and positive_drivers:
        top_pos = positive_drivers[0]
        suggestions.append({
            "title": f"Double down on '{top_pos['label']}'",
            "description": f"This is your strongest engagement driver (+{top_pos['contrib']:.4f}). Create more content that emphasizes this factor to maximize {brand}'s reach.",
            "impact": "high",
            "category": "content"
        })

    # Final engagement rate-aware suggestion
    if len(suggestions) < 5 and req.engagement_rate < 1.0:
        suggestions.append({
            "title": f"Boost {brand}'s {req.engagement_rate:.2f}% ER",
            "description": f"Your predicted engagement rate is below 1%. Combine visual media + a hook + 3 hashtags + a CTA to create a high-performing formula.",
            "impact": "high",
            "category": "format"
        })

    return {"suggestions": suggestions[:5], "source": "rules"}



@router.post("/scrape/post", tags=["scrape"])
async def scrape_post(req: ScrapeRequest):
    """
    Fetch metadata from a social media post URL.
    Currently supports Twitter/X. Returns caption, brand, followers, etc.
    """
    url = req.url.strip()
    if not url:
        return ScrapeResponse(error="No URL provided")

    platform = _detect_platform(url)

    try:
        if platform in ("Twitter/X",):
            return _scrape_twitter(url, platform)
        else:
            # For unsupported platforms, return platform detection only
            return ScrapeResponse(
                platform=platform,
                has_media=True,
                error=f"Auto-scrape not yet supported for {platform}. Please fill fields manually."
            )
    except Exception as e:
        logger.warning(f"Scrape failed for {url}: {e}")
        return ScrapeResponse(platform=platform, error=str(e))


def _detect_platform(url: str) -> str:
    u = url.lower()
    if "twitter.com" in u or "x.com" in u:
        return "Twitter/X"
    if "instagram.com" in u:
        return "Instagram"
    if "linkedin.com" in u:
        return "LinkedIn"
    if "facebook.com" in u or "fb.com" in u:
        return "Facebook"
    if "tiktok.com" in u:
        return "TikTok"
    if "youtube.com" in u or "youtu.be" in u:
        return "YouTube"
    return "Web"


def _scrape_twitter(url: str, platform: str) -> ScrapeResponse:
    """
    Multi-strategy Twitter/X scraper.
    1. Try Twitter syndication API (most data)
    2. Try oEmbed API (reliable for text)
    3. Fall back to HTML meta tags
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }

    # Normalize URL — ensure we have the tweet ID
    tweet_id_match = re.search(r'/status/(\d+)', url)
    if not tweet_id_match:
        return ScrapeResponse(platform=platform, error="Could not extract tweet ID from URL")
    tweet_id = tweet_id_match.group(1)

    # Extract handle from URL
    handle_match = re.search(r'(?:twitter\.com|x\.com)/([^/]+)/status', url)
    handle = handle_match.group(1) if handle_match else ""

    caption = ""
    brand_name = ""
    followers = 0
    likes = 0
    reposts = 0
    comments = 0
    has_media = False
    media_url = ""
    profile_img = ""

    # ── Strategy 1: Twitter syndication API ──
    try:
        syn_url = f"https://syndication.twitter.com/tweet-result?id={tweet_id}&token=0"
        syn_req = urllib.request.Request(syn_url, headers={
            **headers,
            "Referer": "https://platform.twitter.com/",
            "Origin": "https://platform.twitter.com",
        })
        with urllib.request.urlopen(syn_req, timeout=10) as resp:
            syn_data = _json.loads(resp.read().decode("utf-8", errors="ignore"))

        # Extract tweet text
        caption = syn_data.get("text", "")
        # Clean t.co links
        caption = re.sub(r'https?://t\.co/\S+', '', caption).strip()

        # Author info
        user_data = syn_data.get("user", {})
        brand_name = user_data.get("name", "")
        handle = user_data.get("screen_name", handle)
        followers = user_data.get("followers_count", 0)
        profile_img = user_data.get("profile_image_url_https", "")

        # Engagement
        likes = syn_data.get("favorite_count", 0)
        reposts = syn_data.get("retweet_count", 0) or syn_data.get("conversation_count", 0)

        # Media
        media_list = syn_data.get("mediaDetails", [])
        if not media_list:
            media_list = syn_data.get("entities", {}).get("media", [])
        has_media = bool(media_list)
        if media_list:
            media_url = media_list[0].get("media_url_https", "")

        # Expand display URLs
        urls_in = syn_data.get("entities", {}).get("urls", [])
        for u in urls_in:
            display = u.get("display_url", "")
            if display and display not in caption:
                caption += f" {display}"

        logger.info(f"Syndication API success for tweet {tweet_id}")
        return ScrapeResponse(
            platform=platform, caption=caption, brand=brand_name,
            handle=handle, followers=followers, likes=likes,
            reposts=reposts, comments=comments, has_media=has_media,
            media_url=media_url, profile_image=profile_img,
        )
    except Exception as e:
        logger.info(f"Syndication API failed: {e}, trying oEmbed…")

    # ── Strategy 2: oEmbed API (text + author, no engagement counts) ──
    try:
        canonical = f"https://twitter.com/{handle}/status/{tweet_id}" if handle else url
        oembed_url = f"https://publish.twitter.com/oembed?url={urllib.parse.quote(canonical, safe='')}&omit_script=true"
        oembed_req = urllib.request.Request(oembed_url, headers=headers)
        with urllib.request.urlopen(oembed_req, timeout=10) as resp:
            oembed = _json.loads(resp.read().decode("utf-8", errors="ignore"))

        # Extract clean text from HTML
        html_content = oembed.get("html", "")
        # Remove HTML tags to get plain text
        text = re.sub(r'<[^>]+>', ' ', html_content)
        text = re.sub(r'\s+', ' ', text).strip()
        # The oEmbed HTML has format: "<blockquote>...<p>TWEET TEXT</p>...</blockquote>"
        p_match = re.search(r'<p[^>]*>(.*?)</p>', html_content, re.DOTALL)
        if p_match:
            caption = re.sub(r'<[^>]+>', '', p_match.group(1)).strip()
        else:
            caption = text

        # Remove "— author (@handle)" suffix from oembed text
        caption = re.sub(r'\s*—\s*.*$', '', caption).strip()

        brand_name = oembed.get("author_name", "")
        handle = oembed.get("author_url", "").rstrip("/").split("/")[-1] or handle

        logger.info(f"oEmbed API success for tweet {tweet_id}")
    except Exception as e:
        logger.info(f"oEmbed API failed: {e}, trying HTML meta tags…")

    # ── Strategy 3: HTML meta tags ──
    if not caption:
        try:
            page_req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(page_req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="ignore")

            # og:description usually has the tweet text
            desc_match = re.search(r'<meta\s+(?:property|name)="(?:og:description|description)"\s+content="([^"]*)"', html)
            if desc_match:
                caption = desc_match.group(1).strip()
                caption = caption.replace("&amp;", "&").replace("&quot;", '"').replace("&#39;", "'")

            # og:title has author name
            title_match = re.search(r'<meta\s+(?:property|name)="(?:og:title)"\s+content="([^"]*)"', html)
            if title_match and not brand_name:
                t = title_match.group(1)
                # Format: "Author on X: ..." or "Author on Twitter: ..."
                name_match = re.match(r'^(.*?)\s+on\s+(?:X|Twitter)', t)
                if name_match:
                    brand_name = name_match.group(1).strip()

            # og:image
            img_match = re.search(r'<meta\s+(?:property|name)="og:image"\s+content="([^"]*)"', html)
            if img_match:
                has_media = True
                media_url = img_match.group(1)

            # Try __INITIAL_STATE__ for engagement counts
            state_match = re.search(r'window\.__INITIAL_STATE__\s*=\s*(\{.+?\});\s*</script>', html, re.DOTALL)
            if state_match:
                try:
                    state = _json.loads(state_match.group(1))
                    tweets = state.get("entities", {}).get("tweets", {}).get("entities", {})
                    users = state.get("entities", {}).get("users", {}).get("entities", {})
                    if tweets:
                        tw = list(tweets.values())[0]
                        likes = tw.get("favorite_count", likes)
                        reposts = tw.get("retweet_count", reposts)
                        comments = tw.get("reply_count", comments)
                        uid = str(tw.get("user", ""))
                        if uid in users:
                            u = users[uid]
                            followers = u.get("followers_count", 0) or u.get("normal_followers_count", 0)
                            if not brand_name:
                                brand_name = u.get("name", "")
                            if not handle:
                                handle = u.get("screen_name", "")
                            if not profile_img:
                                profile_img = u.get("profile_image_url_https", "")
                except Exception:
                    pass

            logger.info(f"HTML meta tag parse for tweet {tweet_id}")
        except Exception as e:
            logger.warning(f"HTML meta tag scrape failed: {e}")

    if not caption and not brand_name:
        return ScrapeResponse(platform=platform, has_media=True,
                              error="Could not extract post data — X may be blocking. Fill fields manually.")

    return ScrapeResponse(
        platform=platform, caption=caption, brand=brand_name,
        handle=handle, followers=followers, likes=likes,
        reposts=reposts, comments=comments, has_media=has_media or True,
        media_url=media_url, profile_image=profile_img,
    )


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


@router.post(
    "/predict",
    tags=["prediction"],
    status_code=status.HTTP_201_CREATED,
)
async def predict(post: PostIn):
    """
    Single-post engagement prediction.

    Returns:
      - EngagementPrediction (likes/reposts/comments/engagement_rate + curve shape)
      - SHAPExplanation (top-6 features for Panel 5)
      - PostOut (persisted post with DB id)

    Replaces Component 3 model output once model/multi_target_model.py is integrated.
    """
    # FIX 4: log incoming request details and wrap in try/except for readable 500s
    logger.info(
        "predict called: brand=%s followers=%s ts=%s ts_type=%s model_loaded=%s",
        post.brand_name,
        post.followers_count,
        post.timestamp,
        type(post.timestamp).__name__,
        _component3_model is not None,
    )
    try:
        t0 = time.perf_counter()
        post_out, pred, shap = await _run_prediction(post)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "post":         post_out.model_dump(),
            "prediction":   pred.model_dump(),
            "shap":         shap.model_dump(),
            "inference_ms": ms,
        }
    except Exception as exc:
        logger.exception("predict endpoint crashed for brand=%s: %s", post.brand_name, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        )


@router.post(
    "/predict-batch",
    response_model=BatchPredictResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["prediction"],
)
async def predict_batch(posts: List[PostIn]):
    """
    Batch prediction (up to 100 posts).
    Each post goes through the full predict pipeline concurrently.
    """
    if len(posts) > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Batch limit is 100 posts per request.",
        )

    t0 = time.perf_counter()
    predictions, shaps, accepted, rejected = [], [], 0, 0

    for post in posts:
        try:
            _, pred, shap = await _run_prediction(post)
            predictions.append(pred)
            shaps.append(shap)
            accepted += 1
        except Exception as exc:
            logger.warning("Batch prediction failed for brand=%s: %s", post.brand_name, exc)
            rejected += 1

    ms = round((time.perf_counter() - t0) * 1000, 1)
    return BatchPredictResponse(
        predictions=predictions,
        shap_explanations=shaps,
        accepted=accepted,
        rejected=rejected,
        processing_time_ms=ms,
    )


# ---------------------------------------------------------------------------
# Counterfactual — "What if?" (Panel 6)
# ---------------------------------------------------------------------------


@router.post("/counterfactual", response_model=CounterfactualResponse, tags=["prediction"])
async def counterfactual(request: CounterfactualRequest):
    """
    Predict engagement delta if the post were modified.

    Example: "What if I add 3 hashtags?" or "What if I post at 7pm?"
    Returns delta, %, modified curve shape, and up to 3 improvement suggestions.
    """
    # Cache check (keyed by content fingerprint)
    fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()[:20]
    try:
        cached_cf = await _cache.get_cached_counterfactual(fingerprint)
    except Exception as exc:
        logger.warning("Counterfactual cache read failed for key=%s: %s", fingerprint, exc)
        cached_cf = None
    if cached_cf:
        return cached_cf

    # Base prediction
    base_post = request.base_post
    _, base_pred, base_shap = await _run_prediction(base_post)

    # Apply modifications
    modified_data = base_post.model_dump()
    for mod in request.modifications:
        if mod.field_name in modified_data:
            modified_data[mod.field_name] = mod.modified_value

    modified_post = PostIn(**modified_data)
    _, mod_pred, mod_shap = await _run_prediction(modified_post)

    delta     = mod_pred.engagement_rate_log - base_pred.engagement_rate_log
    base_val  = base_pred.engagement_rate_log or 0.001
    delta_pct = round(delta / abs(base_val) * 100, 1)

    # Suggestions: pick top-3 negative SHAP features and suggest fixes
    suggestions: List[CounterfactualSuggestion] = []
    neg_features = sorted(
        [f for f in base_shap.top_features if f.direction == "negative"],
        key=lambda f: f.contribution,
    )[:3]

    suggestion_map = {
        "hook_score": ("Start with a question or bold statement to boost scroll-stop power.",
                       "hook_score", 0.75),
        "style_composite_score": ("Shift towards a more relatable tone — use 'you/we' language.",
                                   "style_composite_score", 0.2),
        "hashtag_density": ("Add 3-5 trending hashtags to increase discoverability.",
                             "hashtags", []),
        "collab_score": ("Tag a micro-influencer in your niche to amplify reach.",
                          "mentions", ["@niche_influencer"]),
    }

    for feat in neg_features:
        if feat.feature_name in suggestion_map:
            text, field, new_val = suggestion_map[feat.feature_name]
            lift = abs(feat.contribution) / abs(base_val) * 100
            suggestions.append(CounterfactualSuggestion(
                suggestion_text=text,
                field_to_change=field,
                predicted_lift_pct=round(lift, 1),
                new_value=new_val,
            ))

    response = CounterfactualResponse(
        base_engagement_rate_log=round(base_pred.engagement_rate_log, 4),
        modified_engagement_rate_log=round(mod_pred.engagement_rate_log, 4),
        delta=round(delta, 4),
        delta_pct=delta_pct,
        modified_curve_shape=mod_pred.curve_shape,
        modified_confidence=mod_pred.confidence,
        suggestions=suggestions,
        shap_before=base_shap.top_features,
        shap_after=mod_shap.top_features,
    )
    try:
        await _cache.cache_counterfactual(fingerprint, response)
    except Exception as exc:
        logger.warning("Counterfactual cache write failed for key=%s: %s", fingerprint, exc)
    return response


# ---------------------------------------------------------------------------
# Predictions history
# ---------------------------------------------------------------------------


@router.get("/predictions", response_model=PaginatedResponse, tags=["prediction"])
async def get_predictions(
    brand_name:  Optional[str] = Query(None),
    curve_shape: Optional[str] = Query(None),
    page:        int = Query(1, ge=1),
    page_size:   int = Query(50, ge=1, le=200),
):
    offset = (page - 1) * page_size
    rows, total = await _db.get_predictions(
        brand_name=brand_name,
        curve_shape=curve_shape,
        limit=page_size,
        offset=offset,
    )
    return PaginatedResponse(
        items=rows,
        total=total,
        page=page,
        page_size=page_size,
        pages=max(1, ceil(total / page_size)),
    )


@router.get("/predictions/latest", tags=["prediction"])
async def get_latest_prediction():
    """
    Return the single most-recent prediction from the DB, including SHAP.

    Used by the Deep-Dive dashboard polling loop so live results update
    automatically whenever *any* prediction is generated (replay, recalibrate,
    Command Center, etc.) — even without WebSocket data flowing.

    Response: { post_id, brand_name, predicted_at, prediction, shap }
    """
    import json as _json
    rows, total = await _db.get_predictions(limit=1, offset=0)
    if not rows or total == 0:
        raise HTTPException(status_code=404, detail="No predictions in DB yet.")

    row = rows[0]

    # Reconstruct EngagementPrediction from the DB dict
    from schemas import CurveShape as _CS
    pred_dict = {
        "brand_name":           row.get("brand_name", ""),
        "likes_log":            row.get("likes_log", 0.0),
        "reposts_log":          row.get("reposts_log", 0.0),
        "comments_log":         row.get("comments_log", 0.0),
        "engagement_rate_log":  row.get("engagement_rate_log", 0.0),
        "engagement_1h":        row.get("engagement_1h", 0.0),
        "engagement_6h":        row.get("engagement_6h", 0.0),
        "engagement_30d":       row.get("engagement_30d", 0.0),
        "curve_shape":          row.get("curve_shape", "UNKNOWN"),
        "curve_adjustment_pct": row.get("curve_adjustment_pct", 0.0),
        "confidence":           row.get("confidence", 0.5),
        "confidence_low":       row.get("confidence_low", 0.0),
        "confidence_high":      row.get("confidence_high", 0.0),
        "post_id":              row.get("post_id"),
        "predicted_at":         row.get("predicted_at"),
    }

    # Decode SHAP from the embedded JSON blob
    shap_dict = None
    raw_shap = row.get("shap_json")
    if raw_shap:
        try:
            shap_dict = _json.loads(raw_shap) if isinstance(raw_shap, str) else raw_shap
        except Exception:
            shap_dict = None

    return {
        "post_id":      row.get("post_id"),
        "brand_name":   row.get("brand_name", ""),
        "predicted_at": row.get("predicted_at"),
        "prediction":   pred_dict,
        "shap":         shap_dict,
    }


@router.get("/predictions/{post_id}", tags=["prediction"])
async def get_prediction(post_id: int):
    """Return the latest cached prediction for a specific post."""
    try:
        pred = await _cache.get_cached_prediction(post_id)
        shap = await _cache.get_cached_shap(post_id)
    except Exception as exc:
        logger.warning("Cached prediction read failed for post_id=%s: %s", post_id, exc)
        pred = None
        shap = None
    if pred is None:
        raise HTTPException(status_code=404, detail=f"No prediction found for post {post_id}.")
    return {
        "prediction": pred.model_dump(),
        "shap": shap.model_dump() if shap else None,
    }


# ---------------------------------------------------------------------------
# Model metrics (Component 3 bridge)
# ---------------------------------------------------------------------------


@router.get("/model/metrics", tags=["model"])
async def get_model_metrics():
    """
    Return Component 3 evaluation metrics.
    Served from in-memory cache loaded at startup from metrics.json.
    """
    if _model_metrics:
        return _model_metrics.model_dump()

    # Fall back to DB
    stored = await _db.get_latest_model_metrics()
    if stored:
        return stored.model_dump()

    # Return stub metrics so the dashboard always has data
    return {
        "val_engagement_rate_rmse": 0.018,
        "val_likes_rmse": 0.421,
        "curve_shape_accuracy": 0.71,
        "per_target": [
            {"target": "likes_log",    "rmse": 0.421, "mae": 0.312, "r2": 0.83},
            {"target": "reposts_log",  "rmse": 0.389, "mae": 0.298, "r2": 0.79},
            {"target": "comments_log", "rmse": 0.451, "mae": 0.334, "r2": 0.76},
        ],
        "inference_time_ms": 48.3,
        "note": "Stub metrics — train model_trainer.py for real values.",
    }


@router.get("/model/feature-importance", tags=["model"])
async def get_feature_importance(top_n: int = Query(20, ge=1, le=100)):
    """
    Return global SHAP feature importance ranking.
    Loaded from Component 3's SHAP explainer at startup.
    """
    if _feature_importance:
        return {"features": [f.model_dump() for f in _feature_importance[:top_n]]}

    # Stub global importance derived from replay_engine feature labels
    from replay_engine import _SHAP_FEATURE_LABELS
    stub_features = [
        ("hook_score", 0.182),
        ("style_composite_score", 0.157),
        ("audience_warmth_score", 0.134),
        ("collab_score", 0.121),
        ("brand_voice_deviation", 0.098),
        ("content_velocity_signal", 0.087),
        ("followers_log", 0.074),
        ("posting_frequency_7d", 0.061),
        ("topic_freshness_score", 0.048),
        ("hashtag_density", 0.038),
    ]
    total_imp = sum(v for _, v in stub_features)
    return {
        "features": [
            {
                "rank": i + 1,
                "feature": feat,
                "importance": round(imp, 4),
                "importance_pct": round(imp / total_imp * 100, 1),
                "label": _SHAP_FEATURE_LABELS.get(feat, feat),
            }
            for i, (feat, imp) in enumerate(stub_features[:top_n])
        ],
        "note": "Stub importance — run SHAP explainer for real global values.",
    }


# ---------------------------------------------------------------------------
# Agent status
# ---------------------------------------------------------------------------


@router.get("/agent/status", response_model=AgentStatus, tags=["agent"])
async def get_agent_status():
    """
    Return live state of all 4 REPA agents + Bayesian blending weights.
    Updated by the replay engine or real-time Component 4 agents.
    """
    try:
        cached = await _cache.get_agent_state()
    except Exception as exc:
        logger.warning("Agent state cache read failed: %s", exc)
        cached = None
    if cached:
        return cached

    # Default idle state
    return AgentStatus(
        agents=[
            AgentInfo(name=AgentName.PRE_PUBLISH, running=False, weight=1.0),
            AgentInfo(name=AgentName.VELOCITY,    running=False, weight=0.0),
            AgentInfo(name=AgentName.PLATFORM,    running=False, weight=0.0),
            AgentInfo(name=AgentName.STYLE,       running=False, weight=0.0),
        ],
        alpha=1.0, beta=0.0, gamma=0.0,
    )


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


@router.get("/alerts", response_model=PaginatedResponse, tags=["alerts"])
async def get_alerts(
    brand_name:  Optional[str] = Query(None),
    alert_type:  Optional[str] = Query(None),
    page:        int = Query(1, ge=1),
    page_size:   int = Query(50, ge=1, le=200),
):
    offset = (page - 1) * page_size
    rows, total = await _db.get_alerts(
        brand_name=brand_name,
        alert_type=alert_type,
        limit=page_size,
        offset=offset,
    )
    return PaginatedResponse(
        items=[r.model_dump() for r in rows],
        total=total,
        page=page,
        page_size=page_size,
        pages=max(1, ceil(total / page_size)),
    )


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


@router.post("/replay/start", response_model=ReplayState, tags=["replay"])
async def start_replay(config: ReplayConfig):
    """Start Dataset 2 chronological replay for expo demo."""
    try:
        started = await replay_engine.start(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not started:
        raise HTTPException(status_code=409, detail="Replay already running. Stop it first.")
    return replay_engine.get_state()


@router.post("/replay/pause", response_model=ReplayState, tags=["replay"])
async def pause_replay():
    await replay_engine.pause()
    return replay_engine.get_state()


@router.post("/replay/resume", response_model=ReplayState, tags=["replay"])
async def resume_replay():
    await replay_engine.resume()
    return replay_engine.get_state()


@router.post("/replay/stop", response_model=ReplayState, tags=["replay"])
async def stop_replay():
    await replay_engine.stop()
    return replay_engine.get_state()


@router.get("/replay/state", response_model=ReplayState, tags=["replay"])
async def get_replay_state():
    state = replay_engine.get_state()
    if state.status.value == "idle":
        try:
            cached = await _cache.get_replay_state()
        except Exception as exc:
            logger.warning("Replay state cache read failed: %s", exc)
            cached = None
        if cached:
            return ReplayState(**cached)
    return state


# ---------------------------------------------------------------------------
# Dataset — CSV-based live sample & replay endpoints
# ---------------------------------------------------------------------------


@router.get("/dataset/sample", tags=["dataset"])
async def dataset_sample(n: int = Query(default=10, ge=1, le=50)):
    """
    Return N random rows from cleaned_social_media_dataset1.csv
    as PostIn-compatible JSON objects ready for /predict.

    Used by the Command Center frontend to show live-sourced post previews
    without requiring a Twitter/X API key.
    """
    import os as _os
    import random as _random

    try:
        import pandas as pd  # type: ignore
    except ImportError:
        raise HTTPException(status_code=503, detail="pandas not installed — cannot read CSV dataset.")

    csv_candidates = [
        _os.path.join("data", "raw", "cleaned_social_media_dataset1.csv"),
        _os.path.join("..", "data", "raw", "cleaned_social_media_dataset1.csv"),
    ]
    csv_path = next((p for p in csv_candidates if _os.path.exists(p)), None)
    if csv_path is None:
        raise HTTPException(status_code=404, detail="cleaned_social_media_dataset1.csv not found.")

    try:
        import re as _re
        df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
        sample_df = df.sample(n=min(n, len(df)), random_state=_random.randint(0, 9999))

        rows = []
        for _, row in sample_df.iterrows():
            caption_raw = str(row.get("caption", "") or "")
            caption = "".join(ch for ch in caption_raw if ch.isprintable() or ch in " \n")
            if not caption.strip():
                caption = f"Post by {row.get('brand', 'Brand')}"

            followers = int(float(row.get("followers", 0) or 0))
            if followers < 1:
                followers = 10_000

            er = float(row.get("engagement_rate", 0) or 0)
            hook = round(min(0.95, max(0.05, er * 5.0)), 3) if er > 0 else None

            likes    = float(row.get("likes", 0) or 0)
            reposts  = float(row.get("repost", 0) or 0)
            comments = float(row.get("comments", 0) or 0)

            rows.append({
                "post": {
                    "text_content":    caption[:500],
                    "brand_name":      str(row.get("brand", "Brand"))[:64],
                    "mentions":        _re.findall(r"@[A-Za-z0-9_]+", caption)[:10],
                    "hashtags":        _re.findall(r"#[A-Za-z0-9_]+", caption)[:10],
                    "has_image":       bool(int(row.get("has_image", 0) or 0)),
                    "followers_count": followers,
                    "hook_score":      hook,
                },
                "actuals": {
                    "likes":            likes,
                    "reposts":          reposts,
                    "comments":         comments,
                    "engagement_rate":  er,
                    "engagement":       float(row.get("engagement", 0) or 0),
                    "date":             str(row.get("date", "")),
                },
            })

        return {"count": len(rows), "source": "cleaned_social_media_dataset1.csv", "rows": rows}

    except Exception as exc:
        logger.error("dataset/sample failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to read dataset: {exc}")


@router.post("/dataset/replay-csv", tags=["dataset"])
async def replay_csv(
    speed: float = Query(default=120.0, ge=1.0, le=200.0),
    loop:  bool  = Query(default=True),
):
    """
    Start the replay engine using cleaned_social_media_dataset1.csv as the
    data source (speed capped at 200× per ReplayConfig schema).

    Recommended speed values:
      • 60   → expo demo mode (~8 min for 500 posts)
      • 120  → fast demo (~4 min)
      • 200  → max speed (~2.5 min)
    """
    from schemas import ReplayConfig
    effective_speed = min(float(speed), 200.0)
    config = ReplayConfig(dataset="dataset2", speed=effective_speed, loop=loop, brand_filter=[], start_offset_seconds=0)
    try:
        started = await replay_engine.start(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not started:
        raise HTTPException(status_code=409, detail="Replay already running. POST /replay/stop first.")
    return replay_engine.get_state()


# ---------------------------------------------------------------------------
# Dataset Topology — real correlations & stats from CSV
# ---------------------------------------------------------------------------


@router.get("/dataset/topology", tags=["dataset"])
async def dataset_topology(
    corr_threshold: float = Query(default=0.15, ge=0.0, le=1.0),
    sample_rows: int = Query(default=50, ge=5, le=200),
):
    """
    Compute real feature correlations, distributions, and sample rows
    from cleaned_social_media_dataset1.csv for the Topology dashboard.

    Returns:
      - columns: list of column metadata (name, dtype, group)
      - correlations: pairwise correlations above threshold
      - stats: per-column {mean, std, min, max, median, q25, q75, nulls}
      - distributions: per-numeric-column histogram (10 bins)
      - sample: N random rows for the row explorer
      - brands: brand breakdown {name, count, avg_engagement}
    """
    import os as _os

    try:
        import pandas as pd
        import numpy as np
    except ImportError:
        raise HTTPException(status_code=503, detail="pandas/numpy not installed.")

    csv_candidates = [
        _os.path.join("data", "raw", "cleaned_social_media_dataset1.csv"),
        _os.path.join("..", "data", "raw", "cleaned_social_media_dataset1.csv"),
    ]
    csv_path = next((p for p in csv_candidates if _os.path.exists(p)), None)
    if csv_path is None:
        raise HTTPException(status_code=404, detail="Dataset CSV not found.")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)

        # Column grouping
        GROUP_MAP = {
            "web_scraper_order": "target", "web_scraper_start_url": "target",
            "date": "temporal", "year": "temporal", "month": "temporal",
            "caption": "content", "caption_len": "content", "caption_words": "content",
            "has_image": "content", "mentions": "content",
            "views": "engagement", "repost": "engagement", "likes": "engagement",
            "comments": "engagement", "engagement": "engagement",
            "engagement_rate": "engagement",
            "repost_account_name": "account", "brand": "account",
            "joined_date": "account", "followers": "account", "following": "account",
            "likes_missing": "quality", "comments_missing": "quality",
            "repost_missing": "quality", "engagement_completeness": "quality",
            "low_quality_post": "quality", "engagement_completeness_check": "quality",
            "engagement_check": "quality", "low_quality_check": "quality",
        }

        DTYPE_MAP = {}
        for col in df.columns:
            if df[col].dtype in ("int64", "int32", "float64", "float32"):
                DTYPE_MAP[col] = "numeric"
            elif df[col].dtype == "bool":
                DTYPE_MAP[col] = "boolean"
            else:
                DTYPE_MAP[col] = "string"

        # Numeric columns for correlation
        numeric_cols = [c for c in df.columns if DTYPE_MAP.get(c) == "numeric"]

        # Compute correlations
        corr_matrix = df[numeric_cols].corr()
        correlations = []
        for i, c1 in enumerate(numeric_cols):
            for j, c2 in enumerate(numeric_cols):
                if j <= i:
                    continue
                val = float(corr_matrix.loc[c1, c2])
                if np.isnan(val):
                    continue
                if abs(val) >= corr_threshold:
                    correlations.append({
                        "source": c1,
                        "target": c2,
                        "correlation": round(val, 4),
                        "abs_correlation": round(abs(val), 4),
                        "direction": "positive" if val > 0 else "negative",
                    })

        correlations.sort(key=lambda x: x["abs_correlation"], reverse=True)

        # Per-column stats
        stats = {}
        for col in df.columns:
            col_stats = {"name": col, "group": GROUP_MAP.get(col, "other"),
                         "dtype": DTYPE_MAP.get(col, "string"),
                         "null_count": int(df[col].isnull().sum()),
                         "null_pct": round(float(df[col].isnull().mean()) * 100, 1),
                         "unique": int(df[col].nunique())}
            if DTYPE_MAP.get(col) == "numeric":
                desc = df[col].describe()
                col_stats.update({
                    "mean": round(float(desc.get("mean", 0)), 4),
                    "std": round(float(desc.get("std", 0)), 4),
                    "min": round(float(desc.get("min", 0)), 4),
                    "max": round(float(desc.get("max", 0)), 4),
                    "median": round(float(desc.get("50%", 0)), 4),
                    "q25": round(float(desc.get("25%", 0)), 4),
                    "q75": round(float(desc.get("75%", 0)), 4),
                })
            stats[col] = col_stats

        # Distributions (histograms for numeric columns)
        distributions = {}
        for col in numeric_cols:
            try:
                vals = df[col].dropna().values
                if len(vals) == 0:
                    continue
                counts, bin_edges = np.histogram(vals, bins=10)
                distributions[col] = {
                    "counts": [int(c) for c in counts],
                    "bin_edges": [round(float(e), 4) for e in bin_edges],
                }
            except Exception:
                pass

        # Full correlation matrix for heatmap
        heatmap = {}
        for c1 in numeric_cols:
            row_data = {}
            for c2 in numeric_cols:
                val = float(corr_matrix.loc[c1, c2])
                if np.isnan(val):
                    val = 0.0
                row_data[c2] = round(val, 3)
            heatmap[c1] = row_data

        # Sample rows
        sample_df = df.sample(n=min(sample_rows, len(df)), random_state=42)
        sample_data = []
        for _, row in sample_df.iterrows():
            row_dict = {}
            for col in df.columns:
                v = row[col]
                if pd.isna(v):
                    row_dict[col] = None
                elif isinstance(v, (np.integer,)):
                    row_dict[col] = int(v)
                elif isinstance(v, (np.floating,)):
                    row_dict[col] = round(float(v), 6)
                else:
                    row_dict[col] = str(v)[:200]
            sample_data.append(row_dict)

        # Brand breakdown
        brand_groups = df.groupby("brand").agg(
            count=("brand", "size"),
            avg_engagement=("engagement", "mean"),
            avg_engagement_rate=("engagement_rate", "mean"),
            total_likes=("likes", "sum"),
            total_views=("views", "sum"),
            avg_followers=("followers", "mean"),
        ).reset_index()
        brands = []
        for _, br in brand_groups.iterrows():
            brands.append({
                "name": str(br["brand"]),
                "count": int(br["count"]),
                "avg_engagement": round(float(br["avg_engagement"]), 2),
                "avg_engagement_rate": float(br["avg_engagement_rate"]),
                "total_likes": int(br["total_likes"]),
                "total_views": int(br["total_views"]),
                "avg_followers": int(br["avg_followers"]),
            })

        columns = [
            {"name": col, "group": GROUP_MAP.get(col, "other"),
             "dtype": DTYPE_MAP.get(col, "string")}
            for col in df.columns
        ]

        return {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": columns,
            "correlations": correlations,
            "stats": stats,
            "distributions": distributions,
            "heatmap": {"columns": numeric_cols, "matrix": heatmap},
            "sample": sample_data,
            "brands": brands,
        }

    except Exception as exc:
        logger.error("dataset/topology failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Topology computation failed: {exc}")


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------


@router.get("/connections", tags=["admin"])
async def list_connections():
    """Return info about all active /live/stream WebSocket connections."""
    return {
        "count":       ws_manager.connection_count,
        "connections": ws_manager.connection_info(),
    }