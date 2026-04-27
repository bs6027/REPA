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
    followers = float(max(post.followers_count, 1))
    followers_log = float(math.log1p(followers))
    ts = post.timestamp or datetime.utcnow()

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
    followers = np.array([max(post.followers_count, 1)], dtype=np.float64)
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
        engagement_48h=engagement_rate_log,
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
) -> tuple[EngagementPrediction, SHAPExplanation]:
    """Shared inference path used by both /predict and replay.

    Preference order:
      1) Real Component 3 model + curve + true SHAP (when runtime is loaded)
      2) Stub predictor + stub SHAP fallback
    """
    if _component3_model is not None and _feature_names:
        try:
            return _predict_with_component3(post)
        except Exception as exc:
            logger.warning("Falling back to stub prediction for brand=%s: %s", post.brand_name, exc)

    # Use a deterministic seed for the stub predictor based on post content.
    # This ensures Variant A doesn't always win due to global RNG state sequence.
    # We exclude brand_name from the seed so the same text gets the same score in both slots.
    content_hash = hashlib.md5(post.text_content.encode()).hexdigest()
    local_seed = int(content_hash[:8], 16)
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
    t0 = time.perf_counter()
    post_out, pred, shap = await _run_prediction(post)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "post":       post_out.model_dump(),
        "prediction": pred.model_dump(),
        "shap":       shap.model_dump(),
        "inference_ms": ms,
    }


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
# Admin
# ---------------------------------------------------------------------------


@router.get("/connections", tags=["admin"])
async def list_connections():
    """Return info about all active /live/stream WebSocket connections."""
    return {
        "count":       ws_manager.connection_count,
        "connections": ws_manager.connection_info(),
    }
