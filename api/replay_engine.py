"""
replay_engine.py  — REPA Component 5
Chronological replay of Dataset 2 (real X/Twitter posts) for the expo demo.

What it does
------------
1.  Loads Dataset 2 posts sorted by timestamp (9,011 train + 1,968 val rows).
2.  For each post, calls the Component 3 model stub (or real model if loaded)
    to generate an EngagementPrediction + SHAPExplanation.
3.  Fires alert checks (VIRAL_ALERT when velocity > 3× baseline, CLASH on
    hashtag collision, STYLE_MISMATCH when curve = SPIKE_AND_DIE).
4.  Broadcasts a ReplayTick over /live/stream (WebSocket).
5.  Persists post + prediction to SQLite and updates Redis caches.
6.  Advances Bayesian weights (α/β/γ) as simulated time passes.
7.  Emits confidence-band narrowing every 6 simulated minutes.

Speed control
-------------
speed=1.0  → wall-clock delay matches original inter-post gaps
speed=60.0 → 60× faster (good for expo: 10-min window in 10 sec)

Dataset 2 stub
--------------
When the real parquet files are not present, a synthetic 16-brand
Twitter dataset is generated so the demo can run standalone.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

from schemas import (
    AgentInfo, AgentName, AgentStatus,
    AlertType,
    CurveShape,
    EngagementPrediction,
    PostIn, PostOut,
    ReplayConfig, ReplayState, ReplayStatus, ReplayTick,
    SHAPExplanation, SHAPFeature,
    WSSChannel, WSMessage,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 16 real-ish brand names that appear in Dataset 2
# ---------------------------------------------------------------------------

DATASET2_BRANDS = [
    "Nike", "Adidas", "Apple", "Samsung", "Coca-Cola", "Pepsi",
    "Amazon", "Netflix", "Tesla", "Spotify", "Airbnb", "Uber",
    "Starbucks", "McDonald's", "Google", "Microsoft",
]

# Curve shape distribution (matches real Dataset 2 label stats)
_CURVE_WEIGHTS = [0.35, 0.25, 0.30, 0.10]  # SPIKE_AND_DIE, SLOW_BURN, STEADY, VIRAL
_CURVE_SHAPES  = [CurveShape.SPIKE_AND_DIE, CurveShape.SLOW_BURN,
                  CurveShape.STEADY, CurveShape.VIRAL_BREAKOUT]
_CURVE_ADJ     = {
    CurveShape.SPIKE_AND_DIE:  -0.15,
    CurveShape.SLOW_BURN:      +0.10,
    CurveShape.STEADY:          0.00,
    CurveShape.VIRAL_BREAKOUT: +0.35,
}

# Human-readable SHAP feature labels shown in Panel 5
_SHAP_FEATURE_LABELS: Dict[str, str] = {
    "hook_score":            "Hook strength (1-3 s scroll-stop)",
    "style_composite_score": "Content style (aspirational ↔ relatable)",
    "collab_score":          "Influencer collab amplification",
    "brand_voice_deviation": "Brand voice deviation",
    "content_velocity_signal": "Trend momentum keyword density",
    "posting_frequency_7d":  "Posting cadence (7-day)",
    "audience_warmth_score": "Audience warmth (recent engagement)",
    "hashtag_density":       "Hashtag density",
    "topic_freshness_score": "Topic novelty vs recent posts",
    "followers_log":         "Follower count (log scale)",
    "has_image":             "Contains image",
    "caption_len":           "Caption length",
}


# ---------------------------------------------------------------------------
# Synthetic Dataset 2 generator (used when parquet files are absent)
# ---------------------------------------------------------------------------


def _generate_synthetic_dataset2(
    n_posts: int = 300,
    seed: int = 42,
) -> List[PostIn]:
    """
    Generate a synthetic Dataset 2 approximation with 16 brands.
    Timestamps span 2024-01-01 → 2024-06-01 (sorted chronologically).
    """
    rng = random.Random(seed)
    base = datetime(2024, 1, 1, 9, 0, 0)
    posts: List[PostIn] = []

    sample_texts = [
        "Just launched our newest collection. Are you ready? 🔥 #NewDrop",
        "Innovation is not a destination, it's a journey. Stay curious.",
        "Big things are coming. You won't want to miss this. 👀",
        "When passion meets purpose, extraordinary things happen.",
        "Your weekend deserves the best. Treat yourself. ✨",
        "We heard you. We listened. Here's what's next.",
        "Community first. Always. 🙌 #Together",
        "Behind every great product is an even greater team.",
        "This is not just a product. It's a movement.",
        "Real stories. Real people. Real impact. 💪",
    ]

    cumulative_gap = timedelta(0)
    for i in range(n_posts):
        brand = rng.choice(DATASET2_BRANDS)
        gap_hours = rng.expovariate(1 / 4)          # avg 4 h between posts
        cumulative_gap += timedelta(hours=gap_hours)
        ts = base + cumulative_gap

        n_hashtags = rng.randint(0, 5)
        n_mentions = rng.randint(0, 3)

        posts.append(PostIn(
            text_content=rng.choice(sample_texts),
            brand_name=brand,
            mentions=[f"@user{rng.randint(1000,9999)}" for _ in range(n_mentions)],
            hashtags=[f"tag{rng.randint(1,50)}" for _ in range(n_hashtags)],
            has_image=rng.random() > 0.3,
            followers_count=rng.randint(50_000, 10_000_000),
            timestamp=ts,
            hook_score=round(rng.uniform(0.1, 0.95), 3),
            style_composite_score=round(rng.uniform(-0.8, 0.8), 3),
            collab_score=round(rng.uniform(0.0, 0.7), 3),
        ))

    posts.sort(key=lambda p: p.timestamp)
    return posts


def _try_load_dataset2_from_parquet() -> Optional[List[PostIn]]:
    """
    Try loading Dataset 2 in priority order:
      1. Processed parquet feature files (Component 1 output)
      2. Raw cleaned_social_media_dataset1.csv (scraped X/Twitter data)
      3. Returns None → caller falls back to synthetic generator
    """
    try:
        import pandas as pd  # type: ignore

        # ── Priority 1: processed parquet files ────────────────────────────
        parquet_paths = [
            os.path.join("data", "processed", "features", "train_features.parquet"),
            os.path.join("data", "processed", "features", "val_features.parquet"),
            os.path.join("data", "train_features.parquet"),
            os.path.join("data", "val_features.parquet"),
        ]
        frames = [pd.read_parquet(p) for p in parquet_paths if os.path.exists(p)]

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df = df.sort_values("timestamp") if "timestamp" in df.columns else df
            posts: List[PostIn] = []
            for _, row in df.iterrows():
                posts.append(PostIn(
                    text_content=str(row.get("text_content", row.get("caption", ""))),
                    brand_name=str(row.get("brand_name", row.get("brand", "unknown"))),
                    mentions=list(row.get("mentions", [])) if hasattr(row.get("mentions", []), "__iter__") else [],
                    hashtags=list(row.get("hashtags", [])) if hasattr(row.get("hashtags", []), "__iter__") else [],
                    has_image=bool(row.get("has_image", False)),
                    followers_count=int(row.get("followers_count", row.get("followers", 10_000))),
                    timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime() if "timestamp" in row else datetime.utcnow(),
                    hook_score=float(row["hook_score"]) if "hook_score" in row else None,
                    style_composite_score=float(row["style_composite_score"]) if "style_composite_score" in row else None,
                    collab_score=float(row["collab_score"]) if "collab_score" in row else None,
                ))
            logger.info("Loaded %d posts from processed parquet files.", len(posts))
            return posts

    except Exception as exc:
        logger.info("Parquet load failed (%s) — trying CSV fallback.", exc)

    # ── Priority 2: raw CSV (cleaned_social_media_dataset1.csv) ────────────
    try:
        import pandas as pd  # type: ignore

        csv_candidates = [
            os.path.join("data", "raw", "cleaned_social_media_dataset1.csv"),
            os.path.join("..", "data", "raw", "cleaned_social_media_dataset1.csv"),
        ]
        csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
        if csv_path is None:
            return None

        df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)

        # Sort by date ascending so replay is chronological
        if "date" in df.columns:
            df["_ts"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        else:
            df["_ts"] = datetime(2024, 1, 1) + pd.to_timedelta(df.index * 4, unit="h")

        # Sample at most 500 rows for replay speed
        if len(df) > 500:
            df = df.sample(n=500, random_state=42).sort_values("_ts").reset_index(drop=True)

        posts_csv: List[PostIn] = []
        for _, row in df.iterrows():
            caption_raw = str(row.get("caption", "") or "")
            # Strip zero-width spaces and other control chars
            caption = "".join(ch for ch in caption_raw if ch.isprintable() or ch in " \n")
            if not caption.strip():
                caption = f"{row.get('brand', 'Brand')} post #{_}"

            # Parse mentions / hashtags from caption
            import re
            mentions = re.findall(r"@[A-Za-z0-9_]+", caption)
            hashtags = re.findall(r"#[A-Za-z0-9_]+", caption)

            followers = int(float(row.get("followers", 0) or 0))
            if followers < 1:
                followers = 10_000

            # Derive hook_score from engagement_rate if available
            er = float(row.get("engagement_rate", 0) or 0)
            hook = min(0.95, max(0.05, er * 5.0)) if er > 0 else None

            posts_csv.append(PostIn(
                text_content=caption[:2000],
                brand_name=str(row.get("brand", "Brand"))[:64],
                mentions=mentions[:10],
                hashtags=hashtags[:10],
                has_image=bool(int(row.get("has_image", 0) or 0)),
                followers_count=followers,
                timestamp=row["_ts"].to_pydatetime(),
                hook_score=round(hook, 3) if hook else None,
            ))

        logger.info(
            "Loaded %d posts from cleaned_social_media_dataset1.csv.", len(posts_csv)
        )
        return posts_csv

    except Exception as exc:
        logger.warning("CSV fallback load failed (%s) — using synthetic stub.", exc)
        return None


# ---------------------------------------------------------------------------
# Model stub — replaced by real Component 3 model at integration
# ---------------------------------------------------------------------------


def _stub_predict(post: PostIn, rng: random.Random) -> EngagementPrediction:
    followers_log = math.log1p(post.followers_count)
    hook   = post.hook_score if post.hook_score is not None else 0.5
    collab = post.collab_score or 0.3
    image_bonus = 0.3 if post.has_image else 0.0

    ts = post.timestamp
    if isinstance(ts, str):
        try:
            from datetime import datetime as _dt
            ts = _dt.fromisoformat(ts.replace("Z", "+00:00"))
        except Exception:
            ts = None
    hour_of_day = ts.hour if ts else 12
    time_bonus = (0.2 if 9 <= hour_of_day <= 12 else
                  0.15 if 17 <= hour_of_day <= 20 else
                  -0.1 if 0 <= hour_of_day <= 5 else 0.0)

    base = 0.5 * followers_log * hook + collab * 0.8 + image_bonus + time_bonus

    # Deterministic seed from ALL user-controllable inputs
    ts_bucket = (ts.hour * 60 + (ts.minute if ts else 0)) // 30 if ts else 0
    _seed = int(hashlib.md5(
        f"{post.text_content[:80]}:{post.brand_name}:{post.followers_count}"
        f":{round(hook, 2)}:{post.has_image}:{ts_bucket}".encode()
    ).hexdigest(), 16) % (2 ** 31)
    _det = random.Random(_seed)

    noise        = _det.gauss(0, 0.05)
    likes_log    = max(0.0, base + noise + _det.gauss(0, 0.03))
    reposts_log  = max(0.0, likes_log * 0.6 + _det.gauss(0, 0.02))
    comments_log = max(0.0, likes_log * 0.4 + _det.gauss(0, 0.02))
    er_log       = max(0.0, (likes_log + reposts_log + comments_log) / 3.0)

    curve  = _det.choices(_CURVE_SHAPES, weights=_CURVE_WEIGHTS, k=1)[0]
    adj    = _CURVE_ADJ[curve]
    er_adj = er_log * (1.0 + adj)

    conf      = min(0.95, max(0.35, _det.uniform(0.4, 0.85)))
    half_band = er_adj * (1.0 - conf) * 0.5

    return EngagementPrediction(
        brand_name=post.brand_name,
        likes_log=round(likes_log, 4),
        reposts_log=round(reposts_log, 4),
        comments_log=round(comments_log, 4),
        engagement_rate_log=round(er_adj, 4),
        engagement_1h=round(er_adj * 0.25, 4),
        engagement_6h=round(er_adj * 0.60, 4),
        engagement_30d=round(er_adj, 4),
        curve_shape=curve,
        curve_adjustment_pct=round(adj * 100, 1),
        confidence=round(conf, 3),
        confidence_low=round(er_adj - half_band, 4),
        confidence_high=round(er_adj + half_band, 4),
    )


def _stub_shap(pred: EngagementPrediction, post: PostIn, rng: random.Random) -> SHAPExplanation:
    """
    Stub SHAP explanation.
    Replace with: from model.shap_explainer import SHAPExplainer
    """
    features = list(_SHAP_FEATURE_LABELS.keys())
    rng.shuffle(features)
    top6 = features[:6]

    contributions = sorted(
        [rng.gauss(0, 0.08) for _ in range(6)],
        key=abs, reverse=True
    )
    total_abs = sum(abs(c) for c in contributions) or 1.0

    shap_features = [
        SHAPFeature(
            rank=i + 1,
            feature_name=feat,
            contribution=round(contributions[i], 4),
            contribution_pct=round(abs(contributions[i]) / total_abs * 100, 1),
            direction="positive" if contributions[i] >= 0 else "negative",
            readable_label=_SHAP_FEATURE_LABELS.get(feat, feat),
        )
        for i, feat in enumerate(top6)
    ]

    return SHAPExplanation(
        brand_name=post.brand_name,
        predicted_at=pred.predicted_at,
        engagement_rate_log=pred.engagement_rate_log,
        top_features=shap_features,
        base_value=round(pred.engagement_rate_log * 0.7, 4),
    )


# ---------------------------------------------------------------------------
# Alert detection
# ---------------------------------------------------------------------------


def _check_alerts(
    post: PostIn,
    pred: EngagementPrediction,
    brand_baselines: Dict[str, float],
    rng: random.Random,
) -> List[dict]:
    """
    Return list of alert dicts to be persisted + broadcast.
    Real implementation uses Agent 2 & 3 signals; this is a faithful stub.
    """
    alerts = []
    baseline = brand_baselines.get(post.brand_name, 1.0)

    # VIRAL_ALERT — velocity > 3× baseline (simulated by high engagement_rate_log)
    if pred.engagement_rate_log > baseline * 3.0:
        alerts.append({
            "alert_type": AlertType.VIRAL_ALERT,
            "severity": "critical",
            "message": (
                f"🔴 VIRAL ALERT: {post.brand_name} post velocity "
                f"{pred.engagement_rate_log:.2f} vs baseline {baseline:.2f} "
                f"({pred.engagement_rate_log/max(baseline,0.01):.1f}× surge)"
            ),
            "metadata": {
                "engagement_rate_log": pred.engagement_rate_log,
                "baseline": baseline,
                "multiplier": round(pred.engagement_rate_log / max(baseline, 0.01), 2),
            },
        })

    # STYLE_MISMATCH — spike-and-die with high hook but low comments
    if (
        pred.curve_shape == CurveShape.SPIKE_AND_DIE
        and (post.hook_score or 0.5) > 0.7
        and pred.comments_log < pred.likes_log * 0.3
    ):
        alerts.append({
            "alert_type": AlertType.STYLE_MISMATCH,
            "severity": "warning",
            "message": (
                f"⚠️ STYLE MISMATCH: {post.brand_name} hook is strong "
                f"but audience not engaging in comments — check relatability."
            ),
            "metadata": {"curve_shape": pred.curve_shape.value, "hook_score": post.hook_score},
        })

    # CASCADE — viral + high collab_score
    if (
        pred.curve_shape == CurveShape.VIRAL_BREAKOUT
        and (post.collab_score or 0.0) > 0.5
    ):
        alerts.append({
            "alert_type": AlertType.CASCADE,
            "severity": "info",
            "message": (
                f"📢 CASCADE: {post.brand_name} collab post entering repost chain "
                f"(collab_score={post.collab_score:.2f})."
            ),
            "metadata": {"collab_score": post.collab_score, "curve": pred.curve_shape.value},
        })

    # CLASH — random 5% chance, simulates competitor posting same hashtag
    if rng.random() < 0.05 and post.hashtags:
        competitor = rng.choice([b for b in DATASET2_BRANDS if b != post.brand_name])
        tag = rng.choice(post.hashtags)
        alerts.append({
            "alert_type": AlertType.CLASH,
            "severity": "warning",
            "message": (
                f"⚡ CLASH: {competitor} posted #{tag} 40 min ago — "
                f"attention is splitting. Consider delaying repost."
            ),
            "metadata": {"competitor": competitor, "hashtag": tag},
        })

    return alerts


# ---------------------------------------------------------------------------
# Bayesian weight blender (simplified Agent 4 weights)
# ---------------------------------------------------------------------------


def _compute_weights(minutes_elapsed: float) -> tuple[float, float, float]:
    """
    α(t) = pre-publish weight (decays as live data arrives)
    β(t) = early velocity weight (peaks at T+30 min)
    γ(t) = live signals weight (grows to 0.90 by T=360 min)

    At T=0:   α=1.0, β=0.0, γ=0.0
    At T=30:  α=0.5, β=0.4, γ=0.1
    At T=360: α=0.1, β=0.0, γ=0.9
    """
    t = min(minutes_elapsed, 360.0)
    gamma = min(0.90, t / 360.0 * 0.90)
    beta  = max(0.0, 0.40 * math.sin(math.pi * min(t, 60) / 60.0))
    alpha = max(0.10, 1.0 - beta - gamma)
    total = alpha + beta + gamma
    return round(alpha/total, 3), round(beta/total, 3), round(gamma/total, 3)


# ---------------------------------------------------------------------------
# Replay Engine
# ---------------------------------------------------------------------------


class ReplayEngine:
    """
    Chronological Dataset 2 replay engine for expo demo.

    Usage
    -----
    engine = ReplayEngine()
    await engine.start(config)
    state  = engine.get_state()
    await engine.pause()
    await engine.resume()
    await engine.stop()
    """

    def __init__(self) -> None:
        self._task: Optional[asyncio.Task] = None
        self._state = ReplayState(
            status=ReplayStatus.IDLE, dataset="dataset2", speed=1.0, loop=False
        )
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._stop_event  = asyncio.Event()
        self._lock = asyncio.Lock()
        self._rng  = random.Random(42)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start(self, config: ReplayConfig) -> bool:
        async with self._lock:
            if self._state.status == ReplayStatus.RUNNING:
                return False

            posts = _try_load_dataset2_from_parquet() or _generate_synthetic_dataset2(
                n_posts=300, seed=42
            )

            # Apply brand filter
            if config.brand_filter:
                posts = [p for p in posts if p.brand_name in config.brand_filter]

            # Apply start offset
            if config.start_offset_seconds > 0 and posts:
                cutoff = posts[0].timestamp + timedelta(seconds=config.start_offset_seconds)
                posts = [p for p in posts if p.timestamp >= cutoff]

            if not posts:
                raise ValueError("No posts match the given filters / offset.")

            self._stop_event.clear()
            self._pause_event.set()
            self._state = ReplayState(
                status=ReplayStatus.RUNNING,
                dataset=config.dataset,
                speed=config.speed,
                loop=config.loop,
                brand_filter=config.brand_filter,
                ticks_total=len(posts),
            )
            self._task = asyncio.create_task(
                self._run(posts, config), name="repa-replay"
            )

        await self._sync_state()
        logger.info(
            "Replay started — dataset=%s posts=%d speed=%.1fx brands=%s",
            config.dataset, len(posts), config.speed,
            config.brand_filter or "all",
        )
        return True

    async def pause(self) -> None:
        async with self._lock:
            if self._state.status == ReplayStatus.RUNNING:
                self._pause_event.clear()
                self._state.status = ReplayStatus.PAUSED
        await self._sync_state()

    async def resume(self) -> None:
        async with self._lock:
            if self._state.status == ReplayStatus.PAUSED:
                self._pause_event.set()
                self._state.status = ReplayStatus.RUNNING
        await self._sync_state()

    async def stop(self) -> None:
        async with self._lock:
            self._stop_event.set()
            self._pause_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        async with self._lock:
            self._state.status = ReplayStatus.IDLE
        await self._sync_state()

    def get_state(self) -> ReplayState:
        return self._state.model_copy()

    # ------------------------------------------------------------------
    # Internal replay loop
    # ------------------------------------------------------------------

    async def _run(self, posts: List[PostIn], config: ReplayConfig) -> None:
        import cache as _cache
        import db as _db
        import routes as _routes
        from websocket_handler import manager as _ws

        start_wall  = asyncio.get_event_loop().time()
        total       = len(posts)
        sim_start   = posts[0].timestamp      # first simulated post time
        brand_baselines: Dict[str, float] = {}   # updated rolling

        try:
            while True:
                for idx, post in enumerate(posts):
                    if self._stop_event.is_set():
                        return
                    await self._pause_event.wait()

                    # ── Predict ───────────────────────────────────────
                    pred, shap = _routes.predict_post_runtime_or_stub(post, self._rng, use_replay_rng=True)

                    # ── Persist ───────────────────────────────────────
                    post_out = await _db.insert_post(post)
                    pred.post_id = post_out.id
                    shap.post_id = post_out.id
                    await _db.insert_prediction(post_out.id, pred, shap)

                    # ── Cache ─────────────────────────────────────────
                    try:
                        await _cache.set_latest_prediction(pred)
                        await _cache.cache_prediction(post_out.id, pred)
                        await _cache.cache_shap(post_out.id, shap)
                    except Exception:
                        pass  # Redis unavailable — continue without cache

                    # Update velocity baseline (rolling mean of er_log)
                    prev = brand_baselines.get(post.brand_name, pred.engagement_rate_log)
                    brand_baselines[post.brand_name] = round(
                        prev * 0.9 + pred.engagement_rate_log * 0.1, 4
                    )

                    # ── Alerts ────────────────────────────────────────
                    alert_outs = []
                    for a in _check_alerts(post, pred, brand_baselines, self._rng):
                        fp = hashlib.sha256(
                            f"{post.brand_name}:{a['alert_type'].value}:{idx}".encode()
                        ).hexdigest()[:16]
                        is_dup = False
                        try:
                            is_dup = await _cache.is_alert_duplicate(fp)
                        except Exception:
                            pass  # Redis unavailable — allow alert through
                        if not is_dup:
                            ao = await _db.insert_alert(
                                alert_type=a["alert_type"],
                                brand_name=post.brand_name,
                                message=a["message"],
                                severity=a["severity"],
                                post_id=post_out.id,
                                metadata=a.get("metadata", {}),
                            )
                            alert_outs.append(ao)
                            await _ws.broadcast_alert(ao.model_dump())

                    # ── Bayesian weights ──────────────────────────────
                    sim_elapsed_min = (post.timestamp - sim_start).total_seconds() / 60.0
                    alpha, beta, gamma = _compute_weights(sim_elapsed_min)

                    agent_status = AgentStatus(
                        agents=[
                            AgentInfo(name=AgentName.PRE_PUBLISH, running=True, weight=alpha,
                                      last_signal="pre-publish score computed"),
                            AgentInfo(name=AgentName.VELOCITY,    running=idx > 2,  weight=beta,
                                      last_signal=f"lpm={pred.engagement_rate_log:.3f}"),
                            AgentInfo(name=AgentName.PLATFORM,    running=True, weight=gamma * 0.5,
                                      last_signal="context scan OK"),
                            AgentInfo(name=AgentName.STYLE,       running=True, weight=gamma * 0.5,
                                      last_signal=f"style={post.style_composite_score}"),
                        ],
                        alpha=alpha, beta=beta, gamma=gamma,
                        time_since_post_minutes=sim_elapsed_min,
                        active_alerts=[a.alert_type.value for a in alert_outs],
                    )
                    try:
                        await _cache.set_agent_state(agent_status)
                    except Exception:
                        pass  # Redis unavailable — WebSocket broadcast still works
                    await _ws.broadcast_agent_update(agent_status.model_dump())

                    # ── Confidence narrowing (simulated) ─────────────
                    narrowed_conf = min(0.97, pred.confidence + sim_elapsed_min * 0.001)
                    half = pred.engagement_rate_log * (1.0 - narrowed_conf) * 0.4
                    await _ws.broadcast_confidence_update(
                        post_id=post_out.id,
                        brand_name=post.brand_name,
                        confidence=round(narrowed_conf, 3),
                        low=round(pred.engagement_rate_log - half, 4),
                        high=round(pred.engagement_rate_log + half, 4),
                    )

                    # ── Replay tick broadcast ─────────────────────────
                    tick = ReplayTick(
                        tick_index=idx,
                        total_ticks=total,
                        post=post_out,
                        prediction=pred,
                        shap=shap,
                        alerts_fired=alert_outs,
                    )
                    await _ws.broadcast_replay_tick(tick.model_dump())

                    # ── Progress ──────────────────────────────────────
                    elapsed_wall = asyncio.get_event_loop().time() - start_wall
                    async with self._lock:
                        self._state.ticks_sent     = idx + 1
                        self._state.elapsed_seconds = round(elapsed_wall, 1)
                        self._state.progress_pct   = round((idx + 1) / total * 100, 1)
                        self._state.current_brand  = post.brand_name

                    if (idx + 1) % 10 == 0:
                        await self._sync_state()

                    # ── Inter-post delay ──────────────────────────────
                    if idx < total - 1:
                        next_ts   = posts[idx + 1].timestamp
                        gap_secs  = (next_ts - post.timestamp).total_seconds()
                        # Cap at 2 s — CSV timestamps can span years; at any
                        # speed the demo must remain fluid.
                        sleep_secs = min(max(0.05, gap_secs / config.speed), 2.0)
                        try:
                            await asyncio.wait_for(
                                self._stop_event.wait(), timeout=sleep_secs
                            )
                            if self._stop_event.is_set():
                                return
                        except asyncio.TimeoutError:
                            pass

                # ── End of dataset ────────────────────────────────────
                if not config.loop:
                    break
                logger.info("Replay looping dataset2.")

            async with self._lock:
                self._state.status = ReplayStatus.FINISHED
            await self._sync_state()

            from websocket_handler import manager as _ws2
            await _ws2.broadcast_system(
                f"Dataset 2 replay complete — {self._state.ticks_sent} posts processed."
            )
            logger.info("Replay finished: %d ticks.", self._state.ticks_sent)

        except asyncio.CancelledError:
            logger.info("Replay task cancelled.")
        except Exception:
            logger.exception("Replay task crashed.")
            async with self._lock:
                self._state.status = ReplayStatus.IDLE

    # ------------------------------------------------------------------
    # State sync to Redis
    # ------------------------------------------------------------------

    async def _sync_state(self) -> None:
        try:
            import cache as _cache
            await _cache.set_replay_state(self._state.model_dump())
        except Exception as exc:
            logger.debug("Replay state sync failed: %s", exc)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

engine = ReplayEngine()
