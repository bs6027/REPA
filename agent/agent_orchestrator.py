"""
agent_orchestrator.py — REPA Component 4
Central orchestrator: manages all 4 agents, drives the update cycle,
coordinates WebSocket broadcasts, and runs the expo replay engine.

Architecture:
  ┌─────────────────────────────────────────────────────┐
  │                 AgentOrchestrator                   │
  │                                                     │
  │  Agent1: PrePublishAgent  ←── post input            │
  │  Agent2: VelocityAgent    ←── live engagement poll  │
  │  Agent3: PlatformAgent    ←── competitor/news feed  │
  │  Agent4: StyleAgent       ←── comment stream        │
  │                                                     │
  │  WeightBlender ←── blends all 4 signal streams      │
  │  AlertEngine   ←── routes alerts to dashboard WS    │
  │                                                     │
  │  ReplayEngine  ←── expo demo: replay Dataset 2      │
  └─────────────────────────────────────────────────────┘

Key intervals:
  Pre-publish   : fires once on POST /predict
  Velocity poll : every 10 min (UPDATE_INTERVAL_S = 600)
  Platform scan : every 15 min (PLATFORM_INTERVAL_S = 900)
  Comment batch : every 5 min  (STYLE_INTERVAL_S = 300)
  Broadcast     : every 10 sec to all WebSocket clients (WS_INTERVAL_S = 10)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Coroutine

from agent_prepublish import PrePublishAgent, PostInput, PrepublishResult
from agent_velocity   import (
    VelocityAgent, BrandBaseline, LiveEngagementSnapshot,
    simulate_engagement_snapshots,
)
from agent_platform   import (
    PlatformAgent, ExternalPost, NewsEvent,
    make_sample_competitor_feed, make_sample_news_feed,
)
from agent_style      import (
    StyleAgent, IncomingComment, make_sample_comments,
)
from weight_blender   import WeightBlender, BlendedPrediction
from alert_engine     import (
    AlertEngine, Alert,
    build_viral_alert, build_clash_alert, build_boost_alert,
    build_style_mismatch_alert, build_stall_alert,
    build_news_spike_alert, build_algo_shift_alert,
    build_cascade_alert,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------

UPDATE_INTERVAL_S  = 600    # Velocity poll: every 10 min
PLATFORM_INTERVAL_S= 900    # Platform scan: every 15 min
STYLE_INTERVAL_S   = 300    # Comment batch: every 5 min
WS_INTERVAL_S      = 10     # WebSocket push: every 10 sec
REPLAY_SPEED       = 60.0   # 1 real second = 60 simulated seconds (1× for normal, 60× fast)


# ---------------------------------------------------------------------------
# Post session (tracks all per-post state)
# ---------------------------------------------------------------------------

@dataclass
class PostSession:
    """All live state for a single tracked post."""
    post_id: str
    brand_name: str
    started_at: datetime

    prepublish: PrepublishResult | None         = None
    velocity_agent: VelocityAgent | None        = None
    platform_agent: PlatformAgent | None        = None
    style_agent: StyleAgent | None              = None
    blender: WeightBlender | None               = None

    latest_blend: BlendedPrediction | None      = None

    # Accumulators
    cumulative_likes: int     = 0
    cumulative_reposts: int   = 0
    cumulative_comments: int  = 0
    impressions: int          = 0

    # Task handles
    _velocity_task: asyncio.Task | None  = field(default=None, repr=False)
    _platform_task: asyncio.Task | None  = field(default=None, repr=False)
    _style_task: asyncio.Task | None     = field(default=None, repr=False)

    def elapsed_minutes(self) -> float:
        return (datetime.utcnow() - self.started_at).total_seconds() / 60.0

    def to_broadcast_dict(self) -> dict:
        """Serialisable snapshot for WebSocket clients."""
        blend = self.latest_blend
        pre   = self.prepublish
        return {
            "post_id"           : self.post_id,
            "brand_name"        : self.brand_name,
            "elapsed_minutes"   : round(self.elapsed_minutes(), 1),
            "engagement_rate"   : blend.engagement_rate if blend else (pre.engagement_rate if pre else 0),
            "pred_48h"          : blend.pred_48h        if blend else (pre.pred_48h        if pre else 0),
            "confidence_pct"    : blend.confidence_pct  if blend else (pre.confidence_pct  if pre else 50),
            "confidence_low"    : blend.confidence_low  if blend else 0,
            "confidence_high"   : blend.confidence_high if blend else 0,
            "curve_shape"       : blend.curve_shape      if blend else (pre.curve_shape     if pre else "STEADY"),
            "likes_pred"        : blend.likes_pred       if blend else (pre.likes_pred      if pre else 0),
            "reposts_pred"      : blend.reposts_pred     if blend else (pre.reposts_pred    if pre else 0),
            "comments_pred"     : blend.comments_pred    if blend else (pre.comments_pred   if pre else 0),
            "cumulative_likes"  : self.cumulative_likes,
            "cumulative_reposts": self.cumulative_reposts,
            "cumulative_comments":self.cumulative_comments,
            "impressions"       : self.impressions,
            "shap_top6"         : pre.shap_top6          if pre else [],
            "counterfactuals"   : pre.counterfactual_hints if pre else [],
            "weights"           : blend.weights           if blend else {},
        }


# ---------------------------------------------------------------------------
# Broadcast callback type
# ---------------------------------------------------------------------------

BroadcastFn = Callable[[dict], Coroutine[Any, Any, None]]


# ---------------------------------------------------------------------------
# AgentOrchestrator
# ---------------------------------------------------------------------------

class AgentOrchestrator:
    """
    Top-level orchestrator for all REPA agents.

    Startup:
        orch = AgentOrchestrator(alert_engine=engine, broadcast_fn=ws_broadcast)
        await orch.startup()

        # Pre-publish:
        result = await orch.submit_post(post_input)

        # Post goes live:
        await orch.mark_post_live(post_id)

        # Feed live engagement (called by replay engine or Twitter API):
        await orch.ingest_engagement(post_id, likes, reposts, comments, impressions)

        # Feed comments:
        await orch.ingest_comments(post_id, comment_list)

        # Feed competitor/news context:
        await orch.ingest_platform_context(post_id, competitor_feed, news_feed)

        # Shutdown:
        await orch.shutdown()
    """

    def __init__(
        self,
        alert_engine: AlertEngine,
        broadcast_fn: BroadcastFn | None        = None,
        prepublish_agent: PrePublishAgent | None = None,
        brand_baselines: dict[str, BrandBaseline] | None = None,
    ):
        self._alert_engine   = alert_engine
        self._broadcast_fn   = broadcast_fn
        self._prepublish     = prepublish_agent or PrePublishAgent()   # stub mode if None
        self._baselines      = brand_baselines or {}
        self._sessions: dict[str, PostSession] = {}
        self._ws_task: asyncio.Task | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self):
        self._running = True
        self._ws_task = asyncio.ensure_future(self._ws_broadcast_loop())
        logger.info("AgentOrchestrator started.")

    async def shutdown(self):
        self._running = False
        if self._ws_task:
            self._ws_task.cancel()
        for session in self._sessions.values():
            for task in [session._velocity_task, session._platform_task, session._style_task]:
                if task and not task.done():
                    task.cancel()
        logger.info("AgentOrchestrator shut down.")

    # ------------------------------------------------------------------
    # Pre-publish
    # ------------------------------------------------------------------

    async def submit_post(self, post: PostInput) -> PrepublishResult:
        """
        Called when user submits a post for pre-publish scoring.
        Creates a new PostSession and runs Agent 1.
        """
        if not post.post_id:
            post.post_id = f"{post.brand_name}_{uuid.uuid4().hex[:8]}"

        result = await self._prepublish.predict(post)

        # Create session
        session = PostSession(
            post_id    = post.post_id,
            brand_name = post.brand_name,
            started_at = datetime.utcnow(),
            prepublish = result,
        )
        session.blender = WeightBlender(post_id=post.post_id, brand_name=post.brand_name)

        # Initial blend at T=0 (pre-publish only)
        session.latest_blend = session.blender.blend(
            elapsed_min            = 0.0,
            prepublish_er          = result.engagement_rate,
            prepublish_curve_shape = result.curve_shape,
        )

        # Initialise per-agent objects (not yet running)
        baseline = self._baselines.get(post.brand_name, BrandBaseline(brand_name=post.brand_name))
        session.velocity_agent = VelocityAgent(
            baseline               = baseline,
            prepublish_er          = result.engagement_rate,
            prepublish_curve_shape = result.curve_shape,
            post_id                = post.post_id,
            brand_name             = post.brand_name,
        )
        session.platform_agent = PlatformAgent(
            target_brand = post.brand_name,
            target_niche = self._infer_niche(post),
        )
        session.style_agent = StyleAgent(
            brand_name     = post.brand_name,
            intended_style = self._infer_intended_style(result),
        )

        self._sessions[post.post_id] = session

        logger.info(
            "PostSession created: %s | ER=%.5f | curve=%s | conf=%.1f%%",
            post.post_id, result.engagement_rate, result.curve_shape, result.confidence_pct,
        )
        return result

    # ------------------------------------------------------------------
    # Mark post live → start velocity / platform / style loops
    # ------------------------------------------------------------------

    async def mark_post_live(self, post_id: str, live_at: datetime | None = None):
        """Called when the post actually goes live. Starts live agent loops."""
        session = self._sessions.get(post_id)
        if not session:
            logger.warning("mark_post_live: unknown post_id %s", post_id)
            return

        live_at = live_at or datetime.utcnow()
        session.started_at = live_at

        if session.velocity_agent:
            session.velocity_agent.start(post_went_live_at=live_at)

        logger.info("Post %s is live at %s — starting agent loops.", post_id, live_at)

    # ------------------------------------------------------------------
    # Engagement ingestion (called by replay engine or Twitter webhook)
    # ------------------------------------------------------------------

    async def ingest_engagement(
        self,
        post_id: str,
        likes: int,
        reposts: int,
        comments: int,
        impressions: int = 0,
        captured_at: datetime | None = None,
    ):
        """
        Process a new engagement snapshot.
        Updates velocity agent → re-blends → checks alerts.
        """
        session = self._sessions.get(post_id)
        if not session or not session.velocity_agent:
            return

        captured_at = captured_at or datetime.utcnow()
        session.cumulative_likes    = likes
        session.cumulative_reposts  = reposts
        session.cumulative_comments = comments
        session.impressions         = impressions

        snapshot = LiveEngagementSnapshot(
            post_id        = post_id,
            captured_at    = captured_at,
            elapsed_minutes= session.elapsed_minutes(),
            likes          = likes,
            reposts        = reposts,
            comments       = comments,
        )

        vel_update = await session.velocity_agent.update(snapshot)

        # Dispatch velocity alert if present
        if vel_update.alert:
            atype = vel_update.alert.get("alert_type", "")
            if atype == "VIRAL_ALERT":
                self._alert_engine.fire(build_viral_alert(
                    post_id       = post_id,
                    brand_name    = session.brand_name,
                    velocity_mult = vel_update.velocity_multiplier,
                    elapsed_min   = vel_update.elapsed_minutes,
                    likes_per_min = vel_update.likes_per_min,
                ))
            elif atype == "STALL_WARNING":
                self._alert_engine.fire(build_stall_alert(
                    post_id       = post_id,
                    brand_name    = session.brand_name,
                    velocity_mult = vel_update.velocity_multiplier,
                    elapsed_min   = vel_update.elapsed_minutes,
                ))

        # Cascade detection (repost velocity suddenly spikes)
        if reposts > 0 and session.prepublish:
            baseline = self._baselines.get(session.brand_name, BrandBaseline(brand_name=session.brand_name))
            repost_vel = reposts / max(session.elapsed_minutes(), 1)
            if repost_vel > baseline.avg_reposts_per_min * 5:
                self._alert_engine.fire(build_cascade_alert(
                    post_id            = post_id,
                    brand_name         = session.brand_name,
                    reposts            = reposts,
                    influencer_reposts = max(0, reposts // 10),
                    elapsed_min        = session.elapsed_minutes(),
                ))

        # Re-blend
        await self._reblend(session, vel_update=vel_update)

    # ------------------------------------------------------------------
    # Comment ingestion
    # ------------------------------------------------------------------

    async def ingest_comments(
        self,
        post_id: str,
        comments: list[IncomingComment],
    ):
        session = self._sessions.get(post_id)
        if not session or not session.style_agent:
            return

        style_result = await session.style_agent.process_comments(
            post_id     = post_id,
            comments    = comments,
            impressions = session.impressions,
            likes       = session.cumulative_likes,
        )

        if style_result.alert:
            self._alert_engine.fire(build_style_mismatch_alert(
                post_id        = post_id,
                brand_name     = session.brand_name,
                intended_style = style_result.intended_style,
                received_style = style_result.received_style.value,
                severity_score = style_result.mismatch_severity,
                like_ratio     = style_result.like_ratio,
            ))

        # Adjust style ER signal (mismatch → small downward adjustment)
        session._style_er_adj = 0.9 if style_result.style_mismatch else 1.0
        await self._reblend(session)

    # ------------------------------------------------------------------
    # Platform context ingestion
    # ------------------------------------------------------------------

    async def ingest_platform_context(
        self,
        post_id: str,
        competitor_feed: list[ExternalPost] | None = None,
        news_feed: list[NewsEvent] | None = None,
    ):
        session = self._sessions.get(post_id)
        if not session or not session.platform_agent or not session.prepublish:
            return

        ctx = await session.platform_agent.scan(
            post_id         = post_id,
            post_text       = "",   # would pass original text in production
            post_hashtags   = [],
            competitor_feed = competitor_feed,
            news_feed       = news_feed,
        )

        # Dispatch platform alerts
        if ctx.alert:
            atype = ctx.alert.get("alert_type", "")
            if atype in ("CLASH", "COMPETITOR_POST", "ATTENTION_SPLIT"):
                self._alert_engine.fire(build_clash_alert(
                    post_id          = post_id,
                    brand_name       = session.brand_name,
                    competitor_brand = ctx.strongest_competitor or "Unknown",
                    hashtag_overlap  = ctx.competitor_similarity_score,
                    threat_score     = ctx.competitor_posts[0].get("threat_score", 0) if ctx.competitor_posts else 0,
                    age_hours        = ctx.competitor_posts[0].get("age_hours", 0) if ctx.competitor_posts else 0,
                ))
            elif atype == "NEWS_SPIKE":
                news = ctx.overlapping_news[0] if ctx.overlapping_news else {}
                self._alert_engine.fire(build_news_spike_alert(
                    post_id              = post_id,
                    brand_name           = session.brand_name,
                    headline             = news.get("headline", ""),
                    relevance            = news.get("relevance", 0),
                    predicted_adjustment = ctx.prediction_adjustment,
                ))
            elif atype == "ALGO_SHIFT":
                self._alert_engine.fire(build_algo_shift_alert(
                    post_id    = post_id,
                    brand_name = session.brand_name,
                    er_delta   = ctx.platform_er_delta,
                ))

        # Store platform adjustment for blend
        session._platform_adj = ctx.prediction_adjustment
        await self._reblend(session)

    # ------------------------------------------------------------------
    # Re-blend (called after any agent update)
    # ------------------------------------------------------------------

    async def _reblend(self, session: PostSession, vel_update=None):
        if not session.blender or not session.prepublish:
            return

        vel_er     = vel_update.updated_engagement_rate if vel_update else None
        vel_mult   = vel_update.velocity_multiplier     if vel_update else 1.0
        vel_curve  = vel_update.revised_curve_shape     if vel_update else session.prepublish.curve_shape

        platform_adj = getattr(session, "_platform_adj", 1.0)
        style_adj    = getattr(session, "_style_er_adj", 1.0)

        pre = session.prepublish

        blend = session.blender.blend(
            elapsed_min            = session.elapsed_minutes(),
            prepublish_er          = pre.engagement_rate,
            velocity_er            = vel_er,
            platform_adjustment    = platform_adj,
            style_er_adjustment    = style_adj,
            prepublish_curve_shape = pre.curve_shape,
            velocity_curve_shape   = vel_curve,
            velocity_mult          = vel_mult,
            style_mismatch         = getattr(session.style_agent, "_all_analyses", None) is not None
                                     and len(getattr(session.style_agent, "_all_analyses", [])) > 0
                                     and getattr(
                                         session.style_agent.process_comments.__doc__, "__wrapped__", None
                                     ) is None,
            likes_pred             = pre.likes_pred,
            reposts_pred           = pre.reposts_pred,
            comments_pred          = pre.comments_pred,
        )
        session.latest_blend = blend

    # ------------------------------------------------------------------
    # WebSocket broadcast loop
    # ------------------------------------------------------------------

    async def _ws_broadcast_loop(self):
        """Push prediction updates to all connected WebSocket clients every 10s."""
        while self._running:
            try:
                await asyncio.sleep(WS_INTERVAL_S)
                if not self._broadcast_fn:
                    continue
                for session in list(self._sessions.values()):
                    payload = {
                        "type"    : "prediction_update",
                        "data"    : session.to_broadcast_dict(),
                        "alerts"  : self._alert_engine.ticker_payload(session.post_id),
                        "ts"      : datetime.utcnow().isoformat(),
                    }
                    await self._broadcast_fn(payload)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("WS broadcast error: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_session(self, post_id: str) -> PostSession | None:
        return self._sessions.get(post_id)

    def all_sessions(self) -> list[PostSession]:
        return list(self._sessions.values())

    def latest_prediction(self, post_id: str) -> dict | None:
        session = self._sessions.get(post_id)
        return session.to_broadcast_dict() if session else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_niche(post: PostInput) -> list[str]:
        """Rough niche inference from hashtags."""
        return [h.lower() for h in post.hashtags[:5]]

    @staticmethod
    def _infer_intended_style(result: PrepublishResult) -> str:
        """
        Infer intended style from SHAP top feature.
        Falls back to "aspirational".
        """
        for entry in result.shap_top6:
            fname = entry.get("feature", "")
            if "style_axis" in fname:
                if entry.get("shap_value", 0) > 0:
                    return "aspirational"
                else:
                    return "relatable"
        return "aspirational"


# ---------------------------------------------------------------------------
# Replay Engine (expo demo: replays Dataset 2 chronologically)
# ---------------------------------------------------------------------------

class ReplayEngine:
    """
    Drives the orchestrator in demo mode by replaying Dataset 2 posts
    in chronological order at an accelerated clock speed.

    Usage:
        replay = ReplayEngine(orchestrator, posts_df, speed=60.0)
        await replay.run()   # blocks; broadcasts updates to WebSocket clients
    """

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        brand_name: str = "Nike",
        n_posts: int = 5,
        speed: float = REPLAY_SPEED,
    ):
        self.orchestrator = orchestrator
        self.brand_name   = brand_name
        self.n_posts      = n_posts
        self.speed        = speed

    async def run(self):
        """Generate synthetic posts and replay them with live-feel timing."""
        logger.info(
            "ReplayEngine starting: %d posts for %s at %.0f× speed",
            self.n_posts, self.brand_name, self.speed,
        )

        baseline = BrandBaseline(
            brand_name          = self.brand_name,
            avg_likes_per_min   = 15.0,
            avg_reposts_per_min = 4.0,
            avg_comments_per_min= 2.0,
            followers           = 5_200_000,
        )

        curve_shapes = ["STEADY", "VIRAL_BREAKOUT", "SLOW_BURN", "SPIKE_AND_DIE"]

        for i in range(self.n_posts):
            curve = curve_shapes[i % len(curve_shapes)]
            post  = PostInput(
                brand_name   = self.brand_name,
                text_content = self._sample_caption(i),
                has_image    = i % 2 == 0,
                hashtags     = [self.brand_name, "Running", f"Post{i+1}"],
                followers    = 5_200_000,
                timestamp    = datetime.utcnow(),
                post_id      = f"{self.brand_name.lower()}_replay_{i:03d}",
            )

            logger.info("=== Replaying post %d/%d: %s ===", i+1, self.n_posts, post.post_id)

            # Pre-publish score
            await self.orchestrator.submit_post(post)
            await self.orchestrator.mark_post_live(post.post_id)

            # Simulate 6 engagement updates (every 10 real seconds → 10 min simulated)
            snapshots = simulate_engagement_snapshots(
                post_id    = post.post_id,
                brand      = baseline,
                curve_shape= curve,
                live_at    = datetime.utcnow(),
                n_steps    = 6,
            )

            for snap in snapshots:
                interval = UPDATE_INTERVAL_S / self.speed
                await asyncio.sleep(interval)

                await self.orchestrator.ingest_engagement(
                    post_id    = post.post_id,
                    likes      = snap.likes,
                    reposts    = snap.reposts,
                    comments   = snap.comments,
                    impressions= snap.likes * 20,
                    captured_at= snap.captured_at,
                )

                # Feed synthetic comments every other update
                if snap.elapsed_minutes % 20 == 0:
                    sample_comments = make_sample_comments(
                        post.post_id,
                        style = "relatable" if i % 3 == 0 else "aspirational",
                        n=15,
                    )
                    await self.orchestrator.ingest_comments(post.post_id, sample_comments)

                # Feed platform context once
                if snap.elapsed_minutes == 20.0:
                    await self.orchestrator.ingest_platform_context(
                        post.post_id,
                        competitor_feed = make_sample_competitor_feed(post.hashtags),
                        news_feed       = make_sample_news_feed() if i % 2 == 0 else [],
                    )

            # Small gap between posts
            await asyncio.sleep(2.0)

        logger.info("ReplayEngine finished %d posts.", self.n_posts)

    @staticmethod
    def _sample_caption(i: int) -> str:
        captions = [
            "Just do it. New collection dropping this Friday. Are you ready? #Nike #Running #NewDrop",
            "Every champion was once a contender who refused to give up. #Motivation #Nike",
            "Your only limit is you. Our new gear pushes boundaries. #PushYourLimits",
            "Running is not just a sport — it's a lifestyle. #NikeRunning #Community",
            "This season, run like you mean it. Introducing the AirMax 2025. #NikeAir",
        ]
        return captions[i % len(captions)]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

async def run_demo(brand: str, n_posts: int, speed: float):
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt = "%H:%M:%S",
    )

    from alert_engine import AlertEngine

    # ── Simple console broadcast (replaces WebSocket in standalone mode) ──
    async def console_broadcast(payload: dict):
        session_data = payload.get("data", {})
        alerts       = payload.get("alerts", [])
        print(
            f"\n[WS PUSH] {payload['data']['brand_name']} | "
            f"T+{session_data['elapsed_minutes']:.0f}min | "
            f"ER={session_data['engagement_rate']:.5f} | "
            f"conf={session_data['confidence_pct']:.1f}% | "
            f"shape={session_data['curve_shape']} | "
            f"alerts={len(alerts)}"
        )
        for a in alerts:
            print(f"  🔔 [{a['severity']:8}] {a['message'][:80]}")

    engine = AlertEngine(cooldown_minutes=5)
    orch   = AgentOrchestrator(
        alert_engine = engine,
        broadcast_fn = console_broadcast,
    )

    await orch.startup()

    print("\n" + "="*60)
    print("  REPA — Real-Time Engagement Prediction Agent")
    print("  Component 4: Orchestrator + Replay Demo")
    print("="*60 + "\n")

    replay = ReplayEngine(
        orchestrator = orch,
        brand_name   = brand,
        n_posts      = n_posts,
        speed        = speed,
    )

    try:
        await replay.run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        await orch.shutdown()

    print("\n=== Session Summary ===")
    for session in orch.all_sessions():
        blend = session.latest_blend
        print(
            f"  {session.post_id:<30} | "
            f"ER={blend.engagement_rate:.5f} | "
            f"conf={blend.confidence_pct:.1f}% | "
            f"shape={blend.curve_shape}"
        )

    print("\n=== Alert Log ===")
    for a in engine.alert_log():
        print(f"  [{a['severity']:8}] {a['alert_type']:<20} — {a['message'][:70]}")


async def run_service(pulse_seconds: float = 30.0):
    """Persistent orchestrator service mode (runs until interrupted)."""
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt = "%H:%M:%S",
    )

    from alert_engine import AlertEngine

    async def console_broadcast(payload: dict):
        # Keep service mode logs concise; detailed payloads still flow through orchestrator.
        data = payload.get("data", {})
        logger.info(
            "Service push: brand=%s post=%s ER=%.5f conf=%.1f%% shape=%s alerts=%d",
            data.get("brand_name", "unknown"),
            data.get("post_id", "unknown"),
            float(data.get("engagement_rate", 0.0)),
            float(data.get("confidence_pct", 0.0)),
            data.get("curve_shape", "UNKNOWN"),
            len(payload.get("alerts", [])),
        )

    engine = AlertEngine(cooldown_minutes=5)
    orch = AgentOrchestrator(
        alert_engine=engine,
        broadcast_fn=console_broadcast,
    )

    await orch.startup()
    logger.info("Agent service mode started. Press Ctrl+C to stop.")

    try:
        while True:
            await asyncio.sleep(pulse_seconds)
            logger.info(
                "Service heartbeat: active_sessions=%d alerts_logged=%d",
                len(orch.all_sessions()),
                len(engine.alert_log()),
            )
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Agent service mode stopping...")
    finally:
        await orch.shutdown()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="REPA Component 4 — Agent Orchestrator")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--service", action="store_true", help="Run persistent service mode")
    mode.add_argument("--demo", action="store_true", help="Run finite replay demo mode (default)")
    parser.add_argument("--brand", type=str, default="Nike", help="Brand for demo replay")
    parser.add_argument("--n-posts", type=int, default=3, help="Number of posts in demo replay")
    parser.add_argument("--speed", type=float, default=120.0, help="Replay speed multiplier in demo")
    parser.add_argument("--pulse-seconds", type=float, default=30.0, help="Heartbeat interval in service mode")
    return parser.parse_args()


async def main():
    args = _parse_args()
    if args.service:
        await run_service(pulse_seconds=args.pulse_seconds)
        return
    await run_demo(brand=args.brand, n_posts=args.n_posts, speed=args.speed)


if __name__ == "__main__":
    asyncio.run(main())