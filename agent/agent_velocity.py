"""
agent_velocity.py — REPA Component 4, Agent 2
Early velocity detection + re-prediction.

Responsibilities:
  • Watch first 30 min of real engagement after post goes live
  • Compute likes-per-minute vs brand baseline every 10 min
  • Fire VIRAL_ALERT when velocity > 3× baseline
  • Re-predict updated 48h forecast with narrowing confidence band
  • Expose async update() consumed by the orchestrator every 10 min
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums and constants
# ---------------------------------------------------------------------------

class VelocitySignal(str, Enum):
    NORMAL        = "NORMAL"
    WARMING_UP    = "WARMING_UP"        # 1.5–2× baseline
    ACCELERATING  = "ACCELERATING"      # 2–3× baseline
    VIRAL_ALERT   = "VIRAL_ALERT"       # > 3× baseline
    STALLING      = "STALLING"          # < 0.5× baseline


VIRAL_THRESHOLD    = 3.0    # velocity multiplier vs brand baseline
STALL_THRESHOLD    = 0.5
WARM_THRESHOLD     = 1.5
ACCEL_THRESHOLD    = 2.0

UPDATE_INTERVAL_S  = 600    # 10 min in seconds
WINDOW_MINUTES     = 30     # first 30 min is the detection window


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class LiveEngagementSnapshot:
    """Real (or replayed) engagement counts at a point in time."""
    post_id: str
    captured_at: datetime
    elapsed_minutes: float     # minutes since post went live

    likes: int = 0
    reposts: int = 0
    comments: int = 0

    @property
    def total_interactions(self) -> int:
        return self.likes + self.reposts + self.comments


@dataclass
class BrandBaseline:
    """Rolling brand engagement baseline — fed in from temporal_features / DB."""
    brand_name: str
    avg_likes_per_min: float     = 0.5
    avg_reposts_per_min: float   = 0.1
    avg_comments_per_min: float  = 0.05
    rolling_5post_er: float      = 0.03    # last-5-post avg engagement rate
    followers: int               = 10_000


@dataclass
class VelocityUpdate:
    """Structured output from VelocityAgent.update()."""
    post_id: str
    brand_name: str
    snapshot_time: datetime
    elapsed_minutes: float

    # Raw velocity
    likes_per_min: float         = 0.0
    velocity_multiplier: float   = 1.0    # vs brand baseline

    # Signal
    signal: VelocitySignal       = VelocitySignal.NORMAL

    # Re-prediction
    updated_engagement_rate: float = 0.0
    updated_pred_48h: float       = 0.0
    confidence_pct: float         = 50.0
    confidence_low: float         = 0.0
    confidence_high: float        = 0.0

    # Curve shape revision (may change as velocity comes in)
    revised_curve_shape: str      = "STEADY"

    # History (list of (elapsed_min, likes_per_min) tuples)
    velocity_history: list[tuple[float, float]] = field(default_factory=list)

    # Alert payload (None if no alert)
    alert: dict | None           = None


# ---------------------------------------------------------------------------
# Confidence updater
# ---------------------------------------------------------------------------

def _update_confidence(elapsed_min: float, velocity_mult: float) -> float:
    """
    Confidence grows as more live data arrives.
    At T=0  → ~45%  (pre-publish baseline)
    At T=30 → ~75%
    At T=6h → ~90%

    Additional boost when velocity is clearly directional (not hovering around 1×).
    """
    # Time component: logistic growth from 45 → 95 over 360 min
    time_conf = 45.0 + 50.0 * (elapsed_min / (elapsed_min + 60.0))

    # Directional bonus: if velocity is clearly viral or stalling, we know more
    directional_bonus = 0.0
    if velocity_mult >= VIRAL_THRESHOLD or velocity_mult <= STALL_THRESHOLD:
        directional_bonus = 8.0

    return min(97.0, time_conf + directional_bonus)


# ---------------------------------------------------------------------------
# Curve shape reviser
# ---------------------------------------------------------------------------

def _revise_curve_shape(
    elapsed_min: float,
    velocity_mult: float,
    original_shape: str,
) -> str:
    """
    Update curve shape prediction based on observed velocity.
    Early high velocity → may revise to VIRAL_BREAKOUT.
    Early low velocity  → may revise to SPIKE_AND_DIE or SLOW_BURN.
    """
    if elapsed_min < 5:
        return original_shape   # too early to revise

    if velocity_mult >= VIRAL_THRESHOLD:
        return "VIRAL_BREAKOUT"
    if velocity_mult <= STALL_THRESHOLD and elapsed_min >= 10:
        return "SPIKE_AND_DIE" if original_shape == "STEADY" else "SLOW_BURN"
    if WARM_THRESHOLD <= velocity_mult < ACCEL_THRESHOLD:
        return "STEADY"
    return original_shape


# ---------------------------------------------------------------------------
# Engagement re-predictor (Bayesian-ish blending)
# ---------------------------------------------------------------------------

def _repredict(
    prepublish_er: float,
    current_likes: int,
    followers: int,
    elapsed_min: float,
    velocity_mult: float,
) -> tuple[float, float]:
    """
    Blend pre-publish prediction with observed velocity to produce an
    updated 48h engagement rate prediction.

    Returns (updated_er_log, updated_pred_48h_log).

    Blending weight: live signal grows from 0 → 90% over first 6 hours.
    """
    alpha = elapsed_min / (elapsed_min + 60.0)   # 0 at t=0, ~0.9 at t=6h

    # Simple extrapolation: observed likes so far × growth factor
    if elapsed_min > 0 and followers > 0:
        observed_rate = current_likes / followers
        # Scale observed to 48h using velocity-aware multiplier
        # Typical 48h accumulation is ~15× the first 30-min if normal velocity
        growth_factor = 15.0 * (velocity_mult ** 0.4)   # dampened power law
        extrapolated_48h_er = observed_rate * growth_factor
        live_er_log = float(np.log1p(np.clip(extrapolated_48h_er, 0, 10)))
    else:
        live_er_log = prepublish_er

    # Blend
    blended = (1 - alpha) * prepublish_er + alpha * live_er_log
    pred_48h = blended * (velocity_mult ** 0.2)   # small boost/penalty from velocity

    return round(blended, 4), round(pred_48h, 4)


# ---------------------------------------------------------------------------
# VelocityAgent
# ---------------------------------------------------------------------------

class VelocityAgent:
    """
    Agent 2 — Early velocity detector.

    Lifecycle:
        agent = VelocityAgent(brand_baseline, prepublish_result)
        agent.start(post_went_live_at=datetime.utcnow())

        # Called by orchestrator every 10 min
        snapshot = LiveEngagementSnapshot(...)
        update = await agent.update(snapshot)

        # Orchestrator checks update.signal and update.alert
    """

    def __init__(
        self,
        baseline: BrandBaseline,
        prepublish_er: float,
        prepublish_curve_shape: str = "STEADY",
        post_id: str = "",
        brand_name: str = "",
    ):
        self.baseline              = baseline
        self.prepublish_er         = prepublish_er
        self.prepublish_curve_shape = prepublish_curve_shape
        self.post_id               = post_id
        self.brand_name            = brand_name

        self._live_at: datetime | None = None
        self._snapshots: list[LiveEngagementSnapshot] = []
        self._velocity_history: list[tuple[float, float]] = []
        self._peak_signal: VelocitySignal = VelocitySignal.NORMAL
        self._alert_fired: bool = False

    # ------------------------------------------------------------------
    def start(self, post_went_live_at: datetime | None = None):
        self._live_at = post_went_live_at or datetime.utcnow()
        logger.info("[%s] VelocityAgent started at %s", self.post_id, self._live_at)

    # ------------------------------------------------------------------
    def _elapsed_minutes(self, snapshot: LiveEngagementSnapshot) -> float:
        if self._live_at is None:
            return 0.0
        delta = snapshot.captured_at - self._live_at
        return max(0.0, delta.total_seconds() / 60.0)

    # ------------------------------------------------------------------
    def _compute_velocity(self, snapshot: LiveEngagementSnapshot, elapsed_min: float) -> float:
        """Likes per minute since post went live."""
        if elapsed_min <= 0:
            return 0.0
        return snapshot.likes / max(elapsed_min, 0.1)

    # ------------------------------------------------------------------
    def _classify_signal(self, velocity_mult: float) -> VelocitySignal:
        if velocity_mult >= VIRAL_THRESHOLD:
            return VelocitySignal.VIRAL_ALERT
        if velocity_mult >= ACCEL_THRESHOLD:
            return VelocitySignal.ACCELERATING
        if velocity_mult >= WARM_THRESHOLD:
            return VelocitySignal.WARMING_UP
        if velocity_mult <= STALL_THRESHOLD:
            return VelocitySignal.STALLING
        return VelocitySignal.NORMAL

    # ------------------------------------------------------------------
    def _build_alert(
        self,
        signal: VelocitySignal,
        velocity_mult: float,
        snapshot: LiveEngagementSnapshot,
        elapsed_min: float,
    ) -> dict | None:
        """Build alert payload when signal crosses threshold."""
        if signal == VelocitySignal.VIRAL_ALERT and not self._alert_fired:
            self._alert_fired = True
            return {
                "alert_type": "VIRAL_ALERT",
                "post_id": self.post_id,
                "brand_name": self.brand_name,
                "fired_at": snapshot.captured_at.isoformat(),
                "elapsed_minutes": round(elapsed_min, 1),
                "velocity_mult": round(velocity_mult, 2),
                "likes_per_min": round(snapshot.likes / max(elapsed_min, 0.1), 2),
                "message": (
                    f"🚨 VIRAL ALERT: {self.brand_name} post velocity is "
                    f"{velocity_mult:.1f}× brand baseline at T+{elapsed_min:.0f}min"
                ),
                "severity": "HIGH",
            }
        if signal == VelocitySignal.STALLING and elapsed_min >= 15:
            return {
                "alert_type": "STALL_WARNING",
                "post_id": self.post_id,
                "brand_name": self.brand_name,
                "fired_at": snapshot.captured_at.isoformat(),
                "elapsed_minutes": round(elapsed_min, 1),
                "velocity_mult": round(velocity_mult, 2),
                "message": (
                    f"⚠️ STALL WARNING: {self.brand_name} post is underperforming "
                    f"({velocity_mult:.2f}× baseline) at T+{elapsed_min:.0f}min"
                ),
                "severity": "MEDIUM",
            }
        return None

    # ------------------------------------------------------------------
    async def update(self, snapshot: LiveEngagementSnapshot) -> VelocityUpdate:
        """
        Process a new engagement snapshot (called every 10 min by orchestrator).
        Returns a VelocityUpdate with revised prediction and any alert.
        """
        self._snapshots.append(snapshot)
        elapsed_min = self._elapsed_minutes(snapshot)

        # Velocity
        likes_per_min    = self._compute_velocity(snapshot, elapsed_min)
        baseline_lpm     = max(self.baseline.avg_likes_per_min, 0.01)
        velocity_mult    = likes_per_min / baseline_lpm

        self._velocity_history.append((round(elapsed_min, 1), round(likes_per_min, 3)))

        # Signal classification
        signal = self._classify_signal(velocity_mult)
        if signal.value > self._peak_signal.value:   # track worst/best seen
            self._peak_signal = signal

        # Confidence
        confidence_pct = _update_confidence(elapsed_min, velocity_mult)
        half_w = (1.0 - confidence_pct / 100.0) * 1.5
        conf_low  = max(0.0, self.prepublish_er - half_w)
        conf_high = self.prepublish_er + half_w

        # Re-prediction
        updated_er, updated_pred_48h = _repredict(
            prepublish_er   = self.prepublish_er,
            current_likes   = snapshot.likes,
            followers       = self.baseline.followers,
            elapsed_min     = elapsed_min,
            velocity_mult   = velocity_mult,
        )

        # Curve shape revision
        revised_shape = _revise_curve_shape(elapsed_min, velocity_mult, self.prepublish_curve_shape)

        # Alert
        alert = self._build_alert(signal, velocity_mult, snapshot, elapsed_min)

        result = VelocityUpdate(
            post_id                 = self.post_id,
            brand_name              = self.brand_name,
            snapshot_time           = snapshot.captured_at,
            elapsed_minutes         = round(elapsed_min, 1),
            likes_per_min           = round(likes_per_min, 3),
            velocity_multiplier     = round(velocity_mult, 3),
            signal                  = signal,
            updated_engagement_rate = updated_er,
            updated_pred_48h        = updated_pred_48h,
            confidence_pct          = round(confidence_pct, 1),
            confidence_low          = round(conf_low, 4),
            confidence_high         = round(conf_high, 4),
            revised_curve_shape     = revised_shape,
            velocity_history        = list(self._velocity_history),
            alert                   = alert,
        )

        logger.info(
            "[%s] T+%.0fmin | velocity=%.2f×baseline | signal=%s | conf=%.1f%% | ER=%.4f",
            self.post_id, elapsed_min, velocity_mult, signal.value,
            confidence_pct, updated_er,
        )
        return result

    # ------------------------------------------------------------------
    @property
    def snapshots(self) -> list[LiveEngagementSnapshot]:
        return list(self._snapshots)


# ---------------------------------------------------------------------------
# Replay helper (for expo demo without live Twitter API)
# ---------------------------------------------------------------------------

def simulate_engagement_snapshots(
    post_id: str,
    brand: BrandBaseline,
    curve_shape: str = "STEADY",
    live_at: datetime | None = None,
    n_steps: int = 6,
) -> list[LiveEngagementSnapshot]:
    """
    Generate synthetic engagement snapshots for demo/testing.
    Simulates 10-min polling intervals from T=0 to T=60min.
    """
    live_at = live_at or datetime.utcnow()
    snapshots = []

    # Curve shape → growth multipliers per 10-min step
    growth_profiles = {
        "SPIKE_AND_DIE":   [0.5, 1.0, 0.9, 0.6, 0.3, 0.15],
        "SLOW_BURN":       [0.1, 0.2, 0.35, 0.55, 0.8, 1.0],
        "STEADY":          [0.3, 0.5, 0.65, 0.75, 0.85, 1.0],
        "VIRAL_BREAKOUT":  [0.6, 1.5, 3.0, 5.0, 7.0, 9.0],
    }
    multipliers = growth_profiles.get(curve_shape, growth_profiles["STEADY"])

    cumulative_likes    = 0
    cumulative_reposts  = 0
    cumulative_comments = 0

    for step in range(min(n_steps, len(multipliers))):
        elapsed_min = (step + 1) * 10.0
        m = multipliers[step]

        # Each step adds incremental engagement
        delta_likes    = int(brand.avg_likes_per_min * 10 * m)
        delta_reposts  = int(brand.avg_reposts_per_min * 10 * m)
        delta_comments = int(brand.avg_comments_per_min * 10 * m)

        cumulative_likes    += delta_likes
        cumulative_reposts  += delta_reposts
        cumulative_comments += delta_comments

        snapshots.append(LiveEngagementSnapshot(
            post_id          = post_id,
            captured_at      = live_at + timedelta(minutes=elapsed_min),
            elapsed_minutes  = elapsed_min,
            likes            = cumulative_likes,
            reposts          = cumulative_reposts,
            comments         = cumulative_comments,
        ))

    return snapshots


# ---------------------------------------------------------------------------
# Standalone test / demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    baseline = BrandBaseline(
        brand_name          = "Nike",
        avg_likes_per_min   = 12.0,
        avg_reposts_per_min = 3.0,
        avg_comments_per_min= 1.5,
        rolling_5post_er    = 0.04,
        followers           = 5_200_000,
    )

    agent = VelocityAgent(
        baseline               = baseline,
        prepublish_er          = 0.085,
        prepublish_curve_shape = "STEADY",
        post_id                = "nike_test_001",
        brand_name             = "Nike",
    )

    live_at = datetime(2025, 3, 14, 9, 0, 0)
    agent.start(post_went_live_at=live_at)

    snapshots = simulate_engagement_snapshots(
        post_id    = "nike_test_001",
        brand      = baseline,
        curve_shape= "VIRAL_BREAKOUT",
        live_at    = live_at,
    )

    print("\n=== VelocityAgent Demo (VIRAL_BREAKOUT simulation) ===\n")
    for snap in snapshots:
        update = asyncio.run(agent.update(snap))
        print(
            f"T+{update.elapsed_minutes:4.0f}min | "
            f"lpm={update.likes_per_min:6.2f} | "
            f"mult={update.velocity_multiplier:5.2f}× | "
            f"{update.signal.value:<14} | "
            f"conf={update.confidence_pct:.1f}% | "
            f"ER={update.updated_engagement_rate:.4f}"
        )
        if update.alert:
            print(f"\n  >>> {update.alert['message']}\n")