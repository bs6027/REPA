"""
weight_blender.py — REPA Component 4
Bayesian weight shifting over time.

Blending formula:
    final_pred(t) = α(t) × pre_publish
                  + β(t) × early_velocity
                  + γ(t) × platform_context
                  + δ(t) × style_signal

    where α + β + γ + δ = 1.0 always.

Weight evolution:
  T=0  (pre-publish)  : α=1.0, β=0, γ=0, δ=0
  T=10 min            : α=0.6, β=0.3, γ=0.07, δ=0.03
  T=30 min            : α=0.3, β=0.5, γ=0.12, δ=0.08
  T=2h                : α=0.1, β=0.65, γ=0.15, δ=0.10
  T=6h                : α=0.05, β=0.75, γ=0.12, δ=0.08
  T=48h               : α=0.02, β=0.85, γ=0.08, δ=0.05

Confidence band narrows as live data accumulates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Weight schedule (time_minutes → [α, β, γ, δ])
# Each row is a control point; we interpolate between them.
# ---------------------------------------------------------------------------

# Control points: (elapsed_minutes, alpha, beta, gamma, delta)
# alpha = pre_publish, beta = velocity, gamma = platform, delta = style
_WEIGHT_SCHEDULE: list[tuple[float, float, float, float, float]] = [
    (0.0,    1.00, 0.00, 0.00, 0.00),
    (10.0,   0.60, 0.30, 0.07, 0.03),
    (20.0,   0.45, 0.40, 0.10, 0.05),
    (30.0,   0.30, 0.50, 0.12, 0.08),
    (60.0,   0.18, 0.62, 0.12, 0.08),
    (120.0,  0.10, 0.65, 0.15, 0.10),
    (360.0,  0.05, 0.75, 0.12, 0.08),
    (720.0,  0.03, 0.82, 0.10, 0.05),
    (2880.0, 0.02, 0.85, 0.08, 0.05),   # 48h
]


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

class AgentWeights(NamedTuple):
    """Blend weights for the four agent signals at a given time."""
    alpha: float   # pre_publish
    beta: float    # velocity
    gamma: float   # platform_context
    delta: float   # style
    elapsed_min: float

    def as_dict(self) -> dict[str, float]:
        return {
            "alpha_prepublish"     : round(self.alpha, 4),
            "beta_velocity"        : round(self.beta,  4),
            "gamma_platform"       : round(self.gamma, 4),
            "delta_style"          : round(self.delta, 4),
        }


@dataclass
class BlendedPrediction:
    """Final blended prediction and confidence band."""
    post_id: str
    brand_name: str
    blended_at: datetime
    elapsed_min: float

    # Blended engagement rate (log scale)
    engagement_rate: float   = 0.0
    pred_48h: float          = 0.0

    # Per-type breakdown (blended)
    likes_pred: float        = 0.0
    reposts_pred: float      = 0.0
    comments_pred: float     = 0.0

    # Confidence band
    confidence_pct: float    = 50.0
    confidence_low: float    = 0.0
    confidence_high: float   = 0.0
    band_width: float        = 0.0   # high - low

    # Curve shape
    curve_shape: str         = "STEADY"

    # Weight snapshot
    weights: dict            = field(default_factory=dict)

    # Platform adjustment applied
    platform_adjustment: float = 1.0

    # Signal snapshot
    signal_contributions: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Weight interpolator
# ---------------------------------------------------------------------------

def _interpolate_weights(elapsed_min: float) -> AgentWeights:
    """
    Linearly interpolate weights from the schedule for any elapsed time.
    """
    schedule = _WEIGHT_SCHEDULE

    # Clamp to schedule boundaries
    if elapsed_min <= schedule[0][0]:
        t, a, b, g, d = schedule[0]
        return AgentWeights(a, b, g, d, elapsed_min)
    if elapsed_min >= schedule[-1][0]:
        t, a, b, g, d = schedule[-1]
        return AgentWeights(a, b, g, d, elapsed_min)

    # Find surrounding control points
    for i in range(len(schedule) - 1):
        t0, a0, b0, g0, d0 = schedule[i]
        t1, a1, b1, g1, d1 = schedule[i + 1]
        if t0 <= elapsed_min <= t1:
            frac = (elapsed_min - t0) / (t1 - t0)
            a = a0 + frac * (a1 - a0)
            b = b0 + frac * (b1 - b0)
            g = g0 + frac * (g1 - g0)
            d = d0 + frac * (d1 - d0)
            # Re-normalise (interpolation may introduce tiny numeric drift)
            total = a + b + g + d
            return AgentWeights(a/total, b/total, g/total, d/total, elapsed_min)

    # Fallback
    t, a, b, g, d = schedule[-1]
    return AgentWeights(a, b, g, d, elapsed_min)


# ---------------------------------------------------------------------------
# Confidence band shrinkage
# ---------------------------------------------------------------------------

def _compute_confidence(
    elapsed_min: float,
    velocity_mult: float,
    style_mismatch: bool,
    platform_adj: float,
) -> float:
    """
    Confidence grows with time and directional signal clarity.
    Penalty for style_mismatch (adds uncertainty about final engagement type).
    """
    # Base growth: logistic from 45 → 95 over ~6h
    base = 45.0 + 52.0 * (elapsed_min / (elapsed_min + 60.0))

    # Boost for strong velocity direction
    directional_boost = 0.0
    if velocity_mult >= 3.0 or velocity_mult <= 0.5:
        directional_boost = 6.0

    # Penalty for platform disruption (harder to predict)
    platform_penalty = 0.0
    if platform_adj < 0.85:
        platform_penalty = 4.0

    # Penalty for style mismatch (engagement type uncertain)
    style_penalty = 3.0 if style_mismatch else 0.0

    raw = base + directional_boost - platform_penalty - style_penalty
    return min(97.0, max(30.0, raw))


def _confidence_band(
    prediction: float,
    confidence_pct: float,
    elapsed_min: float,
) -> tuple[float, float]:
    """
    Asymmetric band: wider on upside (viral is possible, floor is 0).
    Width shrinks as confidence grows.
    """
    # Base half-width decreases with confidence
    half_w = (1.0 - confidence_pct / 100.0) * 2.0

    # Skew: upside band is slightly wider than downside
    low  = max(0.0, prediction - half_w * 0.8)
    high = prediction + half_w * 1.2

    return round(low, 4), round(high, 4)


# ---------------------------------------------------------------------------
# Curve shape resolver
# ---------------------------------------------------------------------------

def _blend_curve_shapes(
    prepublish_shape: str,
    velocity_shape: str,
    weights: AgentWeights,
) -> str:
    """
    When velocity has enough weight, use its revised curve shape.
    Otherwise fall back to pre-publish classification.
    """
    if weights.beta >= 0.5:
        return velocity_shape
    if weights.beta >= 0.3 and velocity_shape != prepublish_shape:
        # Velocity is gaining — use velocity's assessment if different
        return velocity_shape
    return prepublish_shape


# ---------------------------------------------------------------------------
# WeightBlender
# ---------------------------------------------------------------------------

class WeightBlender:
    """
    Bayesian weight blender — fuses signals from all 4 agents into a
    single final prediction.

    Usage (called by orchestrator):
        blender = WeightBlender(post_id="nike_001", brand_name="Nike")
        blended = blender.blend(
            elapsed_min            = 30.0,
            prepublish_er          = 0.085,
            velocity_er            = 0.12,
            platform_adjustment    = 0.88,
            style_er_adjustment    = 1.0,
            prepublish_curve_shape = "STEADY",
            velocity_curve_shape   = "VIRAL_BREAKOUT",
            velocity_mult          = 3.8,
            style_mismatch         = False,
            likes_pred             = 4.2,
            reposts_pred           = 2.1,
            comments_pred          = 1.5,
        )
    """

    def __init__(self, post_id: str, brand_name: str):
        self.post_id    = post_id
        self.brand_name = brand_name
        self._history: list[BlendedPrediction] = []

    # ------------------------------------------------------------------
    def blend(
        self,
        elapsed_min: float,
        prepublish_er: float,
        velocity_er: float | None          = None,
        platform_adjustment: float         = 1.0,
        style_er_adjustment: float         = 1.0,
        prepublish_curve_shape: str        = "STEADY",
        velocity_curve_shape: str          = "STEADY",
        velocity_mult: float               = 1.0,
        style_mismatch: bool               = False,
        likes_pred: float                  = 0.0,
        reposts_pred: float                = 0.0,
        comments_pred: float               = 0.0,
    ) -> BlendedPrediction:
        """
        Compute blended prediction at elapsed_min minutes after posting.
        """
        now = datetime.utcnow()

        # 1. Weights
        w = _interpolate_weights(elapsed_min)

        # 2. Signal values (use pre-publish as fallback if live signals not yet available)
        vel_er     = velocity_er if velocity_er is not None else prepublish_er
        platform_er = prepublish_er * platform_adjustment    # platform scales the prior
        style_er   = prepublish_er * style_er_adjustment

        # 3. Blended ER (weighted sum in log space, then apply platform multiplier)
        blended_er = (
            w.alpha * prepublish_er
            + w.beta  * vel_er
            + w.gamma * platform_er
            + w.delta * style_er
        )
        # Apply platform context adjustment on top (multiplicative)
        blended_er *= platform_adjustment

        # 4. 48h forecast = blended ER (they're both in log scale over same horizon)
        pred_48h = blended_er

        # 5. Curve shape
        curve_shape = _blend_curve_shapes(prepublish_curve_shape, velocity_curve_shape, w)

        # 6. Confidence
        confidence_pct = _compute_confidence(elapsed_min, velocity_mult, style_mismatch, platform_adjustment)
        conf_low, conf_high = _confidence_band(blended_er, confidence_pct, elapsed_min)

        # 7. Propagate per-type predictions (weighted, simplified)
        #    (real per-type re-prediction would go through the model heads)
        blended_likes    = likes_pred    * platform_adjustment
        blended_reposts  = reposts_pred  * platform_adjustment
        blended_comments = comments_pred * platform_adjustment

        # 8. Signal contributions summary
        signal_contribs = {
            "prepublish"  : round(w.alpha * prepublish_er, 5),
            "velocity"    : round(w.beta  * vel_er, 5),
            "platform"    : round(w.gamma * platform_er, 5),
            "style"       : round(w.delta * style_er, 5),
        }

        result = BlendedPrediction(
            post_id              = self.post_id,
            brand_name           = self.brand_name,
            blended_at           = now,
            elapsed_min          = elapsed_min,
            engagement_rate      = round(blended_er, 5),
            pred_48h             = round(pred_48h, 5),
            likes_pred           = round(blended_likes, 4),
            reposts_pred         = round(blended_reposts, 4),
            comments_pred        = round(blended_comments, 4),
            confidence_pct       = round(confidence_pct, 1),
            confidence_low       = conf_low,
            confidence_high      = conf_high,
            band_width           = round(conf_high - conf_low, 4),
            curve_shape          = curve_shape,
            weights              = w.as_dict(),
            platform_adjustment  = platform_adjustment,
            signal_contributions = signal_contribs,
        )

        self._history.append(result)

        logger.info(
            "[%s] T+%.0fmin | blended_ER=%.5f | conf=%.1f%% [%.4f,%.4f] | "
            "α=%.2f β=%.2f γ=%.2f δ=%.2f | curve=%s",
            self.post_id, elapsed_min, result.engagement_rate,
            confidence_pct, conf_low, conf_high,
            w.alpha, w.beta, w.gamma, w.delta, curve_shape,
        )

        return result

    # ------------------------------------------------------------------
    @property
    def history(self) -> list[BlendedPrediction]:
        """All blend results for this post, chronological."""
        return list(self._history)

    # ------------------------------------------------------------------
    def latest(self) -> BlendedPrediction | None:
        return self._history[-1] if self._history else None

    # ------------------------------------------------------------------
    def confidence_trajectory(self) -> list[tuple[float, float]]:
        """Return [(elapsed_min, confidence_pct)] for plotting."""
        return [(b.elapsed_min, b.confidence_pct) for b in self._history]

    # ------------------------------------------------------------------
    @staticmethod
    def preview_schedule() -> list[dict]:
        """
        Return weight schedule preview for dashboard rendering.
        Useful for explaining the blending to expo judges.
        """
        checkpoints = [0, 10, 20, 30, 60, 120, 360, 720, 2880]
        rows = []
        for t in checkpoints:
            w = _interpolate_weights(float(t))
            rows.append({
                "elapsed_min"       : t,
                "alpha_prepublish"  : round(w.alpha, 3),
                "beta_velocity"     : round(w.beta,  3),
                "gamma_platform"    : round(w.gamma, 3),
                "delta_style"       : round(w.delta, 3),
            })
        return rows


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    blender = WeightBlender(post_id="nike_test_001", brand_name="Nike")

    # Simulate weight evolution at various times
    print("\n=== WeightBlender — Weight Schedule Preview ===\n")
    print(f"{'Time':>8} | {'α (prior)':>9} | {'β (velocity)':>12} | {'γ (platform)':>12} | {'δ (style)':>9}")
    print("-" * 60)
    for row in WeightBlender.preview_schedule():
        t = row["elapsed_min"]
        unit = "min" if t < 120 else "h"
        tval = t if t < 120 else t // 60
        print(
            f"{tval:>6}{unit} | "
            f"{row['alpha_prepublish']:>9.3f} | "
            f"{row['beta_velocity']:>12.3f} | "
            f"{row['gamma_platform']:>12.3f} | "
            f"{row['delta_style']:>9.3f}"
        )

    print("\n=== Simulating blend updates as time passes ===\n")
    checkpoints = [0, 10, 20, 30, 60, 120, 360]
    for t in checkpoints:
        b = blender.blend(
            elapsed_min            = float(t),
            prepublish_er          = 0.085,
            velocity_er            = 0.14 if t > 0 else None,
            platform_adjustment    = 0.88,
            style_er_adjustment    = 1.0,
            prepublish_curve_shape = "STEADY",
            velocity_curve_shape   = "VIRAL_BREAKOUT",
            velocity_mult          = 3.5 if t >= 10 else 1.0,
            style_mismatch         = False,
            likes_pred             = 4.2,
            reposts_pred           = 2.1,
            comments_pred          = 1.5,
        )
        unit = "min" if t < 120 else "h"
        tval = t if t < 120 else t // 60
        print(
            f"T+{tval:3}{unit} | "
            f"ER={b.engagement_rate:.5f} | "
            f"conf={b.confidence_pct:.1f}% [{b.confidence_low:.4f},{b.confidence_high:.4f}] | "
            f"band={b.band_width:.4f} | "
            f"shape={b.curve_shape}"
        )
        