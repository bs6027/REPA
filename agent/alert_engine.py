"""
alert_engine.py — REPA Component 4
Central alert routing, deduplication, severity management.

Alert types:
  VIRAL_ALERT    — post velocity is 3× brand baseline  (from velocity agent)
  CASCADE        — viral post is generating second-order reposts
  CLASH          — competitor posted same hashtag recently  (from platform agent)
  BOOST          — unexpected positive signal (algo boost, influencer repost)
  STYLE_MISMATCH — audience receiving post differently from intended  (from style agent)
  STALL_WARNING  — post underperforming at T+15min
  NEWS_SPIKE     — breaking news is splitting audience attention
  ALGO_SHIFT     — platform-level engagement anomaly

Each alert fires once per post per type (deduplication).
Severity levels: LOW | MEDIUM | HIGH | CRITICAL
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Alert type registry
# ---------------------------------------------------------------------------

class AlertType(str, Enum):
    VIRAL_ALERT    = "VIRAL_ALERT"
    CASCADE        = "CASCADE"
    CLASH          = "CLASH"
    BOOST          = "BOOST"
    STYLE_MISMATCH = "STYLE_MISMATCH"
    STALL_WARNING  = "STALL_WARNING"
    NEWS_SPIKE     = "NEWS_SPIKE"
    ALGO_SHIFT     = "ALGO_SHIFT"


class Severity(str, Enum):
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


# Severity ranks for deduplication (higher-severity fires win)
SEVERITY_RANK = {Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3, Severity.CRITICAL: 4}


# Default severity per alert type
ALERT_SEVERITY: dict[AlertType, Severity] = {
    AlertType.VIRAL_ALERT    : Severity.CRITICAL,
    AlertType.CASCADE        : Severity.HIGH,
    AlertType.CLASH          : Severity.HIGH,
    AlertType.BOOST          : Severity.MEDIUM,
    AlertType.STYLE_MISMATCH : Severity.MEDIUM,
    AlertType.STALL_WARNING  : Severity.MEDIUM,
    AlertType.NEWS_SPIKE     : Severity.MEDIUM,
    AlertType.ALGO_SHIFT     : Severity.LOW,
}

# Emoji prefix per severity (for dashboard / ticker)
SEVERITY_EMOJI = {
    Severity.LOW      : "ℹ️",
    Severity.MEDIUM   : "⚠️",
    Severity.HIGH     : "🔴",
    Severity.CRITICAL : "🚨",
}


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class Alert:
    """A structured alert payload (immutable once created)."""
    alert_id: str                   # unique: f"{post_id}_{alert_type}_{fired_at_ts}"
    alert_type: AlertType
    post_id: str
    brand_name: str
    severity: Severity
    message: str                    # human-readable summary (one sentence)
    detail: dict                    # agent-specific payload
    fired_at: datetime
    ttl_minutes: int = 60           # how long this alert is "active" in the ticker

    # Optional: action recommendation
    action: str = ""

    @property
    def is_expired(self) -> bool:
        age_min = (datetime.utcnow() - self.fired_at).total_seconds() / 60.0
        return age_min > self.ttl_minutes

    def to_dict(self) -> dict:
        return {
            "alert_id"  : self.alert_id,
            "alert_type": self.alert_type.value,
            "post_id"   : self.post_id,
            "brand_name": self.brand_name,
            "severity"  : self.severity.value,
            "message"   : self.message,
            "detail"    : self.detail,
            "fired_at"  : self.fired_at.isoformat(),
            "action"    : self.action,
            "ttl_minutes": self.ttl_minutes,
        }


# ---------------------------------------------------------------------------
# Alert factories
# ---------------------------------------------------------------------------

def _make_alert_id(post_id: str, alert_type: AlertType, now: datetime) -> str:
    ts = int(now.timestamp())
    return f"{post_id}_{alert_type.value}_{ts}"


def build_viral_alert(
    post_id: str,
    brand_name: str,
    velocity_mult: float,
    elapsed_min: float,
    likes_per_min: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.VIRAL_ALERT, now),
        alert_type = AlertType.VIRAL_ALERT,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.CRITICAL,
        message    = (
            f"🚨 VIRAL BREAKOUT: {brand_name} post is {velocity_mult:.1f}× baseline velocity "
            f"at T+{elapsed_min:.0f}min ({likes_per_min:.1f} likes/min)"
        ),
        detail = {
            "velocity_multiplier": velocity_mult,
            "elapsed_minutes"    : elapsed_min,
            "likes_per_min"      : likes_per_min,
        },
        fired_at   = now,
        ttl_minutes= 120,
        action     = "Consider amplifying with paid boost or cross-platform repost now.",
    )


def build_cascade_alert(
    post_id: str,
    brand_name: str,
    reposts: int,
    influencer_reposts: int,
    elapsed_min: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.CASCADE, now),
        alert_type = AlertType.CASCADE,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.HIGH,
        message    = (
            f"🔁 CASCADE DETECTED: {reposts} reposts including {influencer_reposts} "
            f"from verified accounts at T+{elapsed_min:.0f}min"
        ),
        detail = {
            "total_reposts"      : reposts,
            "influencer_reposts" : influencer_reposts,
            "elapsed_minutes"    : elapsed_min,
        },
        fired_at   = now,
        ttl_minutes= 90,
        action     = "Engage with top retweeters directly to sustain momentum.",
    )


def build_clash_alert(
    post_id: str,
    brand_name: str,
    competitor_brand: str,
    hashtag_overlap: float,
    threat_score: float,
    age_hours: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.CLASH, now),
        alert_type = AlertType.CLASH,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.HIGH,
        message    = (
            f"⚔️ COMPETITOR CLASH: {competitor_brand} posted same hashtags "
            f"{age_hours:.1f}h ago ({hashtag_overlap:.0%} overlap, threat={threat_score:.2f})"
        ),
        detail = {
            "competitor_brand"  : competitor_brand,
            "hashtag_overlap"   : hashtag_overlap,
            "threat_score"      : threat_score,
            "competitor_age_h"  : age_hours,
        },
        fired_at   = now,
        ttl_minutes= 60,
        action     = "Engage with your audience proactively; consider counter-narrative content.",
    )


def build_boost_alert(
    post_id: str,
    brand_name: str,
    boost_source: str,
    er_delta: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.BOOST, now),
        alert_type = AlertType.BOOST,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.MEDIUM,
        message    = (
            f"🚀 BOOST DETECTED: {boost_source} is driving unexpected lift "
            f"(+{er_delta:.1%} engagement rate)"
        ),
        detail = {
            "boost_source": boost_source,
            "er_delta"    : er_delta,
        },
        fired_at   = now,
        ttl_minutes= 90,
        action     = "Amplify the boosting content; engage with the boosting account.",
    )


def build_style_mismatch_alert(
    post_id: str,
    brand_name: str,
    intended_style: str,
    received_style: str,
    severity_score: float,
    like_ratio: float,
) -> Alert:
    now = datetime.utcnow()
    sev = Severity.HIGH if severity_score >= 0.7 else Severity.MEDIUM
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.STYLE_MISMATCH, now),
        alert_type = AlertType.STYLE_MISMATCH,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = sev,
        message    = (
            f"🎨 STYLE MISMATCH: Post intended as {intended_style} but audience "
            f"responding as {received_style} (like ratio={like_ratio:.1%})"
        ),
        detail = {
            "intended_style" : intended_style,
            "received_style" : received_style,
            "severity_score" : severity_score,
            "like_ratio"     : like_ratio,
        },
        fired_at   = now,
        ttl_minutes= 60,
        action     = f"Consider a follow-up post shifting to {received_style.lower()} framing.",
    )


def build_stall_alert(
    post_id: str,
    brand_name: str,
    velocity_mult: float,
    elapsed_min: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.STALL_WARNING, now),
        alert_type = AlertType.STALL_WARNING,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.MEDIUM,
        message    = (
            f"⚠️ STALL WARNING: {brand_name} post at {velocity_mult:.2f}× baseline "
            f"({elapsed_min:.0f}min in) — not picking up expected momentum"
        ),
        detail = {
            "velocity_multiplier": velocity_mult,
            "elapsed_minutes"    : elapsed_min,
        },
        fired_at   = now,
        ttl_minutes= 45,
        action     = "Check posting time alignment. Consider boosting with a reply or quote tweet.",
    )


def build_news_spike_alert(
    post_id: str,
    brand_name: str,
    headline: str,
    relevance: float,
    predicted_adjustment: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.NEWS_SPIKE, now),
        alert_type = AlertType.NEWS_SPIKE,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.MEDIUM,
        message    = (
            f"📰 NEWS SPIKE: Breaking story overlaps your content "
            f"(relevance={relevance:.0%}) — prediction adjusted {(predicted_adjustment-1)*100:+.0f}%"
        ),
        detail = {
            "headline"            : headline[:80],
            "relevance"           : relevance,
            "prediction_adjustment": predicted_adjustment,
        },
        fired_at   = now,
        ttl_minutes= 60,
        action     = "Consider tying your content to the trending story if brand-appropriate.",
    )


def build_algo_shift_alert(
    post_id: str,
    brand_name: str,
    er_delta: float,
) -> Alert:
    now = datetime.utcnow()
    return Alert(
        alert_id   = _make_alert_id(post_id, AlertType.ALGO_SHIFT, now),
        alert_type = AlertType.ALGO_SHIFT,
        post_id    = post_id,
        brand_name = brand_name,
        severity   = Severity.LOW,
        message    = (
            f"🔧 ALGO ANOMALY: Platform-wide engagement dropped {abs(er_delta):.0%} — "
            f"not your fault, prediction adjusted accordingly"
        ),
        detail = {"platform_er_delta": er_delta},
        fired_at   = now,
        ttl_minutes= 120,
        action     = "Wait 2h — platform algo shifts are usually temporary.",
    )


# ---------------------------------------------------------------------------
# AlertEngine
# ---------------------------------------------------------------------------

AlertHandler = Callable[[Alert], Coroutine[Any, Any, None]]


class AlertEngine:
    """
    Central alert router with deduplication, suppression, and handler dispatch.

    Usage:
        engine = AlertEngine()
        engine.register_handler(my_websocket_broadcast)

        # From velocity agent:
        if velocity_mult > 3:
            engine.fire(build_viral_alert(...))

        # Retrieve active alerts for dashboard ticker:
        ticker = engine.active_alerts()
    """

    def __init__(self, cooldown_minutes: float = 15.0):
        """
        cooldown_minutes: minimum time between re-fires of the same alert
                          type for the same post (prevents spam).
        """
        self._cooldown_min  = cooldown_minutes
        self._fired: dict[str, Alert] = {}        # key: f"{post_id}_{alert_type}"
        self._all_alerts: list[Alert] = []        # chronological log
        self._handlers: list[AlertHandler] = []   # async dispatch targets

    # ------------------------------------------------------------------
    def register_handler(self, handler: AlertHandler):
        """Register an async callback called whenever an alert fires."""
        self._handlers.append(handler)

    # ------------------------------------------------------------------
    def fire(self, alert: Alert) -> bool:
        """
        Attempt to fire an alert.
        Returns True if the alert was dispatched, False if suppressed.
        """
        key = f"{alert.post_id}_{alert.alert_type.value}"

        # Deduplication: don't fire same type twice for same post within cooldown
        if key in self._fired:
            last = self._fired[key]
            age_min = (datetime.utcnow() - last.fired_at).total_seconds() / 60.0
            if age_min < self._cooldown_min:
                logger.debug(
                    "Alert suppressed (cooldown): %s [%s] last fired %.1fmin ago",
                    alert.alert_type.value, alert.post_id, age_min
                )
                return False

            # Allow re-fire only if new severity is higher
            if SEVERITY_RANK[alert.severity] <= SEVERITY_RANK[last.severity]:
                logger.debug(
                    "Alert suppressed (lower severity): %s [%s]",
                    alert.alert_type.value, alert.post_id
                )
                return False

        # Store and dispatch
        self._fired[key] = alert
        self._all_alerts.append(alert)

        # Async dispatch to all handlers
        asyncio.ensure_future(self._dispatch(alert))

        logger.warning(
            "[ALERT] %s | %s | %s | %s",
            SEVERITY_EMOJI.get(alert.severity, "•"),
            alert.alert_type.value,
            alert.brand_name,
            alert.message[:80],
        )
        return True

    # ------------------------------------------------------------------
    async def _dispatch(self, alert: Alert):
        """Call all registered handlers with the alert payload."""
        for handler in self._handlers:
            try:
                await handler(alert)
            except Exception as exc:
                logger.error("Alert handler failed: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    def active_alerts(self, post_id: str | None = None) -> list[Alert]:
        """
        Return non-expired alerts, optionally filtered by post_id.
        Sorted by severity (CRITICAL first), then recency.
        """
        now = datetime.utcnow()
        alerts = [
            a for a in self._all_alerts
            if not a.is_expired and (post_id is None or a.post_id == post_id)
        ]
        return sorted(
            alerts,
            key=lambda a: (SEVERITY_RANK[a.severity], a.fired_at),
            reverse=True,
        )

    # ------------------------------------------------------------------
    def ticker_payload(self, post_id: str | None = None, max_items: int = 5) -> list[dict]:
        """
        Return dashboard-ready ticker items (for the rotating notification strip).
        """
        return [a.to_dict() for a in self.active_alerts(post_id)[:max_items]]

    # ------------------------------------------------------------------
    def alert_log(self) -> list[dict]:
        """Full chronological alert history as dicts."""
        return [a.to_dict() for a in self._all_alerts]

    # ------------------------------------------------------------------
    def clear_expired(self):
        """Purge expired alerts from memory (call periodically)."""
        before = len(self._all_alerts)
        self._all_alerts = [a for a in self._all_alerts if not a.is_expired]
        removed = before - len(self._all_alerts)
        if removed:
            logger.debug("Cleared %d expired alerts.", removed)

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Summary stats for monitoring."""
        active = self.active_alerts()
        return {
            "total_fired"     : len(self._all_alerts),
            "active_count"    : len(active),
            "critical_count"  : sum(1 for a in active if a.severity == Severity.CRITICAL),
            "high_count"      : sum(1 for a in active if a.severity == Severity.HIGH),
            "medium_count"    : sum(1 for a in active if a.severity == Severity.MEDIUM),
        }


# ---------------------------------------------------------------------------
# Global singleton (imported by orchestrator)
# ---------------------------------------------------------------------------

_engine: AlertEngine | None = None


def get_alert_engine(cooldown_minutes: float = 15.0) -> AlertEngine:
    """Get or create the singleton AlertEngine."""
    global _engine
    if _engine is None:
        _engine = AlertEngine(cooldown_minutes=cooldown_minutes)
    return _engine


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    logging.basicConfig(level=logging.INFO)

    # Sample handler: just print
    async def print_handler(alert: Alert):
        print(f"\n  [HANDLER] Received: {alert.message}")

    engine = AlertEngine(cooldown_minutes=0)   # no cooldown for test
    engine.register_handler(print_handler)

    async def demo():
        print("=== AlertEngine Demo ===\n")

        print("Firing VIRAL_ALERT...")
        engine.fire(build_viral_alert(
            post_id="nike_001", brand_name="Nike",
            velocity_mult=4.2, elapsed_min=12.0, likes_per_min=50.4,
        ))
        await asyncio.sleep(0.1)

        print("\nFiring CLASH...")
        engine.fire(build_clash_alert(
            post_id="nike_001", brand_name="Nike",
            competitor_brand="Adidas", hashtag_overlap=0.66,
            threat_score=0.71, age_hours=0.7,
        ))
        await asyncio.sleep(0.1)

        print("\nFiring STYLE_MISMATCH...")
        engine.fire(build_style_mismatch_alert(
            post_id="nike_001", brand_name="Nike",
            intended_style="aspirational", received_style="RELATABLE",
            severity_score=0.62, like_ratio=0.011,
        ))
        await asyncio.sleep(0.1)

        print("\nFiring BOOST...")
        engine.fire(build_boost_alert(
            post_id="nike_001", brand_name="Nike",
            boost_source="@runnerscommunity repost", er_delta=0.23,
        ))
        await asyncio.sleep(0.1)

        print("\n=== Active Alerts (ticker) ===")
        for item in engine.ticker_payload("nike_001"):
            sev = item["severity"]
            print(f"  [{sev:8}] {item['alert_type']:<16} — {item['message'][:70]}")
            if item["action"]:
                print(f"             ↳ Action: {item['action'][:70]}")

        print(f"\n=== Summary ===")
        for k, v in engine.summary().items():
            print(f"  {k}: {v}")

    asyncio.run(demo())