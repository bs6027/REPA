"""
agent_platform.py — REPA Component 4, Agent 3
Platform context monitor: competitor posts, breaking news, algorithm shifts.

Responsibilities:
  • Detect competitor posts on same hashtag/topic within a time window
  • Detect breaking news that may absorb attention (keyword overlap)
  • Detect potential algorithm shifts (platform-level engagement drops)
  • Adjust base prediction downward when attention is splitting
  • Expose async scan() consumed by orchestrator on a 15-min poll cycle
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

class PlatformSignal(str, Enum):
    CLEAR           = "CLEAR"           # No context-level threats detected
    COMPETITOR_POST = "COMPETITOR_POST" # Same-niche competitor posted recently
    ATTENTION_SPLIT = "ATTENTION_SPLIT" # Multiple competitors + news competing
    NEWS_SPIKE      = "NEWS_SPIKE"      # Breaking news on same topic
    ALGO_SHIFT      = "ALGO_SHIFT"      # Platform-level anomaly
    CLASH           = "CLASH"           # High-priority conflict (fires CLASH alert)


# Prediction adjustment multipliers by signal type
ADJUSTMENT_MAP: dict[PlatformSignal, float] = {
    PlatformSignal.CLEAR:           1.00,
    PlatformSignal.COMPETITOR_POST: 0.88,   # −12%
    PlatformSignal.ATTENTION_SPLIT: 0.75,   # −25%
    PlatformSignal.NEWS_SPIKE:      0.70,   # −30%
    PlatformSignal.ALGO_SHIFT:      0.80,   # −20%
    PlatformSignal.CLASH:           0.65,   # −35%
}

COMPETITOR_WINDOW_HOURS   = 2.0     # posts within this window count as competition
NEWS_KEYWORD_THRESHOLD    = 0.3     # Jaccard similarity to consider news relevant
ALGO_SHIFT_DROP_THRESHOLD = 0.35    # platform-wide ER drop > 35% = algo shift flag


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class ExternalPost:
    """A competitor or adjacent-brand post detected in the platform stream."""
    post_id: str
    brand_name: str
    text_content: str
    hashtags: list[str]
    posted_at: datetime
    follower_count: int = 0
    estimated_er: float = 0.0         # optional, if available


@dataclass
class NewsEvent:
    """A trending news story or viral event on the platform."""
    event_id: str
    headline: str
    keywords: list[str]
    detected_at: datetime
    velocity: float = 1.0             # 1× = normal, >3× = major event
    source: str = "platform_trending"


@dataclass
class PlatformContextResult:
    """Output of PlatformAgent.scan()."""
    post_id: str
    brand_name: str
    scanned_at: datetime

    signal: PlatformSignal              = PlatformSignal.CLEAR
    prediction_adjustment: float        = 1.0    # multiplicative factor on base ER

    # Competitor details
    competitor_posts: list[dict]        = field(default_factory=list)
    strongest_competitor: str | None    = None
    competitor_similarity_score: float  = 0.0

    # News details
    overlapping_news: list[dict]        = field(default_factory=list)
    news_relevance_score: float         = 0.0

    # Algorithm anomaly
    algo_shift_detected: bool           = False
    platform_er_delta: float            = 0.0   # % change in platform-wide ER

    # Alert payload (None if CLEAR)
    alert: dict | None                  = None

    # Explanation
    explanation: str                    = ""


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def _tokenize(text: str) -> set[str]:
    """Basic lowercase word tokenizer with stopword removal."""
    stopwords = {"the","a","an","in","on","at","of","for","to","is","are","was","it","this","that"}
    return {w.lower().strip("#@") for w in text.split() if w.lower() not in stopwords and len(w) > 2}


def _hashtag_overlap(
    target_hashtags: list[str],
    competitor_hashtags: list[str],
) -> float:
    """Fraction of target hashtags also used by competitor."""
    if not target_hashtags:
        return 0.0
    target_set = {h.lower().strip("#") for h in target_hashtags}
    comp_set   = {h.lower().strip("#") for h in competitor_hashtags}
    overlap    = len(target_set & comp_set)
    return overlap / len(target_set)


# ---------------------------------------------------------------------------
# Competitor evaluator
# ---------------------------------------------------------------------------

def _score_competitor(
    target_post_text: str,
    target_hashtags: list[str],
    competitor: ExternalPost,
    now: datetime,
) -> dict | None:
    """
    Return competitor info dict if relevant, else None.
    Relevance = recent + niche overlap.
    """
    # Recency gate
    age_hours = (now - competitor.posted_at).total_seconds() / 3600.0
    if age_hours > COMPETITOR_WINDOW_HOURS:
        return None

    # Niche similarity via hashtag overlap + text similarity
    hashtag_sim = _hashtag_overlap(target_hashtags, competitor.hashtags)
    text_sim    = _jaccard_similarity(
        _tokenize(target_post_text),
        _tokenize(competitor.text_content),
    )
    combined_sim = 0.6 * hashtag_sim + 0.4 * text_sim

    if combined_sim < 0.1:
        return None   # not relevant

    # Threat level: bigger brands are stronger competition
    follower_tier = min(competitor.follower_count / 1_000_000, 5.0)   # 0–5 scale
    threat_score  = combined_sim * (0.5 + 0.5 * follower_tier / 5.0)

    return {
        "brand_name"      : competitor.brand_name,
        "post_id"         : competitor.post_id,
        "age_hours"       : round(age_hours, 2),
        "hashtag_overlap" : round(hashtag_sim, 3),
        "text_similarity" : round(text_sim, 3),
        "combined_sim"    : round(combined_sim, 3),
        "threat_score"    : round(threat_score, 3),
        "follower_count"  : competitor.follower_count,
    }


# ---------------------------------------------------------------------------
# News evaluator
# ---------------------------------------------------------------------------

def _score_news(target_post_text: str, target_hashtags: list[str], event: NewsEvent) -> dict | None:
    """Return news relevance dict if it overlaps with the post topic."""
    target_tokens  = _tokenize(target_post_text) | {h.lower() for h in target_hashtags}
    news_tokens    = set(event.keywords) | _tokenize(event.headline)
    relevance      = _jaccard_similarity(target_tokens, news_tokens)

    if relevance < NEWS_KEYWORD_THRESHOLD:
        return None

    return {
        "event_id"   : event.event_id,
        "headline"   : event.headline,
        "relevance"  : round(relevance, 3),
        "velocity"   : event.velocity,
        "impact"     : round(relevance * event.velocity, 3),
    }


# ---------------------------------------------------------------------------
# Signal resolver
# ---------------------------------------------------------------------------

def _resolve_signal(
    competitor_results: list[dict],
    news_results: list[dict],
    algo_shift: bool,
) -> PlatformSignal:
    has_competitor = len(competitor_results) > 0
    has_news       = len(news_results) > 0
    high_news      = any(n["velocity"] >= 3.0 for n in news_results)
    high_threat    = any(c["threat_score"] >= 0.5 for c in competitor_results)

    if algo_shift:
        return PlatformSignal.ALGO_SHIFT
    if high_news and high_threat:
        return PlatformSignal.CLASH
    if high_news:
        return PlatformSignal.NEWS_SPIKE
    if has_competitor and has_news:
        return PlatformSignal.ATTENTION_SPLIT
    if has_competitor and high_threat:
        return PlatformSignal.CLASH
    if has_competitor:
        return PlatformSignal.COMPETITOR_POST
    return PlatformSignal.CLEAR


# ---------------------------------------------------------------------------
# Alert builder
# ---------------------------------------------------------------------------

def _build_alert(
    signal: PlatformSignal,
    post_id: str,
    brand_name: str,
    competitor_results: list[dict],
    news_results: list[dict],
    scanned_at: datetime,
) -> dict | None:
    if signal == PlatformSignal.CLEAR:
        return None

    if signal in (PlatformSignal.COMPETITOR_POST, PlatformSignal.CLASH, PlatformSignal.ATTENTION_SPLIT):
        strongest = max(competitor_results, key=lambda c: c["threat_score"], default=None)
        if strongest:
            return {
                "alert_type"       : signal.value,
                "post_id"          : post_id,
                "brand_name"       : brand_name,
                "fired_at"         : scanned_at.isoformat(),
                "competitor_brand" : strongest["brand_name"],
                "hashtag_overlap"  : strongest["hashtag_overlap"],
                "threat_score"     : strongest["threat_score"],
                "message"          : (
                    f"⚔️ {signal.value}: {strongest['brand_name']} posted same "
                    f"hashtag {strongest['age_hours']:.1f}h ago "
                    f"(overlap={strongest['hashtag_overlap']:.0%})"
                ),
                "severity"         : "HIGH" if signal == PlatformSignal.CLASH else "MEDIUM",
                "adjustment"       : ADJUSTMENT_MAP[signal],
            }

    if signal == PlatformSignal.NEWS_SPIKE:
        top_news = max(news_results, key=lambda n: n["impact"], default=None)
        if top_news:
            return {
                "alert_type"  : "NEWS_SPIKE",
                "post_id"     : post_id,
                "brand_name"  : brand_name,
                "fired_at"    : scanned_at.isoformat(),
                "headline"    : top_news["headline"],
                "relevance"   : top_news["relevance"],
                "message"     : (
                    f"📰 NEWS SPIKE: Breaking news is absorbing attention on your topic "
                    f"— '{top_news['headline'][:60]}...'"
                ),
                "severity"    : "MEDIUM",
                "adjustment"  : ADJUSTMENT_MAP[signal],
            }

    if signal == PlatformSignal.ALGO_SHIFT:
        return {
            "alert_type" : "ALGO_SHIFT",
            "post_id"    : post_id,
            "brand_name" : brand_name,
            "fired_at"   : scanned_at.isoformat(),
            "message"    : "🔧 ALGO SHIFT: Platform-wide engagement anomaly detected — prediction adjusted.",
            "severity"   : "MEDIUM",
            "adjustment" : ADJUSTMENT_MAP[signal],
        }

    return None


# ---------------------------------------------------------------------------
# PlatformAgent
# ---------------------------------------------------------------------------

class PlatformAgent:
    """
    Agent 3 — Platform context monitor.

    Usage:
        agent = PlatformAgent(target_brand="Nike", target_niche=["running","sportswear"])
        result = await agent.scan(
            post_id         = "nike_test_001",
            post_text       = "Just do it...",
            post_hashtags   = ["Nike","Running"],
            competitor_feed = [...],   # ExternalPost list
            news_feed       = [...],   # NewsEvent list
        )
    """

    def __init__(
        self,
        target_brand: str,
        target_niche: list[str] | None = None,
        platform_er_history: list[float] | None = None,
    ):
        self.target_brand        = target_brand
        self.target_niche        = [n.lower() for n in (target_niche or [])]
        self._er_history         = list(platform_er_history or [])    # rolling platform ER
        self._scan_count         = 0

    # ------------------------------------------------------------------
    def record_platform_er(self, er: float):
        """Feed in a platform-level ER data point (call periodically)."""
        self._er_history.append(er)
        if len(self._er_history) > 48:     # keep last 48 readings
            self._er_history.pop(0)

    # ------------------------------------------------------------------
    def _detect_algo_shift(self) -> tuple[bool, float]:
        """
        Check if recent platform-wide ER has dropped significantly.
        Returns (detected, pct_change).
        """
        if len(self._er_history) < 8:
            return False, 0.0

        recent   = np.mean(self._er_history[-4:])
        baseline = np.mean(self._er_history[-12:-4])
        if baseline < 1e-9:
            return False, 0.0

        pct_change = (recent - baseline) / baseline
        detected   = pct_change < -ALGO_SHIFT_DROP_THRESHOLD
        return detected, round(pct_change, 3)

    # ------------------------------------------------------------------
    async def scan(
        self,
        post_id: str,
        post_text: str,
        post_hashtags: list[str],
        competitor_feed: list[ExternalPost] | None = None,
        news_feed: list[NewsEvent] | None = None,
        current_er: float | None = None,
    ) -> PlatformContextResult:
        """
        Main scan entry point — called every 15 min by orchestrator.
        Fully async (CPU-bound work offloaded to thread executor).
        """
        now = datetime.utcnow()
        competitor_feed = competitor_feed or []
        news_feed       = news_feed or []

        if current_er is not None:
            self.record_platform_er(current_er)

        loop = asyncio.get_event_loop()

        # 1. Score competitors (offload to thread)
        competitor_results = await loop.run_in_executor(
            None,
            self._score_all_competitors,
            post_text, post_hashtags, competitor_feed, now
        )

        # 2. Score news events
        news_results = await loop.run_in_executor(
            None,
            self._score_all_news,
            post_text, post_hashtags, news_feed
        )

        # 3. Algo shift detection
        algo_shift, er_delta = self._detect_algo_shift()

        # 4. Resolve overall signal
        signal = _resolve_signal(competitor_results, news_results, algo_shift)
        adjustment = ADJUSTMENT_MAP[signal]

        # 5. Find strongest competitor for summary fields
        strongest = None
        comp_sim  = 0.0
        if competitor_results:
            strongest_entry = max(competitor_results, key=lambda c: c["threat_score"])
            strongest = strongest_entry["brand_name"]
            comp_sim  = strongest_entry["combined_sim"]

        # 6. News relevance score
        news_score = max((n["impact"] for n in news_results), default=0.0)

        # 7. Alert
        alert = _build_alert(signal, post_id, self.target_brand,
                             competitor_results, news_results, now)

        # 8. Human-readable explanation
        explanation = self._build_explanation(signal, competitor_results, news_results, algo_shift)

        self._scan_count += 1

        result = PlatformContextResult(
            post_id                    = post_id,
            brand_name                 = self.target_brand,
            scanned_at                 = now,
            signal                     = signal,
            prediction_adjustment      = adjustment,
            competitor_posts           = competitor_results,
            strongest_competitor       = strongest,
            competitor_similarity_score= round(comp_sim, 3),
            overlapping_news           = news_results,
            news_relevance_score       = round(news_score, 3),
            algo_shift_detected        = algo_shift,
            platform_er_delta          = er_delta,
            alert                      = alert,
            explanation                = explanation,
        )

        logger.info(
            "[%s] Platform scan #%d: signal=%s adjustment=%.2f competitors=%d news=%d algo=%s",
            post_id, self._scan_count, signal.value, adjustment,
            len(competitor_results), len(news_results), algo_shift,
        )
        return result

    # ------------------------------------------------------------------
    def _score_all_competitors(
        self,
        post_text: str,
        post_hashtags: list[str],
        competitor_feed: list[ExternalPost],
        now: datetime,
    ) -> list[dict]:
        results = []
        for comp in competitor_feed:
            if comp.brand_name.lower() == self.target_brand.lower():
                continue   # skip own posts
            scored = _score_competitor(post_text, post_hashtags, comp, now)
            if scored:
                results.append(scored)
        # Sort by threat_score descending
        results.sort(key=lambda c: c["threat_score"], reverse=True)
        return results[:5]    # top-5 threats

    # ------------------------------------------------------------------
    def _score_all_news(
        self,
        post_text: str,
        post_hashtags: list[str],
        news_feed: list[NewsEvent],
    ) -> list[dict]:
        results = []
        for event in news_feed:
            scored = _score_news(post_text, post_hashtags, event)
            if scored:
                results.append(scored)
        results.sort(key=lambda n: n["impact"], reverse=True)
        return results[:3]

    # ------------------------------------------------------------------
    @staticmethod
    def _build_explanation(
        signal: PlatformSignal,
        competitors: list[dict],
        news: list[dict],
        algo_shift: bool,
    ) -> str:
        if signal == PlatformSignal.CLEAR:
            return "No competing signals detected. Prediction unchanged."
        parts = []
        if competitors:
            top = competitors[0]
            parts.append(
                f"{top['brand_name']} posted same hashtag {top['age_hours']:.1f}h ago "
                f"({top['hashtag_overlap']:.0%} hashtag overlap)."
            )
        if news:
            top = news[0]
            parts.append(
                f"Breaking news '{top['headline'][:50]}' overlaps with your topic "
                f"(relevance {top['relevance']:.0%})."
            )
        if algo_shift:
            parts.append("Platform-wide engagement anomaly detected.")
        adj = ADJUSTMENT_MAP[signal]
        parts.append(f"Prediction adjusted by {(adj - 1) * 100:+.0f}%.")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Demo data generators
# ---------------------------------------------------------------------------

def make_sample_competitor_feed(target_hashtags: list[str]) -> list[ExternalPost]:
    now = datetime.utcnow()
    return [
        ExternalPost(
            post_id       = "adidas_001",
            brand_name    = "Adidas",
            text_content  = "Run your world. New collection is here. #Running #Adidas #NewDrop",
            hashtags      = ["Running", "Adidas", "NewDrop"],
            posted_at     = now - timedelta(minutes=40),
            follower_count= 4_800_000,
        ),
        ExternalPost(
            post_id       = "puma_001",
            brand_name    = "Puma",
            text_content  = "Speed meets style. #Puma #Running",
            hashtags      = ["Puma", "Running"],
            posted_at     = now - timedelta(hours=1, minutes=20),
            follower_count= 1_200_000,
        ),
    ]


def make_sample_news_feed() -> list[NewsEvent]:
    return [
        NewsEvent(
            event_id   = "news_marathon_2025",
            headline   = "Boston Marathon 2025: Record participation, livestream now",
            keywords   = ["marathon", "running", "race", "boston", "sport"],
            detected_at= datetime.utcnow() - timedelta(minutes=20),
            velocity   = 4.2,
        ),
    ]


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    agent = PlatformAgent(
        target_brand = "Nike",
        target_niche = ["running", "sportswear"],
    )

    result = asyncio.run(agent.scan(
        post_id          = "nike_test_001",
        post_text        = "Just do it. New collection dropping this Friday. #Nike #Running #NewDrop",
        post_hashtags    = ["Nike", "Running", "NewDrop"],
        competitor_feed  = make_sample_competitor_feed(["Running","NewDrop"]),
        news_feed        = make_sample_news_feed(),
    ))

    print(f"\n=== PlatformAgent Result ===")
    print(f"Signal              : {result.signal.value}")
    print(f"Prediction adjust   : {result.prediction_adjustment:.2f}×")
    print(f"Strongest competitor: {result.strongest_competitor}")
    print(f"News relevance      : {result.news_relevance_score:.3f}")
    print(f"Algo shift          : {result.algo_shift_detected}")
    print(f"Explanation         : {result.explanation}")
    if result.alert:
        print(f"\n>>> ALERT: {result.alert['message']}")
        print(f"    Severity: {result.alert['severity']}")