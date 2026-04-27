"""
agent_style.py — REPA Component 4, Agent 4
Live comment sentiment analysis + style mismatch detection.

Responsibilities:
  • Run TwHIN-BERT (or TF-IDF proxy) on incoming comment stream
  • Classify each comment: sentiment, engagement type, style reception
  • Detect STYLE_MISMATCH: post looks aspirational but audience wants relatable
  • Fire STYLE_MISMATCH alert when impressions are high but likes are low
  • Expose async process_comments() consumed by orchestrator
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums and constants
# ---------------------------------------------------------------------------

class SentimentLabel(str, Enum):
    POSITIVE  = "POSITIVE"
    NEUTRAL   = "NEUTRAL"
    NEGATIVE  = "NEGATIVE"


class ReceptionStyle(str, Enum):
    """How the audience is actually receiving the post."""
    ASPIRATIONAL = "ASPIRATIONAL"   # Audience is inspired, impressed
    RELATABLE    = "RELATABLE"      # Audience identifies personally
    CRITICAL     = "CRITICAL"       # Audience is pushing back
    CONFUSED     = "CONFUSED"       # Audience doesn't understand the message
    NEUTRAL      = "NEUTRAL"        # No strong style signal


MISMATCH_IMPRESSION_THRESHOLD = 200    # min impressions before checking mismatch
MISMATCH_LIKE_RATIO_THRESHOLD = 0.015  # like ratio below this = low engagement
MISMATCH_COMMENT_MIN          = 5      # need at least 5 comments to assess


# ---------------------------------------------------------------------------
# Keyword lexicons (TF-IDF proxy when BERT not available)
# ---------------------------------------------------------------------------

ASPIRATIONAL_KEYWORDS = {
    "inspiring","goal","success","champion","achieve","elite","luxury","premium",
    "exclusive","iconic","legend","greatness","perfection","aspire","dream",
    "extraordinary","powerful","unstoppable","iconic","bold","flawless",
}

RELATABLE_KEYWORDS = {
    "same","feel","relatable","me","my","us","we","real","everyday","struggle",
    "honestly","mood","literally","omg","lol","can relate","this is me","finally",
    "exactly","thank you","love this","need this","been there","facts",
}

CRITICAL_KEYWORDS = {
    "overpriced","fake","advertising","sponsored","ad","sell out","not authentic",
    "disappointing","worse","terrible","never buying","cancel","problematic","stop",
    "cringe","out of touch","disconnected","tone deaf","horrible","unfollow",
}

CONFUSED_KEYWORDS = {
    "what","confused","don't understand","unclear","huh","?","explain","what does",
    "makes no sense","wrong","mistake","typo","error",
}

POSITIVE_EMOTION = {
    "love","amazing","beautiful","perfect","great","excellent","best","awesome",
    "fantastic","fire","lit","iconic","obsessed","stunning","gorgeous","wow",
}

NEGATIVE_EMOTION = {
    "hate","ugly","terrible","worst","boring","bad","awful","disappointed",
    "waste","trash","garbage","overrated","cringe","yikes",
}


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class IncomingComment:
    """A single comment from the live stream."""
    comment_id: str
    post_id: str
    text: str
    created_at: datetime
    author_followers: int = 0
    is_verified_author: bool = False


@dataclass
class CommentAnalysis:
    """Analysis of a single comment."""
    comment_id: str
    sentiment: SentimentLabel
    reception_style: ReceptionStyle
    positive_score: float        = 0.0
    negative_score: float        = 0.0
    aspirational_score: float    = 0.0
    relatable_score: float       = 0.0
    critical_score: float        = 0.0
    confused_score: float        = 0.0
    key_tokens: list[str]        = field(default_factory=list)


@dataclass
class StyleAnalysisResult:
    """Aggregate result from StyleAgent.process_comments()."""
    post_id: str
    brand_name: str
    analysed_at: datetime
    comment_count: int           = 0

    # Aggregate scores (0–1)
    avg_sentiment_score: float   = 0.0    # pos=1, neu=0.5, neg=0
    aspirational_pct: float      = 0.0
    relatable_pct: float         = 0.0
    critical_pct: float          = 0.0
    confused_pct: float          = 0.0
    positive_pct: float          = 0.0
    negative_pct: float          = 0.0

    # Style mismatch
    intended_style: str          = "UNKNOWN"   # from prepublish style_classifier
    received_style: ReceptionStyle = ReceptionStyle.NEUTRAL
    style_mismatch: bool         = False
    mismatch_severity: float     = 0.0   # 0–1

    # Engagement quality signal
    impressions: int             = 0
    like_ratio: float            = 0.0   # likes / impressions
    engagement_quality: str      = "NORMAL"   # HIGH | NORMAL | LOW

    # Alert
    alert: dict | None           = None

    # Recommendation
    recommendation: str          = ""


# ---------------------------------------------------------------------------
# Comment analyser (lexicon-based, <5ms per comment)
# ---------------------------------------------------------------------------

def _preprocess(text: str) -> list[str]:
    """Lowercase, remove punctuation, split to tokens."""
    text = text.lower()
    text = re.sub(r"[^\w\s#@]", " ", text)
    return text.split()


def _score_tokens(tokens: list[str], lexicon: set[str]) -> float:
    """Fraction of tokens matching lexicon (simple bag-of-words)."""
    if not tokens:
        return 0.0
    matches = sum(1 for t in tokens if t in lexicon)
    return min(1.0, matches / len(tokens) * 5.0)   # scale up sparse matches


def analyse_comment(comment: IncomingComment) -> CommentAnalysis:
    """
    Lexicon-based comment analyser.
    Replace with TwHIN-BERT call for production.
    """
    tokens = _preprocess(comment.text)

    pos_score   = _score_tokens(tokens, POSITIVE_EMOTION)
    neg_score   = _score_tokens(tokens, NEGATIVE_EMOTION)
    asp_score   = _score_tokens(tokens, ASPIRATIONAL_KEYWORDS)
    rel_score   = _score_tokens(tokens, RELATABLE_KEYWORDS)
    crit_score  = _score_tokens(tokens, CRITICAL_KEYWORDS)
    conf_score  = _score_tokens(tokens, CONFUSED_KEYWORDS)

    # Sentiment
    if pos_score > neg_score + 0.1:
        sentiment = SentimentLabel.POSITIVE
    elif neg_score > pos_score + 0.1:
        sentiment = SentimentLabel.NEGATIVE
    else:
        sentiment = SentimentLabel.NEUTRAL

    # Reception style
    style_scores = {
        ReceptionStyle.ASPIRATIONAL : asp_score,
        ReceptionStyle.RELATABLE    : rel_score,
        ReceptionStyle.CRITICAL     : crit_score,
        ReceptionStyle.CONFUSED     : conf_score,
    }
    best_style = max(style_scores, key=style_scores.get)
    reception  = best_style if style_scores[best_style] > 0.05 else ReceptionStyle.NEUTRAL

    # Key tokens (tokens matching any lexicon)
    all_lex = POSITIVE_EMOTION | NEGATIVE_EMOTION | ASPIRATIONAL_KEYWORDS | RELATABLE_KEYWORDS | CRITICAL_KEYWORDS
    key_toks = [t for t in tokens if t in all_lex][:6]

    return CommentAnalysis(
        comment_id         = comment.comment_id,
        sentiment          = sentiment,
        reception_style    = reception,
        positive_score     = round(pos_score, 3),
        negative_score     = round(neg_score, 3),
        aspirational_score = round(asp_score, 3),
        relatable_score    = round(rel_score, 3),
        critical_score     = round(crit_score, 3),
        confused_score     = round(conf_score, 3),
        key_tokens         = key_toks,
    )


# ---------------------------------------------------------------------------
# Style mismatch detector
# ---------------------------------------------------------------------------

def _detect_mismatch(
    intended_style: str,
    received_style: ReceptionStyle,
    like_ratio: float,
    impressions: int,
    comment_count: int,
) -> tuple[bool, float]:
    """
    Detect when the audience is receiving the post differently from intended style.
    Returns (mismatch_detected, severity_0_to_1).
    """
    if impressions < MISMATCH_IMPRESSION_THRESHOLD:
        return False, 0.0
    if comment_count < MISMATCH_COMMENT_MIN:
        return False, 0.0

    # Map intended style string to ReceptionStyle
    intended_map = {
        "aspirational" : ReceptionStyle.ASPIRATIONAL,
        "relatable"    : ReceptionStyle.RELATABLE,
        "narrative"    : ReceptionStyle.RELATABLE,    # narrative maps to relatable reception
        "cta"          : ReceptionStyle.NEUTRAL,
    }
    intended_enum = intended_map.get(intended_style.lower(), ReceptionStyle.NEUTRAL)

    style_conflict = (
        intended_enum != received_style
        and received_style != ReceptionStyle.NEUTRAL
    )

    # Low like ratio is an independent signal of mismatch
    low_engagement = like_ratio < MISMATCH_LIKE_RATIO_THRESHOLD

    if not (style_conflict or low_engagement):
        return False, 0.0

    # Severity: combination of style gap + engagement drop
    style_penalty = 0.5 if style_conflict else 0.0
    like_penalty  = max(0.0, (MISMATCH_LIKE_RATIO_THRESHOLD - like_ratio) /
                        MISMATCH_LIKE_RATIO_THRESHOLD) * 0.5

    severity = min(1.0, style_penalty + like_penalty)
    return True, round(severity, 3)


# ---------------------------------------------------------------------------
# StyleAgent
# ---------------------------------------------------------------------------

class StyleAgent:
    """
    Agent 4 — Live style classifier.

    Usage:
        agent = StyleAgent(brand_name="Nike", intended_style="aspirational")
        result = await agent.process_comments(
            post_id    = "nike_test_001",
            comments   = [...],
            impressions= 1500,
            likes      = 18,
        )
    """

    def __init__(
        self,
        brand_name: str,
        intended_style: str = "aspirational",
        bert_model=None,              # Optional: TwHIN-BERT model for production
    ):
        self.brand_name     = brand_name
        self.intended_style = intended_style.lower()
        self._bert_model    = bert_model
        self._stub_mode     = bert_model is None
        self._all_analyses: list[CommentAnalysis] = []

        if self._stub_mode:
            logger.info("StyleAgent using lexicon-based analyser (no BERT loaded).")

    # ------------------------------------------------------------------
    async def process_comments(
        self,
        post_id: str,
        comments: list[IncomingComment],
        impressions: int = 0,
        likes: int = 0,
    ) -> StyleAnalysisResult:
        """
        Analyse a batch of incoming comments.
        Called by orchestrator whenever new comments arrive.
        """
        t_start = time.perf_counter()
        now = datetime.utcnow()

        result = StyleAnalysisResult(
            post_id      = post_id,
            brand_name   = self.brand_name,
            analysed_at  = now,
            intended_style = self.intended_style,
            impressions  = impressions,
        )

        if not comments:
            return result

        loop = asyncio.get_event_loop()
        analyses = await loop.run_in_executor(
            None, self._analyse_batch, comments
        )
        self._all_analyses.extend(analyses)

        result.comment_count = len(self._all_analyses)
        result = self._aggregate(result, self._all_analyses, impressions, likes)

        elapsed = (time.perf_counter() - t_start) * 1000
        logger.info(
            "[%s] StyleAgent: %d comments | received=%s | mismatch=%s (sev=%.2f) [%.1fms]",
            post_id, result.comment_count, result.received_style.value,
            result.style_mismatch, result.mismatch_severity, elapsed,
        )
        return result

    # ------------------------------------------------------------------
    def _analyse_batch(self, comments: list[IncomingComment]) -> list[CommentAnalysis]:
        """CPU-bound: analyse each comment (offloaded to thread executor)."""
        return [analyse_comment(c) for c in comments]

    # ------------------------------------------------------------------
    def _aggregate(
        self,
        result: StyleAnalysisResult,
        analyses: list[CommentAnalysis],
        impressions: int,
        likes: int,
    ) -> StyleAnalysisResult:
        if not analyses:
            return result

        n = len(analyses)

        # Sentiment distribution
        sentiment_scores = {
            SentimentLabel.POSITIVE: 1.0,
            SentimentLabel.NEUTRAL:  0.5,
            SentimentLabel.NEGATIVE: 0.0,
        }
        avg_sent = np.mean([sentiment_scores[a.sentiment] for a in analyses])
        pos_pct  = sum(1 for a in analyses if a.sentiment == SentimentLabel.POSITIVE) / n
        neg_pct  = sum(1 for a in analyses if a.sentiment == SentimentLabel.NEGATIVE) / n

        # Reception style distribution
        style_counts: dict[ReceptionStyle, int] = {s: 0 for s in ReceptionStyle}
        for a in analyses:
            style_counts[a.reception_style] += 1

        asp_pct  = style_counts[ReceptionStyle.ASPIRATIONAL] / n
        rel_pct  = style_counts[ReceptionStyle.RELATABLE]    / n
        crit_pct = style_counts[ReceptionStyle.CRITICAL]     / n
        conf_pct = style_counts[ReceptionStyle.CONFUSED]     / n

        # Dominant received style
        dominant = max(style_counts, key=style_counts.get)
        if style_counts[dominant] / n < 0.2:
            dominant = ReceptionStyle.NEUTRAL

        # Engagement quality
        like_ratio = likes / max(impressions, 1)
        if like_ratio >= 0.05:
            eq = "HIGH"
        elif like_ratio >= MISMATCH_LIKE_RATIO_THRESHOLD:
            eq = "NORMAL"
        else:
            eq = "LOW"

        # Style mismatch
        mismatch, severity = _detect_mismatch(
            intended_style = self.intended_style,
            received_style = dominant,
            like_ratio     = like_ratio,
            impressions    = impressions,
            comment_count  = n,
        )

        # Alert
        alert = None
        if mismatch and severity >= 0.4:
            alert = {
                "alert_type"      : "STYLE_MISMATCH",
                "post_id"         : result.post_id,
                "brand_name"      : self.brand_name,
                "fired_at"        : datetime.utcnow().isoformat(),
                "intended_style"  : self.intended_style,
                "received_style"  : dominant.value,
                "severity"        : round(severity, 3),
                "like_ratio"      : round(like_ratio, 4),
                "comment_count"   : n,
                "message"         : (
                    f"🎨 STYLE MISMATCH: Post feels {self.intended_style} but "
                    f"audience is responding as {dominant.value.lower()} "
                    f"(like ratio={like_ratio:.1%})"
                ),
                "severity_label"  : "HIGH" if severity >= 0.7 else "MEDIUM",
            }

        # Recommendation
        recommendation = self._recommend(mismatch, dominant, eq, avg_sent)

        # Fill result
        result.avg_sentiment_score = round(float(avg_sent), 3)
        result.aspirational_pct    = round(asp_pct, 3)
        result.relatable_pct       = round(rel_pct, 3)
        result.critical_pct        = round(crit_pct, 3)
        result.confused_pct        = round(conf_pct, 3)
        result.positive_pct        = round(pos_pct, 3)
        result.negative_pct        = round(neg_pct, 3)
        result.received_style      = dominant
        result.style_mismatch      = mismatch
        result.mismatch_severity   = severity
        result.like_ratio          = round(like_ratio, 4)
        result.engagement_quality  = eq
        result.alert               = alert
        result.recommendation      = recommendation

        return result

    # ------------------------------------------------------------------
    def _recommend(
        self,
        mismatch: bool,
        received_style: ReceptionStyle,
        eq: str,
        avg_sentiment: float,
    ) -> str:
        if not mismatch and eq == "HIGH":
            return "Content is resonating well. Maintain current style for this audience."
        if mismatch and received_style == ReceptionStyle.RELATABLE:
            return (
                "Audience wants relatability — consider a follow-up post with "
                "'you/we' language, personal stories, and everyday contexts."
            )
        if mismatch and received_style == ReceptionStyle.CRITICAL:
            return (
                "Audience is pushing back — review caption for authenticity gaps. "
                "Consider more transparent or value-driven messaging."
            )
        if received_style == ReceptionStyle.CONFUSED:
            return "Message may be unclear — simplify the caption or add a direct call to action."
        if eq == "LOW" and avg_sentiment > 0.6:
            return (
                "Sentiment is positive but engagement is low — "
                "consider boosting the post or re-timing for peak hours."
            )
        return "Monitor for 2 more hours before making content adjustments."


# ---------------------------------------------------------------------------
# Demo data generator
# ---------------------------------------------------------------------------

def make_sample_comments(
    post_id: str,
    style: str = "relatable",
    n: int = 20,
) -> list[IncomingComment]:
    """Generate synthetic comments for demo / testing."""
    templates = {
        "relatable": [
            "omg this is literally me",
            "same energy every single day",
            "can relate so much honestly",
            "this is exactly my mood",
            "we love to see it",
            "finally someone gets it",
            "me and my friends vibing",
            "feels personal ngl",
        ],
        "aspirational": [
            "so inspiring wow",
            "goals achieved greatness",
            "iconic brand always delivering",
            "luxury and excellence every time",
            "aspirational content as always",
            "this is elite",
            "legendary brand legendary post",
        ],
        "critical": [
            "overpriced as usual",
            "stop selling us ads",
            "not authentic at all",
            "tone deaf honestly",
            "disappointing from this brand",
            "not buying this",
        ],
    }
    texts = templates.get(style, templates["relatable"])
    now = datetime.utcnow()
    comments = []
    for i in range(n):
        comments.append(IncomingComment(
            comment_id = f"{post_id}_comment_{i:04d}",
            post_id    = post_id,
            text       = texts[i % len(texts)],
            created_at = now,
        ))
    return comments


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    agent = StyleAgent(brand_name="Nike", intended_style="aspirational")

    # Simulate audience responding in relatable style → triggers mismatch
    comments = make_sample_comments("nike_test_001", style="relatable", n=25)

    result = asyncio.run(agent.process_comments(
        post_id    = "nike_test_001",
        comments   = comments,
        impressions= 8000,
        likes      = 90,    # low like ratio → triggers mismatch
    ))

    print(f"\n=== StyleAgent Result ===")
    print(f"Comments analysed : {result.comment_count}")
    print(f"Intended style    : {result.intended_style}")
    print(f"Received style    : {result.received_style.value}")
    print(f"Style mismatch    : {result.style_mismatch}  (severity={result.mismatch_severity})")
    print(f"Avg sentiment     : {result.avg_sentiment_score:.3f}")
    print(f"Positive pct      : {result.positive_pct:.1%}")
    print(f"Negative pct      : {result.negative_pct:.1%}")
    print(f"Critical pct      : {result.critical_pct:.1%}")
    print(f"Like ratio        : {result.like_ratio:.3%}")
    print(f"Engagement quality: {result.engagement_quality}")
    print(f"\nRecommendation    : {result.recommendation}")
    if result.alert:
        print(f"\n>>> ALERT: {result.alert['message']}")
        print(f"    Severity: {result.alert['severity_label']}")