"""
collab_features.py — Component 2 / Feature Group 4
====================================================
Computes influencer collaboration features.

A mention in a post is not just a text token — it is a potential
network amplification event. These features quantify the reach and
quality of that amplification.

Four collab signals:
  1. mention_authority_score  — follower-tier score of mentioned account(s)
  2. niche_alignment_score    — whether the mention is within the brand's niche
  3. collab_recency_decay     — first collabs get novelty; repeated ones decay
  4. cascade_potential        — estimated probability of secondary reposts

Usage:
    from features.collab_features import CollabFeatureBuilder
    builder = CollabFeatureBuilder(brand_followers_map)
    df = builder.transform(df)
"""

import re
import math
import logging
import numpy as np
import pandas as pd
from collections import defaultdict

logger = logging.getLogger("collab_features")

# ── Follower tier thresholds (standard influencer categorisation) ─────────────
FOLLOWER_TIERS = [
    (1_000_000, 1.00),   # mega-influencer   : max authority
    (500_000,   0.85),   # macro-influencer
    (100_000,   0.70),   # mid-tier
    (50_000,    0.55),   # micro-influencer
    (10_000,    0.40),   # nano-influencer
    (0,         0.20),   # regular user
]

# Brand niche mapping — used for niche alignment
BRAND_NICHES = {
    "Nike":              {"sports", "fitness", "running", "basketball", "football"},
    "adidas Originals":  {"sports", "streetwear", "fashion", "music", "culture"},
    "PUMA":              {"sports", "streetwear", "fitness"},
    "Reebok":            {"fitness", "sports", "lifestyle"},
    "New Balance":       {"running", "lifestyle", "fashion"},
    "Converse":          {"streetwear", "music", "youth", "fashion"},
    "hoka":              {"running", "trail", "outdoor", "fitness"},
    "ASICS America":     {"running", "sports", "fitness"},
    "UnderArmour":       {"sports", "fitness", "performance"},
    "Gymshark":          {"fitness", "gym", "bodybuilding", "lifestyle"},
    "UNIQLO":            {"fashion", "lifestyle", "basics"},
    "Crocs":             {"lifestyle", "fashion", "comfort"},
    "McQueen":           {"luxury", "fashion", "haute couture"},
    "Bvlgari":           {"luxury", "jewellery", "watches"},
    "Cartier":           {"luxury", "jewellery", "watches"},
    "Van Cleef & Arpels":{"luxury", "jewellery"},
}

MENTION_PATTERN = re.compile(r"@(\w+)")


# ── Helpers ───────────────────────────────────────────────────────────────────

def followers_to_authority(followers: float) -> float:
    """Map follower count to authority score (0–1) using log-scaled tiers."""
    if pd.isna(followers) or followers <= 0:
        return 0.20   # unknown = regular user tier
    for threshold, score in FOLLOWER_TIERS:
        if followers >= threshold:
            return score
    return 0.20


def extract_mentions(mentions_str: str) -> list[str]:
    """Extract @handle list from mentions string."""
    if not isinstance(mentions_str, str) or not mentions_str.strip():
        return []
    return MENTION_PATTERN.findall(mentions_str)


def niche_overlap_score(
    brand: str,
    mention_handles: list[str],
    known_niches: dict[str, set],
) -> float:
    """
    Score how well mentioned accounts align with the brand's niche.

    Since we don't have follower profiles per mentioned account, we use
    a proxy: the mention handle string itself (matching against niche
    keywords) and known brand niches.

    Returns 0–1.
    """
    if not mention_handles or brand not in BRAND_NICHES:
        return 0.5   # neutral when unknown

    brand_niches = BRAND_NICHES[brand]

    scores = []
    for handle in mention_handles:
        h_lower = handle.lower()

        # Check if handle contains niche keywords
        matched = any(kw in h_lower for kw in brand_niches)
        if matched:
            scores.append(1.0)
            continue

        # Check if the mentioned handle IS another brand we know
        if handle in known_niches:
            shared = len(brand_niches & known_niches[handle])
            total  = len(brand_niches | known_niches[handle])
            scores.append(shared / max(total, 1))
        else:
            scores.append(0.5)   # unknown handle = neutral

    return float(np.mean(scores)) if scores else 0.5


# ── CollabFeatureBuilder ──────────────────────────────────────────────────────

class CollabFeatureBuilder:
    """
    Builds influencer collaboration features.

    Parameters
    ----------
    brand_followers_map : dict[str, float]
        Maps brand_name → follower count. Used to estimate authority of
        mentioned accounts when their actual follower count is unknown.
        (In production, this would come from the X API.)
    decay_halflife : int
        Number of posts after which collab novelty decays by 50%.
        Default=10 posts.
    """

    def __init__(
        self,
        brand_followers_map: dict[str, float] | None = None,
        decay_halflife: int = 10,
    ):
        self.brand_followers_map = brand_followers_map or {}
        self.decay_halflife      = decay_halflife
        self._collab_history: dict[tuple, int] = defaultdict(int)  # (brand, mention) → post count

    # ── Core per-row feature functions ───────────────────────────────────────

    def _mention_authority(self, mentions: str, brand: str) -> float:
        """
        Score the authority of mentioned accounts.
        We use brand follower map as a proxy for mentioned accounts.
        If a brand mentions itself (@brand), authority = brand's own tier.
        """
        handles = extract_mentions(mentions)
        if not handles:
            return 0.0   # no mention → no collab boost

        scores = []
        for handle in handles:
            # Look up in brand_followers_map (handles may match brand names)
            matched_brand = next(
                (b for b in self.brand_followers_map if handle.lower() in b.lower()),
                None,
            )
            if matched_brand:
                scores.append(followers_to_authority(self.brand_followers_map[matched_brand]))
            else:
                # Unknown account: estimate from brand's own follower tier as baseline
                brand_followers = self.brand_followers_map.get(brand, 100_000)
                # Mentioned accounts tend to be smaller than brand itself
                estimated_followers = brand_followers * 0.3
                scores.append(followers_to_authority(estimated_followers))

        return float(np.mean(scores))

    def _niche_alignment(self, mentions: str, brand: str) -> float:
        handles = extract_mentions(mentions)
        return niche_overlap_score(brand, handles, BRAND_NICHES)

    def _recency_decay(self, mentions: str, brand: str) -> float:
        """
        First collab between brand and a mentioned account gets full novelty (1.0).
        Each subsequent collab decays exponentially.
        decay = exp(-posts_since_first / halflife)
        """
        handles = extract_mentions(mentions)
        if not handles:
            return 0.0

        scores = []
        for handle in handles:
            key   = (brand, handle.lower())
            count = self._collab_history[key]
            if count == 0:
                # First collab: max novelty
                decay_score = 1.0
            else:
                # Exponential decay
                decay_score = math.exp(-count / self.decay_halflife)
            self._collab_history[key] += 1
            scores.append(decay_score)

        return float(np.mean(scores))

    def _cascade_potential(self, mentions: str, brand: str) -> float:
        """
        Estimate probability that a mention triggers a cascade (repost by the mentioned).
        Proxy: authority × alignment — high-authority + well-aligned mentions
        are more likely to engage and amplify the post.
        """
        authority  = self._mention_authority(mentions, brand)
        alignment  = self._niche_alignment(mentions, brand)
        if authority == 0:
            return 0.0
        return float(np.clip(authority * alignment, 0.0, 1.0))

    # ── transform ─────────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add 4 collab feature columns + composite collab_score to df.

        Expects: mentions, brand_name columns.
        Adds:
          mention_authority_score, niche_alignment_score,
          collab_recency_decay, cascade_potential, collab_score
        """
        logger.info(f"Computing collab features for {len(df):,} posts...")

        # Reset collab history — must be computed in chronological order
        self._collab_history = defaultdict(int)

        mention_authority = []
        niche_alignment   = []
        recency_decay     = []
        cascade_potential = []

        mentions_col   = df["mentions"].fillna("").tolist()
        brand_name_col = df["brand_name"].fillna("").tolist()

        for mentions, brand in zip(mentions_col, brand_name_col):
            mention_authority.append(self._mention_authority(mentions, brand))
            niche_alignment.append(self._niche_alignment(mentions, brand))
            recency_decay.append(self._recency_decay(mentions, brand))
            cascade_potential.append(self._cascade_potential(mentions, brand))

        df = df.copy()
        df["mention_authority_score"] = mention_authority
        df["niche_alignment_score"]   = niche_alignment
        df["collab_recency_decay"]    = recency_decay
        df["cascade_potential"]       = cascade_potential

        # Composite collab score
        # If no mention: collab_score = 0 (no collab boost)
        # Formula from Signal B architecture: authority × alignment × recency × cascade
        df["collab_score"] = (
            df["mention_authority_score"]
            * df["niche_alignment_score"]
            * df["collab_recency_decay"]
            * (0.5 + 0.5 * df["cascade_potential"])
        )

        n_with_collab = (df["collab_score"] > 0).sum()
        logger.info(
            f"Collab scores: {n_with_collab:,}/{len(df):,} posts have collab signal | "
            f"mean={df['collab_score'].mean():.4f}  max={df['collab_score'].max():.4f}"
        )
        return df
