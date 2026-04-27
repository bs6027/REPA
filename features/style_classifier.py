"""
style_classifier.py — Component 2 / Feature Group 3
=====================================================
Computes representation style features that capture HOW a brand
presents itself — not just what it says.

Four style dimensions:
  1. style_axis_score    : aspirational(+1) ↔ relatable(-1)
  2. narrative_score     : storytelling vs transactional push
  3. inclusivity_score   : "you/we/our" vs "I/the brand/third-person"
  4. specificity_score   : concrete details vs vague claims

Why these matter for engagement prediction:
  - Aspirational posts drive saves/shares (passive amplification)
  - Relatable posts drive comments/reposts (active community response)
  - Narrative posts get 2–3× more comments than transactional posts
  - Specific posts outperform vague posts on click-through and saves
  Predicting WHICH type of engagement a post will get is as important
  as predicting how much.

Usage:
    from features.style_classifier import StyleClassifier
    clf = StyleClassifier()
    df = clf.transform(df)
"""

import re
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("style_classifier")

# ── Keyword lexicons ──────────────────────────────────────────────────────────

ASPIRATIONAL_WORDS = {
    "iconic", "legendary", "elite", "premium", "exclusive", "luxury",
    "crafted", "curated", "heritage", "timeless", "signature", "prestige",
    "masterpiece", "finest", "superior", "pinnacle", "ultimate", "bespoke",
    "limited", "rare", "gold", "platinum", "couture", "artisan",
    "world-class", "champion", "victory", "achievement", "milestone",
}

RELATABLE_WORDS = {
    "you", "your", "we", "us", "our", "together", "community", "family",
    "everyday", "real", "honest", "fun", "laugh", "love", "feel", "mood",
    "vibes", "literally", "honestly", "tbh", "lol", "imo", "just sayin",
    "same", "relatable", "anyone", "everyone", "people",
}

NARRATIVE_MARKERS = [
    r"\bour (journey|story|mission|vision|history)\b",
    r"\bbehind the scenes\b",
    r"\bwhen we\b", r"\bwe built\b", r"\bwe created\b", r"\bwe dreamed\b",
    r"\bstarted with\b", r"\bbegins with\b",
    r"\bremember when\b", r"\bback in\b",
    r"\bthis is (the story|how|why)\b",
    r"\binspired by\b", r"\bborn from\b",
    r"\bthe making of\b",
]

TRANSACTIONAL_MARKERS = [
    r"\bshop now\b", r"\bbuy now\b", r"\bget yours\b", r"\blink in bio\b",
    r"\bavailable now\b", r"\bdrops? (now|today|tomorrow)\b",
    r"\blimited (time|edition|run|stock)\b",
    r"\b(use|apply) code\b", r"\b\d+%? off\b",
    r"\bfree shipping\b", r"\border (now|today)\b",
    r"\bwhile (supplies|stocks) last\b",
    r"\bdon'?t miss\b", r"\blast chance\b",
]

CTA_PATTERN        = re.compile("|".join(TRANSACTIONAL_MARKERS), re.IGNORECASE)
NARRATIVE_PATTERN  = re.compile("|".join(NARRATIVE_MARKERS),     re.IGNORECASE)

# Proper nouns: uppercase words > 3 chars that aren't common words
COMMON_WORDS = {"THE", "AND", "FOR", "WITH", "THIS", "THAT", "FROM", "HAVE",
                "ARE", "WAS", "WERE", "WILL", "YOUR", "THEY", "BEEN", "HAS"}

UNICODE_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return UNICODE_ZERO_WIDTH.sub("", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


# ── Feature extractors ────────────────────────────────────────────────────────

def style_axis_score(text: str) -> float:
    """
    Aspirational(+1) ↔ Relatable(-1) axis.

    Count aspirational vs relatable keywords.
    Net score normalised to [-1, +1].
    ~0 means mixed or neutral tone.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    words = set(tokenize(cleaned.lower()))
    asp_count = len(words & ASPIRATIONAL_WORDS)
    rel_count = len(words & RELATABLE_WORDS)
    total     = asp_count + rel_count

    if total == 0:
        return 0.0

    # +1 = fully aspirational, -1 = fully relatable
    return float((asp_count - rel_count) / total)


def narrative_score(text: str) -> float:
    """
    Narrative(1) vs Transactional(0) tone.

    Detect story markers and CTA markers. Narrative wins if story
    markers outweigh transactional ones. Returns 0–1.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    n_narrative     = len(NARRATIVE_PATTERN.findall(cleaned))
    n_transactional = len(CTA_PATTERN.findall(cleaned))

    # Both present = mixed; neither = neutral (0.5)
    if n_narrative == 0 and n_transactional == 0:
        return 0.5
    if n_narrative == 0:
        return max(0.0, 0.5 - 0.2 * n_transactional)
    if n_transactional == 0:
        return min(1.0, 0.5 + 0.25 * n_narrative)

    ratio = n_narrative / (n_narrative + n_transactional)
    return float(ratio)


def inclusivity_score(text: str) -> float:
    """
    Second-person / collective language pulls readers into the narrative.

    Measures density of "you", "your", "we", "our", "us" relative to
    third-person or first-person-singular language.
    Returns 0–1.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    words = tokenize(cleaned.lower())
    if not words:
        return 0.0

    inclusive   = {"you", "your", "we", "our", "us", "together", "everyone", "community"}
    exclusive   = {"i", "me", "my", "mine"}

    incl_count = sum(1 for w in words if w in inclusive)
    excl_count = sum(1 for w in words if w in exclusive)
    total      = max(len(words), 1)

    # Density ratio
    incl_density = incl_count / total
    excl_density = excl_count / total

    score = incl_density - 0.5 * excl_density
    return float(np.clip(score * 5, 0.0, 1.0))   # scale so ~0.2 density → 1.0


def specificity_score(text: str) -> float:
    """
    Concrete, specific posts outperform vague ones.

    Proxies:
      - Proper noun density (brand names, product names, places)
      - Number density (dimensions, prices, quantities, dates)
      - Adjective-to-noun ratio (low ratio = more nouns = more specific)
    Returns 0–1.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    words = tokenize(cleaned)
    if not words:
        return 0.0

    total = max(len(words), 1)

    # Number density: digits in text
    numbers    = re.findall(r"\b\d[\d,.]*\b", cleaned)
    num_density = min(len(numbers) / total * 10, 1.0)

    # Proper noun density: title-case words not at sentence start
    proper_nouns = [
        w for w in words[1:]
        if w[0].isupper() and not w.isupper() and len(w) > 2
        and w.upper() not in COMMON_WORDS
    ]
    prop_density = min(len(proper_nouns) / total * 5, 1.0)

    # URL / product code presence (very specific)
    has_url  = 1.0 if re.search(r"https?://|www\.", cleaned) else 0.0
    has_code = 1.0 if re.search(r"\b[A-Z]{2,}\d{2,}\b", cleaned) else 0.0

    score = (0.40 * prop_density + 0.30 * num_density + 0.15 * has_url + 0.15 * has_code)
    return float(np.clip(score, 0.0, 1.0))


# ── StyleClassifier class ─────────────────────────────────────────────────────

class StyleClassifier:
    """
    Computes 4 style dimensions per post and a combined style_score.

    style_score is not a single-axis metric — it's stored separately
    per dimension because they predict different *types* of engagement:
      style_axis    → drives saves vs comments split
      narrative     → drives comment volume
      inclusivity   → drives repost rate
      specificity   → drives save rate
    """

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add style feature columns to df.
        Expects: text_content column.
        Adds:
          style_axis_score, narrative_score, inclusivity_score,
          specificity_score, style_composite_score
        """
        logger.info(f"Computing style features for {len(df):,} posts...")

        texts = df["text_content"].fillna("").tolist()

        style_axis   = [style_axis_score(t)    for t in texts]
        narrative    = [narrative_score(t)      for t in texts]
        inclusivity  = [inclusivity_score(t)    for t in texts]
        specificity  = [specificity_score(t)    for t in texts]

        df = df.copy()
        df["style_axis_score"]    = style_axis
        df["narrative_score"]     = narrative
        df["inclusivity_score"]   = inclusivity
        df["specificity_score"]   = specificity

        # Composite style score — average of the 4 dimensions
        # Note: style_axis is [-1,+1], others are [0,1]
        # Normalise style_axis to [0,1] for composite
        style_axis_norm = (np.array(style_axis) + 1) / 2
        df["style_composite_score"] = (
            style_axis_norm
            + np.array(narrative)
            + np.array(inclusivity)
            + np.array(specificity)
        ) / 4

        logger.info(
            f"Style scores — "
            f"axis: mean={df['style_axis_score'].mean():.3f} | "
            f"narrative: mean={df['narrative_score'].mean():.3f} | "
            f"inclusivity: mean={df['inclusivity_score'].mean():.3f} | "
            f"specificity: mean={df['specificity_score'].mean():.3f}"
        )
        return df
