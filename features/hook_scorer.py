"""
hook_scorer.py — Component 2 / Feature Group 2
================================================
Computes the 1–3 second scroll-stop attention features.

The scroll-stop decision is made before the brain processes meaning —
it responds to visual pattern, opening words, and pattern interrupts.
These features model that pre-conscious hook moment.

Five sub-scores:
  1. opening_word_type    — question / number / action verb / name-drop / other
  2. visual_salience      — has_image × inverse caption length proxy
  3. pattern_interrupt    — emoji density, ALL-CAPS ratio, punctuation bursts
  4. sentence_rhythm      — avg words-per-sentence in first 15 words (punchy = low)
  5. curiosity_gap        — information gap phrases that force continued reading

Final hook_score = weighted combination of all five (0–1 range).

Usage:
    from features.hook_scorer import HookScorer
    scorer = HookScorer()
    df = scorer.transform(df)
"""

import re
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("hook_scorer")

# ── Word lists ────────────────────────────────────────────────────────────────

ACTION_VERBS = {
    "drop", "drops", "launch", "launches", "meet", "introducing", "discover",
    "get", "shop", "grab", "try", "see", "watch", "feel", "join", "start",
    "build", "create", "run", "wear", "move", "play", "win", "unlock",
    "step", "push", "rise", "own", "find", "make", "go", "hit",
}

CURIOSITY_GAP_PHRASES = [
    r"here'?s why", r"you won'?t believe", r"this is why",
    r"the reason", r"what happens when", r"did you know",
    r"we need to talk", r"something big", r"it'?s here",
    r"this changes everything", r"never seen before", r"for the first time",
    r"wait for it", r"swipe to see", r"the truth", r"behind the scenes",
    r"our story", r"only \d+", r"just \d+ days", r"limited", r"exclusive",
    r"secret", r"finally", r"breaking", r"\?$",
]

CURIOSITY_PATTERN = re.compile(
    "|".join(CURIOSITY_GAP_PHRASES), re.IGNORECASE
)

UNICODE_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove zero-width characters and strip."""
    if not isinstance(text, str):
        return ""
    return UNICODE_ZERO_WIDTH.sub("", text).strip()


def extract_emojis(text: str) -> int:
    """Count emoji characters in text."""
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"   # emoticons
        u"\U0001F300-\U0001F5FF"   # symbols & pictographs
        u"\U0001F680-\U0001F6FF"   # transport & map
        u"\U0001F1E0-\U0001F1FF"   # flags
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE
    )
    return len(emoji_pattern.findall(text))


def get_opening_words(text: str, n: int = 5) -> list[str]:
    """Return first n words (lowercased) from text."""
    words = re.findall(r"\b\w+\b", text.lower())
    return words[:n]


# ── Feature extractors ────────────────────────────────────────────────────────

def opening_word_type_score(text: str) -> float:
    """
    Classify the opening of the caption into a scroll-stop type.
    Returns a score 0–1 based on expected engagement lift:
      question opener    → 0.9  (creates immediate curiosity)
      number opener      → 0.85 (concreteness attracts eye)
      action verb opener → 0.80 (imperative draws in)
      name/brand mention → 0.75 (recognisable name creates familiarity)
      other              → 0.40 (baseline)
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.40

    first_words = get_opening_words(cleaned, n=5)
    if not first_words:
        return 0.40

    first = first_words[0]
    opening_5 = " ".join(first_words)

    # Question opener: starts with question word or ends with ?
    question_starters = {"why", "what", "how", "when", "who", "where", "which", "is", "are", "do", "does", "can"}
    if first in question_starters or cleaned.lstrip().startswith(("?", "Why", "What", "How")):
        return 0.90

    # Number opener
    if re.match(r"^\d+", first) or first in {"one", "two", "three", "five", "ten"}:
        return 0.85

    # Action verb opener
    if first in ACTION_VERBS:
        return 0.80

    # Name-drop: @mention or proper noun at start (title case, not ALL CAPS)
    if first.startswith("@") or (first[0].isupper() and not first.isupper() and len(first) > 2):
        return 0.75

    return 0.40


def visual_salience_score(has_image: int, caption_words: int) -> float:
    """
    Approximate what the eye sees in 1 second:
      - Image present + short caption = high salience (image dominates)
      - No image + long caption = low salience (text wall)
    Returns 0–1.
    """
    if caption_words <= 0:
        return 0.0

    # Base score from image presence
    image_score = 0.7 if has_image else 0.3

    # Length penalty: long captions reduce visual salience
    # < 10 words: no penalty, > 100 words: max penalty
    length_factor = max(0.0, 1.0 - (caption_words - 10) / 100)
    length_factor = np.clip(length_factor, 0.0, 1.0)

    return float(image_score * (0.5 + 0.5 * length_factor))


def pattern_interrupt_score(text: str) -> float:
    """
    Detect visual pattern interrupts that break the scroll:
      - Emoji density (emojis per 100 chars)
      - ALL-CAPS ratio
      - Punctuation bursts (!!!, ???, !!?, etc.)
    Returns 0–1. Too high = spam-like (capped at 0.9).
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    n_chars = max(len(cleaned), 1)
    words   = re.findall(r"\b\w+\b", cleaned)
    n_words = max(len(words), 1)

    # Emoji density
    emoji_count   = extract_emojis(cleaned)
    emoji_density = min(emoji_count / (n_chars / 100), 5.0) / 5.0   # cap at 5 per 100 chars

    # ALL-CAPS ratio (exclude very short words and hashtags)
    caps_words  = [w for w in words if w.isupper() and len(w) > 2 and not w.startswith("#")]
    caps_ratio  = len(caps_words) / n_words

    # Punctuation burst (!!! or ???)
    punct_burst = len(re.findall(r"[!?]{2,}", cleaned))
    punct_score = min(punct_burst / 3, 1.0)

    # Weighted combination
    score = (0.40 * emoji_density + 0.35 * min(caps_ratio, 0.5) * 2 + 0.25 * punct_score)
    return float(np.clip(score, 0.0, 0.90))   # cap to avoid spam-scoring


def sentence_rhythm_score(text: str) -> float:
    """
    Short, punchy sentences create faster reading rhythm.
    Measures avg words-per-sentence in the FIRST 15 words of text.
    Inverts the count so lower word-per-sentence → higher rhythm score.
    Returns 0–1 (1 = very punchy, 0 = long prose opener).
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.5

    # Take first 150 chars as opening
    opening = cleaned[:150]
    sentences = re.split(r"[.!?\n]+", opening)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return 0.5

    word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences if s]
    avg_words   = np.mean(word_counts) if word_counts else 10

    # Punchy = avg < 5 words → score close to 1
    # Long   = avg > 20 words → score close to 0
    score = max(0.0, 1.0 - (avg_words - 3) / 20)
    return float(np.clip(score, 0.0, 1.0))


def curiosity_gap_score(text: str) -> float:
    """
    Detect information-gap language that forces continued reading.
    Count curiosity trigger phrases and normalise.
    Returns 0–1.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    matches = CURIOSITY_PATTERN.findall(cleaned.lower())
    # Each match adds ~0.3 to score, capped at 1.0
    score   = min(len(matches) * 0.30, 1.0)
    return float(score)


# ── HookScorer class ──────────────────────────────────────────────────────────

class HookScorer:
    """
    Computes 5 hook sub-scores and a combined hook_score for each post.

    Weights (tuned to match scroll-stop research on social content):
      opening_word_type  : 0.30  (strongest predictor of scroll-stop)
      visual_salience    : 0.25  (image vs no-image is visually dominant)
      pattern_interrupt  : 0.20  (emojis/caps break scan pattern)
      sentence_rhythm    : 0.15  (punchy openings hold attention longer)
      curiosity_gap      : 0.10  (information gap creates pull)
    """

    WEIGHTS = {
        "opening_word_type": 0.30,
        "visual_salience":   0.25,
        "pattern_interrupt": 0.20,
        "sentence_rhythm":   0.15,
        "curiosity_gap":     0.10,
    }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add hook sub-score columns and composite hook_score to df.

        Expects columns: text_content, has_image, caption_words
        Returns df with new columns:
          opening_word_type, visual_salience, pattern_interrupt,
          sentence_rhythm, curiosity_gap, hook_score
        """
        logger.info(f"Computing hook scores for {len(df):,} posts...")

        texts         = df["text_content"].fillna("").tolist()
        has_images    = df["has_image"].fillna(0).astype(int).tolist()
        caption_words = df["caption_words"].fillna(0).astype(int).tolist()

        opening_scores  = []
        salience_scores = []
        interrupt_scores= []
        rhythm_scores   = []
        curiosity_scores= []

        for text, has_img, cap_words in zip(texts, has_images, caption_words):
            opening_scores.append(opening_word_type_score(text))
            salience_scores.append(visual_salience_score(has_img, cap_words))
            interrupt_scores.append(pattern_interrupt_score(text))
            rhythm_scores.append(sentence_rhythm_score(text))
            curiosity_scores.append(curiosity_gap_score(text))

        df = df.copy()
        df["opening_word_type"] = opening_scores
        df["visual_salience"]   = salience_scores
        df["pattern_interrupt"] = interrupt_scores
        df["sentence_rhythm"]   = rhythm_scores
        df["curiosity_gap"]     = curiosity_scores

        # Composite hook score
        w = self.WEIGHTS
        df["hook_score"] = (
            w["opening_word_type"] * df["opening_word_type"]
            + w["visual_salience"]   * df["visual_salience"]
            + w["pattern_interrupt"] * df["pattern_interrupt"]
            + w["sentence_rhythm"]   * df["sentence_rhythm"]
            + w["curiosity_gap"]     * df["curiosity_gap"]
        )

        logger.info(
            f"Hook scores: mean={df['hook_score'].mean():.4f}  "
            f"std={df['hook_score'].std():.4f}  "
            f"min={df['hook_score'].min():.4f}  "
            f"max={df['hook_score'].max():.4f}"
        )
        return df
