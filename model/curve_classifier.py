"""
curve_classifier.py
───────────────────
Classifies the engagement trajectory of a post into one of four shapes:

    SPIKE_AND_DIE    — fast peak, rapid falloff
    SLOW_BURN        — steady, delayed peak
    STEADY           — flat, consistent engagement across all windows
    VIRAL_BREAKOUT   — exponential growth reaching T+48h peak

The classifier takes T+1h, T+6h, T+48h engagement predictions (or actuals)
and outputs a shape label + shape-adjusted 48h total.

Two modes:
  1. Rule-based (fast, interpretable, no training data needed)
  2. ML-based (LightGBM trained on historical shape labels)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Shape labels
# ─────────────────────────────────────────────────────────────────
class CurveShape(str, Enum):
    SPIKE_AND_DIE = "spike_and_die"
    SLOW_BURN = "slow_burn"
    STEADY = "steady"
    VIRAL_BREAKOUT = "viral_breakout"


SHAPE_MULTIPLIERS: Dict[str, float] = {
    CurveShape.SPIKE_AND_DIE: 0.85,    # 15% less than raw sum — short tail
    CurveShape.SLOW_BURN: 1.10,        # accumulates past 48h
    CurveShape.STEADY: 1.00,           # neutral
    CurveShape.VIRAL_BREAKOUT: 1.35,   # viral cascade effect
}

SHAPE_DESCRIPTIONS: Dict[str, str] = {
    CurveShape.SPIKE_AND_DIE: "Fast peak in first hour, rapid decay. Common for trend-hijack posts.",
    CurveShape.SLOW_BURN: "Low initial engagement, gradual build. Common for evergreen/educational content.",
    CurveShape.STEADY: "Flat, consistent engagement across all time windows.",
    CurveShape.VIRAL_BREAKOUT: "Exponential growth toward T+48h. Indicates cascade/algorithm boost.",
}


# ─────────────────────────────────────────────────────────────────
# Feature engineering for the curve
# ─────────────────────────────────────────────────────────────────
def _extract_curve_features(
    t1h: np.ndarray,
    t6h: np.ndarray,
    t48h: np.ndarray,
) -> np.ndarray:
    """
    Derive ratio/slope features from the three-point engagement curve.

    Returns a (N, 8) feature matrix.
    """
    eps = 1e-6  # avoid division by zero

    # ratios
    r6_1 = t6h / (t1h + eps)          # acceleration in first 6h
    r48_6 = t48h / (t6h + eps)        # tail-to-mid ratio
    r48_1 = t48h / (t1h + eps)        # full-span ratio

    # slopes (log-space)
    log_t1 = np.log1p(t1h)
    log_t6 = np.log1p(t6h)
    log_t48 = np.log1p(t48h)

    slope_early = log_t6 - log_t1     # early acceleration
    slope_late = log_t48 - log_t6     # late acceleration
    curvature = slope_late - slope_early  # concavity

    # normalised peak position
    total = t1h + t6h + t48h + eps
    peak_early_frac = t1h / total

    return np.column_stack([
        r6_1, r48_6, r48_1,
        slope_early, slope_late, curvature,
        peak_early_frac,
        log_t48,  # absolute magnitude matters for viral
    ])


FEATURE_NAMES = [
    "r6_1", "r48_6", "r48_1",
    "slope_early", "slope_late", "curvature",
    "peak_early_frac", "log_t48",
]


# ─────────────────────────────────────────────────────────────────
# Rule-based classifier
# ─────────────────────────────────────────────────────────────────
def _rule_based_classify(
    t1h: float,
    t6h: float,
    t48h: float,
) -> CurveShape:
    """
    Deterministic heuristic classifier. Used as fallback and for labelling
    historical data when ground-truth shapes aren't available.

    Decision logic
    ──────────────
    VIRAL_BREAKOUT  : t48h > 4× t6h  AND  t6h > 2× t1h
    SPIKE_AND_DIE   : t1h > t6h  OR  (t6h > t48h × 1.5)
    SLOW_BURN       : t48h > 3× t1h  AND  t1h < t6h × 0.5
    STEADY          : everything else
    """
    eps = 1e-6
    r48_6 = t48h / (t6h + eps)
    r6_1 = t6h / (t1h + eps)
    r48_1 = t48h / (t1h + eps)

    if r48_6 > 4.0 and r6_1 > 2.0:
        return CurveShape.VIRAL_BREAKOUT
    if t1h > t6h + eps or t6h > t48h * 1.5:
        return CurveShape.SPIKE_AND_DIE
    if r48_1 > 3.0 and t1h < t6h * 0.5:
        return CurveShape.SLOW_BURN
    return CurveShape.STEADY


def label_dataset(
    df: pd.DataFrame,
    col_t1h: str = "engagement_t1h",
    col_t6h: str = "engagement_t6h",
    col_t48h: str = "engagement_t48h",
) -> pd.Series:
    """
    Apply rule-based classifier row-wise to produce shape labels for a dataset.
    Used to create pseudo-labels for ML head training when ground truth is unavailable.
    """
    return df.apply(
        lambda r: _rule_based_classify(r[col_t1h], r[col_t6h], r[col_t48h]),
        axis=1,
    )


def _normalize_labels(labels: np.ndarray) -> np.ndarray:
    """Convert labels to canonical string values used by the classifier."""
    norm: List[str] = []
    for lab in labels:
        if isinstance(lab, CurveShape):
            norm.append(lab.value)
        else:
            raw = str(lab)
            if raw.startswith("CurveShape."):
                raw = raw.split(".", 1)[1].lower()
            elif raw.lower().startswith("curveshap"):
                # Defensive handling for truncated enum-string artifacts from numpy casting.
                raw = CurveShape.SLOW_BURN.value
            norm.append(raw)
    return np.asarray(norm, dtype=object)


def _label_distribution(labels: np.ndarray) -> Dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def _rule_based_classify_relaxed(
    t1h: float,
    t6h: float,
    t48h: float,
) -> CurveShape:
    """Relaxed thresholds to increase pseudo-label diversity on skewed datasets."""
    eps = 1e-6
    r48_6 = t48h / (t6h + eps)
    r6_1 = t6h / (t1h + eps)
    r48_1 = t48h / (t1h + eps)

    if r48_6 > 2.5 and r6_1 > 1.3:
        return CurveShape.VIRAL_BREAKOUT
    if t1h > (t6h * 1.05) or t6h > (t48h * 1.10):
        return CurveShape.SPIKE_AND_DIE
    if r48_1 > 1.8 and t1h < (t6h * 0.9):
        return CurveShape.SLOW_BURN
    return CurveShape.STEADY


# ─────────────────────────────────────────────────────────────────
# Prediction result
# ─────────────────────────────────────────────────────────────────
@dataclass
class CurvePrediction:
    shape: CurveShape
    shape_confidence: float              # P(predicted class)
    shape_probabilities: Dict[str, float]
    t1h: float
    t6h: float
    t48h: float
    adjusted_48h_total: float
    description: str
    multiplier_applied: float


# ─────────────────────────────────────────────────────────────────
# ML Curve Classifier
# ─────────────────────────────────────────────────────────────────
class CurveClassifier:
    """
    LightGBM classifier trained on (t1h, t6h, t48h) → CurveShape.

    Falls back to rule-based classification if model hasn't been trained yet.
    """

    def __init__(self, model_path: Optional[str] = None):
        self._model: Optional[lgb.LGBMClassifier] = None
        self._le = LabelEncoder()
        self._fitted = False

        if model_path and Path(model_path).exists():
            self.load(model_path)

    # ── training ──────────────────────────────────────────────────
    def fit(
        self,
        t1h: np.ndarray,
        t6h: np.ndarray,
        t48h: np.ndarray,
        labels: Optional[np.ndarray] = None,
        X_val_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        y_val: Optional[np.ndarray] = None,
        min_class_count: int = 20,
        min_minority_frac: float = 0.02,
    ) -> "CurveClassifier":
        """
        Train on three-point engagement curves.

        If `labels` is None, uses rule-based classifier to generate pseudo-labels.
        """
        X = _extract_curve_features(t1h, t6h, t48h)

        if labels is None:
            logger.info("No labels supplied — using rule-based pseudo-labelling.")
            labels = np.array([
                _rule_based_classify(t1, t6, t48).value
                for t1, t6, t48 in zip(t1h, t6h, t48h)
            ], dtype=object)

        labels = _normalize_labels(np.asarray(labels, dtype=object))
        label_dist = _label_distribution(labels)
        logger.info("Initial curve label distribution: %s", label_dist)

        # If labels are present but highly skewed, try relaxed rules once.
        vals, cnts = np.unique(labels, return_counts=True)
        min_count = int(cnts.min()) if len(cnts) else 0
        min_frac = float(cnts.min() / len(labels)) if len(cnts) else 0.0
        if len(vals) > 1 and (min_count < min_class_count or min_frac < min_minority_frac):
            relaxed_labels = np.array([
                _rule_based_classify_relaxed(t1, t6, t48).value
                for t1, t6, t48 in zip(t1h, t6h, t48h)
            ], dtype=object)
            relaxed_dist = _label_distribution(relaxed_labels)

            r_vals, r_cnts = np.unique(relaxed_labels, return_counts=True)
            r_min_count = int(r_cnts.min()) if len(r_cnts) else 0
            r_min_frac = float(r_cnts.min() / len(relaxed_labels)) if len(relaxed_labels) else 0.0
            if len(r_vals) > 1 and r_min_count >= min_class_count and r_min_frac >= min_minority_frac:
                labels = relaxed_labels
                label_dist = relaxed_dist
                vals, cnts = r_vals, r_cnts
                min_count, min_frac = r_min_count, r_min_frac
                logger.info("Using relaxed curve labels due to imbalance. Distribution: %s", label_dist)

        unique_labels = vals
        if len(unique_labels) < 2:
            only_label = unique_labels[0] if len(unique_labels) else "<none>"
            logger.warning(
                "CurveClassifier only observed one shape class (%s). "
                "N=%d. Skipping LightGBM training and using rule-based fallback.",
                only_label,
                len(labels),
            )
            self._model = None
            self._le.fit(labels)
            self._fitted = False
            return self

        if min_count < min_class_count or min_frac < min_minority_frac:
            logger.warning(
                "Curve labels remain highly imbalanced after relabel attempt (min_count=%d, min_frac=%.4f). "
                "Using rule-based fallback.",
                min_count,
                min_frac,
            )
            self._model = None
            self._le.fit(labels)
            self._fitted = False
            return self

        y = self._le.fit_transform(labels)

        lgb_params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "objective": "multiclass",
            "num_class": len(self._le.classes_),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        self._model = lgb.LGBMClassifier(**lgb_params)

        fit_kwargs: Dict = {}
        if X_val_tuple is not None and y_val is not None:
            X_val = _extract_curve_features(*X_val_tuple)
            y_val_norm = _normalize_labels(np.asarray(y_val, dtype=object))
            known = np.isin(y_val_norm, self._le.classes_)
            if known.any():
                y_val_enc = self._le.transform(y_val_norm[known])
                fit_kwargs = {
                    "eval_set": [(X_val[known], y_val_enc)],
                    "callbacks": [
                        lgb.early_stopping(30, verbose=False),
                        lgb.log_evaluation(period=-1),
                    ],
                }

        self._model.fit(X, y, **fit_kwargs)
        self._fitted = True
        logger.info("CurveClassifier fitted. Classes: %s", list(self._le.classes_))
        return self

    # ── inference ─────────────────────────────────────────────────
    def predict_one(
        self,
        t1h: float,
        t6h: float,
        t48h: float,
    ) -> CurvePrediction:
        shape, probs = self._predict_shape(
            np.array([t1h]),
            np.array([t6h]),
            np.array([t48h]),
        )
        s = shape[0]
        mult = SHAPE_MULTIPLIERS[s]
        return CurvePrediction(
            shape=s,
            shape_confidence=float(probs[0].get(s, 0.0)),
            shape_probabilities=probs[0],
            t1h=t1h,
            t6h=t6h,
            t48h=t48h,
            adjusted_48h_total=float(t48h * mult),
            description=SHAPE_DESCRIPTIONS[s],
            multiplier_applied=mult,
        )

    def predict_batch(
        self,
        t1h: np.ndarray,
        t6h: np.ndarray,
        t48h: np.ndarray,
    ) -> pd.DataFrame:
        shapes, probs = self._predict_shape(t1h, t6h, t48h)
        records = []
        for i, (s, p) in enumerate(zip(shapes, probs)):
            mult = SHAPE_MULTIPLIERS[s]
            records.append({
                "shape": s,
                "confidence": p.get(s, 0.0),
                "adjusted_48h_total": t48h[i] * mult,
                "multiplier": mult,
                **{f"prob_{k}": v for k, v in p.items()},
            })
        return pd.DataFrame(records)

    def _predict_shape(
        self,
        t1h: np.ndarray,
        t6h: np.ndarray,
        t48h: np.ndarray,
    ) -> Tuple[List[CurveShape], List[Dict[str, float]]]:
        X = _extract_curve_features(t1h, t6h, t48h)

        if self._fitted and self._model is not None:
            proba = self._model.predict_proba(X)
            class_labels = self._le.classes_
            shapes = [CurveShape(class_labels[np.argmax(p)]) for p in proba]
            probs = [
                {cls: float(proba[i][j]) for j, cls in enumerate(class_labels)}
                for i in range(len(proba))
            ]
        else:
            # fallback: rule-based
            logger.warning("CurveClassifier not fitted — using rule-based fallback.")
            shapes = [
                _rule_based_classify(float(t1), float(t6), float(t48))
                for t1, t6, t48 in zip(t1h, t6h, t48h)
            ]
            probs = [{s: 1.0} for s in shapes]

        return shapes, probs

    # ── evaluation ────────────────────────────────────────────────
    def evaluate(
        self,
        t1h: np.ndarray,
        t6h: np.ndarray,
        t48h: np.ndarray,
        y_true: np.ndarray,
    ) -> Dict:
        shapes, _ = self._predict_shape(t1h, t6h, t48h)
        y_pred = np.array([s.value for s in shapes])
        report = classification_report(y_true, y_pred, output_dict=True)
        logger.info("CurveClassifier evaluation:\n%s", classification_report(y_true, y_pred))
        return report

    # ── serialisation ─────────────────────────────────────────────
    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "le": self._le, "fitted": self._fitted}, p)
        logger.info("CurveClassifier saved → %s", p)

    def load(self, path: str) -> None:
        state = joblib.load(path)
        self._model = state["model"]
        self._le = state["le"]
        self._fitted = state["fitted"]
        logger.info("CurveClassifier loaded from %s", path)


# ─────────────────────────────────────────────────────────────────
# Convenience: adjust raw 48h predictions by curve shape
# ─────────────────────────────────────────────────────────────────
def apply_shape_adjustment(
    raw_48h: np.ndarray,
    shapes: List[CurveShape],
) -> np.ndarray:
    """
    Apply per-shape multiplier to raw 48h engagement predictions.
    This improves final accuracy because spike-and-die posts are
    systematically over-predicted at T+48h by raw regressors.
    """
    mults = np.array([SHAPE_MULTIPLIERS[s] for s in shapes])
    return raw_48h * mults
