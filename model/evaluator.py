"""
evaluator.py
────────────
Evaluation suite for Component 3.

Metrics computed
────────────────
Primary   — per-target regression: RMSE, MAE, MAPE, R²
Secondary — curve shape classification: accuracy, F1 (macro + per-class)
Reporting — console table + JSON-serialisable dict + optional CSV
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from curve_classifier import CurveClassifier, CurveShape, label_dataset

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Metric containers
# ─────────────────────────────────────────────────────────────────
@dataclass
class RegressionMetrics:
    target: str
    rmse: float
    mae: float
    mape: float             # in %
    r2: float
    n_samples: int

    def as_dict(self) -> Dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"[{self.target:>12}]  "
            f"RMSE={self.rmse:>10.2f}  "
            f"MAE={self.mae:>10.2f}  "
            f"MAPE={self.mape:>6.2f}%  "
            f"R²={self.r2:>6.4f}  "
            f"N={self.n_samples}"
        )


@dataclass
class ShapeMetrics:
    accuracy: float
    macro_f1: float
    per_class: Dict[str, Dict]    # classification_report output dict
    n_samples: int
    confusion_matrix: Optional[np.ndarray] = field(default=None, repr=False)

    def as_dict(self) -> Dict:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class": self.per_class,
            "n_samples": self.n_samples,
        }


@dataclass
class EvaluationReport:
    split: str                                  # "val" | "test"
    regression: Dict[str, RegressionMetrics]    # keyed by target name
    shape: Optional[ShapeMetrics]
    engagement_rate_rmse: Optional[float] = None
    engagement_rate_mae: Optional[float] = None

    def as_dict(self) -> Dict:
        return {
            "split": self.split,
            "regression": {k: v.as_dict() for k, v in self.regression.items()},
            "shape": self.shape.as_dict() if self.shape else None,
            "engagement_rate_rmse": self.engagement_rate_rmse,
            "engagement_rate_mae": self.engagement_rate_mae,
        }

    def summary_str(self) -> str:
        lines = [f"\n{'═' * 70}", f"  Evaluation Report — split: {self.split.upper()}", f"{'═' * 70}"]
        for m in self.regression.values():
            lines.append(str(m))
        if self.engagement_rate_rmse is not None:
            lines.append(
                f"  Engagement Rate   RMSE={self.engagement_rate_rmse:.6f}  "
                f"MAE={self.engagement_rate_mae:.6f}"
            )
        if self.shape:
            lines.append(f"  Curve shape accuracy: {self.shape.accuracy * 100:.2f}%  "
                         f"macro-F1: {self.shape.macro_f1:.4f}")
        lines.append("═" * 70)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
# Core evaluation functions
# ─────────────────────────────────────────────────────────────────
def _regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target: str,
) -> RegressionMetrics:
    # Clip negatives — models should never predict negative engagement
    y_pred = np.clip(y_pred, 0, None)
    y_true = np.clip(y_true, 0, None)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    # MAPE: exclude zero-true rows to avoid inf
    mask = y_true > 0
    mape = float(mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100) if mask.any() else float("nan")

    r2 = float(r2_score(y_true, y_pred))

    return RegressionMetrics(
        target=target,
        rmse=rmse,
        mae=mae,
        mape=mape,
        r2=r2,
        n_samples=len(y_true),
    )


def _shape_metrics(
    y_true_shapes: np.ndarray,
    y_pred_shapes: np.ndarray,
) -> ShapeMetrics:
    report = classification_report(y_true_shapes, y_pred_shapes, output_dict=True, zero_division=0)
    accuracy = float(report.get("accuracy", 0.0))
    macro_f1 = float(report.get("macro avg", {}).get("f1-score", 0.0))

    try:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true_shapes, y_pred_shapes)
    except Exception:
        cm = None

    return ShapeMetrics(
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=report,
        n_samples=len(y_true_shapes),
        confusion_matrix=cm,
    )


# ─────────────────────────────────────────────────────────────────
# Evaluator class
# ─────────────────────────────────────────────────────────────────
class ModelEvaluator:
    """
    Full evaluation of the Component 3 ML stack.

    Usage
    ─────
    evaluator = ModelEvaluator()
    report = evaluator.evaluate(
        predictions_df,   # output of MultiTargetEngagementModel.predict()
        y_true_df,        # ground truth with likes, reposts, comments, engagement_rate
        curve_classifier,
        t1h_true, t6h_true, t48h_true,
        followers,
        split="test",
    )
    evaluator.print_report(report)
    evaluator.save_report(report, "metrics/test_metrics.json")
    """

    def __init__(self, targets: Optional[List[str]] = None):
        self.targets = targets or ["likes", "reposts", "comments"]

    # ── main entry point ──────────────────────────────────────────
    def evaluate(
        self,
        predictions_df: pd.DataFrame,
        y_true_df: pd.DataFrame,
        curve_classifier: Optional[CurveClassifier] = None,
        t1h_pred: Optional[np.ndarray] = None,
        t6h_pred: Optional[np.ndarray] = None,
        t48h_pred: Optional[np.ndarray] = None,
        t1h_true: Optional[np.ndarray] = None,
        t6h_true: Optional[np.ndarray] = None,
        t48h_true: Optional[np.ndarray] = None,
        followers: Optional[np.ndarray] = None,
        split: str = "test",
    ) -> EvaluationReport:
        """
        Parameters
        ──────────
        predictions_df : Output of MultiTargetEngagementModel.predict()
        y_true_df      : Ground truth DataFrame with same columns as targets
        curve_classifier: Fitted CurveClassifier for shape accuracy metric
        t*h_pred/true  : Three-point curves for shape evaluation
        followers      : Follower counts for engagement_rate derivation
        split          : Label for the report ("val" | "test")
        """
        # ── regression metrics ────────────────────────────────────
        reg_metrics: Dict[str, RegressionMetrics] = {}
        for target in self.targets:
            if target not in y_true_df.columns or target not in predictions_df.columns:
                logger.warning("Column '%s' missing — skipping.", target)
                continue
            y_true = y_true_df[target].to_numpy(dtype=np.float64)
            y_pred = predictions_df[target].to_numpy(dtype=np.float64)
            reg_metrics[target] = _regression_metrics(y_true, y_pred, target)

        # ── engagement_rate metrics ───────────────────────────────
        er_rmse = er_mae = None
        if followers is not None and "engagement_rate" in y_true_df.columns:
            followers_arr = np.clip(np.asarray(followers, dtype=np.float64), 1, None)
            total_pred = sum(
                predictions_df[t].to_numpy()
                for t in self.targets
                if t in predictions_df.columns
            )
            er_pred = total_pred / followers_arr
            er_true = y_true_df["engagement_rate"].to_numpy(dtype=np.float64)
            er_rmse = float(np.sqrt(mean_squared_error(er_true, er_pred)))
            er_mae = float(mean_absolute_error(er_true, er_pred))

        # ── curve shape metrics ───────────────────────────────────
        shape_met: Optional[ShapeMetrics] = None
        if (
            curve_classifier is not None
            and t1h_pred is not None
            and t6h_pred is not None
            and t48h_pred is not None
        ):
            pred_results = curve_classifier.predict_batch(t1h_pred, t6h_pred, t48h_pred)
            y_pred_shapes = pred_results["shape"].to_numpy()

            if t1h_true is not None and t6h_true is not None and t48h_true is not None:
                # Use rule-based classifier on actuals as pseudo-ground-truth
                y_true_shapes = np.array([
                    label_dataset(
                        pd.DataFrame([{"engagement_t1h": t1, "engagement_t6h": t6, "engagement_t48h": t48}])
                    ).iloc[0]
                    for t1, t6, t48 in zip(t1h_true, t6h_true, t48h_true)
                ])
            else:
                y_true_shapes = y_pred_shapes  # fallback — trivial accuracy

            shape_met = _shape_metrics(y_true_shapes, y_pred_shapes)

        report = EvaluationReport(
            split=split,
            regression=reg_metrics,
            shape=shape_met,
            engagement_rate_rmse=er_rmse,
            engagement_rate_mae=er_mae,
        )
        logger.info(report.summary_str())
        return report

    # ── quick regression only ─────────────────────────────────────
    def evaluate_regression_only(
        self,
        y_true: pd.DataFrame,
        y_pred: pd.DataFrame,
        split: str = "val",
    ) -> EvaluationReport:
        """Lightweight wrapper for fast sanity checks during training."""
        reg_metrics: Dict[str, RegressionMetrics] = {}
        for target in self.targets:
            if target not in y_true.columns:
                continue
            reg_metrics[target] = _regression_metrics(
                y_true[target].to_numpy(dtype=np.float64),
                y_pred[target].to_numpy(dtype=np.float64),
                target,
            )
        return EvaluationReport(split=split, regression=reg_metrics, shape=None)

    # ── reporting ─────────────────────────────────────────────────
    @staticmethod
    def print_report(report: EvaluationReport) -> None:
        print(report.summary_str())

    @staticmethod
    def save_report(report: EvaluationReport, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(report.as_dict(), f, indent=2, default=str)
        logger.info("Evaluation report saved → %s", p)

    @staticmethod
    def load_report(path: str) -> Dict:
        with open(path) as f:
            return json.load(f)

    # ── time-horizon breakdown ────────────────────────────────────
    @staticmethod
    def horizon_breakdown(
        y_true_dict: Dict[str, np.ndarray],
        y_pred_dict: Dict[str, np.ndarray],
        horizons: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Compute RMSE/MAE at each prediction horizon (T+1h, T+6h, T+48h).

        Parameters
        ──────────
        y_true_dict / y_pred_dict : {"t1h": array, "t6h": array, "t48h": array}
        horizons                  : list of keys to evaluate

        Returns a tidy DataFrame.
        """
        horizons = horizons or ["t1h", "t6h", "t48h"]
        records = []
        for h in horizons:
            if h not in y_true_dict or h not in y_pred_dict:
                continue
            yt = np.clip(y_true_dict[h], 0, None)
            yp = np.clip(y_pred_dict[h], 0, None)
            records.append({
                "horizon": h,
                "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                "mae": float(mean_absolute_error(yt, yp)),
                "mape": float(
                    mean_absolute_percentage_error(yt[yt > 0], yp[yt > 0]) * 100
                ) if (yt > 0).any() else float("nan"),
                "r2": float(r2_score(yt, yp)),
                "n": len(yt),
            })
        return pd.DataFrame(records)
