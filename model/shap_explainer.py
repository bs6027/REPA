"""
shap_explainer.py
─────────────────
SHAP-based explainability for the MultiTargetEngagementModel.

Provides:
  • Per-prediction SHAP waterfall values (which features drove score up/down)
  • Aggregated global importance
  • Top-K feature summary formatted for the dashboard SHAP bar (Component 6)
  • Counterfactual "what-if" helpers used by the dashboard Panel 6
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from multi_target_model import MultiTargetEngagementModel, TARGET_COLUMNS

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────
@dataclass
class FeatureContribution:
    feature: str
    shap_value: float          # signed SHAP value in log-space
    contribution_pct: float    # |shap| / sum(|shap|) * 100
    direction: str             # "positive" | "negative"
    base_value: float


@dataclass
class PredictionExplanation:
    target: str
    prediction: float
    base_value: float
    top_features: List[FeatureContribution]
    all_shap_values: np.ndarray
    feature_names: List[str]


@dataclass
class GlobalImportance:
    target: str
    importance_df: pd.DataFrame   # columns: feature, mean_abs_shap


# ─────────────────────────────────────────────────────────────────
# Main explainer
# ─────────────────────────────────────────────────────────────────
class EngagementSHAPExplainer:
    """
    Wraps shap.TreeExplainer for all three model heads.

    Usage
    ─────
    explainer = EngagementSHAPExplainer(model, feature_names)
    explainer.fit(X_background)          # background dataset for TreeExplainer
    exp = explainer.explain_one(x_row, predictions_dict)
    dashboard_payload = explainer.dashboard_payload(x_row, predictions_dict, top_k=6)
    """

    def __init__(
        self,
        model: MultiTargetEngagementModel,
        feature_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.feature_names = feature_names or model._feature_names or []
        self._explainers: Dict[str, shap.TreeExplainer] = {}
        self._background: Optional[np.ndarray] = None

    # ── setup ─────────────────────────────────────────────────────
    def fit(
        self,
        X_background: np.ndarray,
        max_background_samples: int = 200,
    ) -> "EngagementSHAPExplainer":
        """
        Initialise one TreeExplainer per head using a background dataset.

        X_background should be a representative sample of training data —
        typically shap.sample(X_train, 200).
        """
        n = min(max_background_samples, len(X_background))
        bg = shap.sample(X_background, n) if len(X_background) > n else X_background
        self._background = bg

        for target, head in self.model.heads.items():
            logger.info("Building TreeExplainer for '%s' head...", target)
            self._explainers[target] = shap.TreeExplainer(
                head.booster,
                data=bg,
                feature_perturbation="interventional",
                model_output="raw",
            )

        logger.info("EngagementSHAPExplainer ready for %d targets.", len(self._explainers))
        return self

    # ── per-sample explanation ────────────────────────────────────
    def explain_one(
        self,
        x: np.ndarray,
        predictions: Dict[str, float],
        top_k: int = 10,
    ) -> Dict[str, PredictionExplanation]:
        """
        Explain a single sample across all targets.

        Parameters
        ----------
        x          : (1, n_features) or (n_features,) array
        predictions: dict mapping target → predicted value (from model.predict)
        top_k      : number of top features to return per target

        Returns
        -------
        dict mapping target → PredictionExplanation
        """
        x2d = x.reshape(1, -1) if x.ndim == 1 else x
        explanations: Dict[str, PredictionExplanation] = {}

        for target, explainer in self._explainers.items():
            sv = explainer.shap_values(x2d)
            # sv shape: (1, n_features) for regression
            sv_row = sv[0] if sv.ndim == 2 else sv

            base_value = float(explainer.expected_value)
            pred = predictions.get(target, float(np.expm1(base_value + sv_row.sum())))

            top = self._top_k_contributions(sv_row, top_k, base_value)
            explanations[target] = PredictionExplanation(
                target=target,
                prediction=pred,
                base_value=base_value,
                top_features=top,
                all_shap_values=sv_row,
                feature_names=self.feature_names,
            )

        return explanations

    # ── batch shap values ─────────────────────────────────────────
    def shap_values_batch(
        self,
        X: np.ndarray,
        target: str = "likes",
    ) -> np.ndarray:
        """Return (N, n_features) SHAP matrix for one target."""
        explainer = self._explainers.get(target)
        if explainer is None:
            raise KeyError(f"No explainer for target '{target}'.")
        return explainer.shap_values(X)

    # ── global importance ─────────────────────────────────────────
    def global_importance(
        self,
        X: np.ndarray,
        target: str = "likes",
    ) -> GlobalImportance:
        """
        Compute mean |SHAP| over X for a given target.
        """
        sv = self.shap_values_batch(X, target)
        mean_abs = np.abs(sv).mean(axis=0)
        names = self.feature_names or [f"f{i}" for i in range(len(mean_abs))]
        df = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return GlobalImportance(target=target, importance_df=df)

    # ── dashboard payload ─────────────────────────────────────────
    def dashboard_payload(
        self,
        x: np.ndarray,
        predictions: Dict[str, float],
        top_k: int = 6,
    ) -> Dict:
        """
        Build the JSON-serialisable payload for the dashboard SHAP bar (Panel 5).

        Shape
        ─────
        {
          "per_target": {
            "likes": [{"feature": "hook_score", "pct": 22.3, "direction": "positive"}, ...],
            ...
          },
          "combined": [{"feature": ..., "pct": ..., "direction": ...}, ...]
        }
        """
        explanations = self.explain_one(x, predictions, top_k=top_k)
        per_target: Dict[str, List[Dict]] = {}

        for target, exp in explanations.items():
            per_target[target] = [
                {
                    "feature": fc.feature,
                    "shap_value": round(fc.shap_value, 4),
                    "contribution_pct": round(fc.contribution_pct, 1),
                    "direction": fc.direction,
                }
                for fc in exp.top_features
            ]

        # Combined: average absolute SHAP across all three targets, renormalise
        combined = self._combine_top_features(explanations, top_k)

        return {"per_target": per_target, "combined": combined}

    # ── counterfactual helpers ────────────────────────────────────
    def counterfactual_impact(
        self,
        x: np.ndarray,
        feature_idx: int,
        new_value: float,
        target: str = "likes",
    ) -> Dict:
        """
        Estimate engagement change if feature at `feature_idx` is set to `new_value`.
        Used by the dashboard "What-if" Panel 6.

        Returns delta_prediction and direction.
        """
        x2d = x.reshape(1, -1).copy()
        original = x2d[0, feature_idx]

        preds_before = self.model.predict(x2d)
        before = float(preds_before[target].iloc[0])

        x2d[0, feature_idx] = new_value
        preds_after = self.model.predict(x2d)
        after = float(preds_after[target].iloc[0])

        delta = after - before
        return {
            "feature_idx": feature_idx,
            "feature_name": self.feature_names[feature_idx] if self.feature_names else f"f{feature_idx}",
            "original_value": float(original),
            "new_value": float(new_value),
            "target": target,
            "before": before,
            "after": after,
            "delta": delta,
            "delta_pct": round(delta / (before + 1e-6) * 100, 2),
            "direction": "increase" if delta > 0 else "decrease",
        }

    def multi_feature_counterfactual(
        self,
        x: np.ndarray,
        changes: Dict[int, float],
    ) -> Dict:
        """Apply multiple feature changes simultaneously."""
        x2d = x.reshape(1, -1).copy()
        preds_before = self.model.predict(x2d)

        for idx, val in changes.items():
            x2d[0, idx] = val

        preds_after = self.model.predict(x2d)

        result = {}
        for col in TARGET_COLUMNS:
            before = float(preds_before[col].iloc[0])
            after = float(preds_after[col].iloc[0])
            result[col] = {
                "before": before,
                "after": after,
                "delta": after - before,
                "delta_pct": round((after - before) / (before + 1e-6) * 100, 2),
            }
        return result

    # ── internal helpers ──────────────────────────────────────────
    def _top_k_contributions(
        self,
        shap_values: np.ndarray,
        k: int,
        base_value: float,
    ) -> List[FeatureContribution]:
        total_abs = np.abs(shap_values).sum() + 1e-9
        top_idx = np.argsort(np.abs(shap_values))[::-1][:k]
        names = self.feature_names or [f"f{i}" for i in range(len(shap_values))]

        contributions = []
        for idx in top_idx:
            sv = float(shap_values[idx])
            contributions.append(FeatureContribution(
                feature=names[idx],
                shap_value=sv,
                contribution_pct=float(abs(sv) / total_abs * 100),
                direction="positive" if sv > 0 else "negative",
                base_value=base_value,
            ))
        return contributions

    def _combine_top_features(
        self,
        explanations: Dict[str, PredictionExplanation],
        top_k: int,
    ) -> List[Dict]:
        # Aggregate |SHAP| across targets per feature
        feature_scores: Dict[str, float] = {}
        feature_dirs: Dict[str, List[str]] = {}

        for exp in explanations.values():
            for i, sv in enumerate(exp.all_shap_values):
                name = self.feature_names[i] if i < len(self.feature_names) else f"f{i}"
                feature_scores[name] = feature_scores.get(name, 0.0) + abs(sv)
                feature_dirs.setdefault(name, []).append("positive" if sv > 0 else "negative")

        total = sum(feature_scores.values()) + 1e-9
        ranked = sorted(feature_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        return [
            {
                "feature": name,
                "contribution_pct": round(score / total * 100, 1),
                "direction": max(set(feature_dirs[name]), key=feature_dirs[name].count),
            }
            for name, score in ranked
        ]

    # ── serialisation ─────────────────────────────────────────────
    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "explainers": self._explainers,
                "background": self._background,
                "feature_names": self.feature_names,
            },
            p,
        )
        logger.info("SHAPExplainer saved → %s", p)

    def load(self, path: str) -> None:
        state = joblib.load(path)
        self._explainers = state["explainers"]
        self._background = state["background"]
        self.feature_names = state["feature_names"]
        logger.info("SHAPExplainer loaded from %s", path)
