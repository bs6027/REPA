"""
multi_target_model.py
─────────────────────
Three independent gradient-boosted regression heads for:
  • likes
  • reposts
  • comments

Each head learns separate psychological drivers.
Final engagement_rate is derived from their outputs + followers count.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Default hyper-parameters per target
# (overridden by Optuna in model_trainer.py)
# ─────────────────────────────────────────────
DEFAULT_XGB_PARAMS: Dict = {
    "n_estimators": 800,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

DEFAULT_LGB_PARAMS: Dict = {
    "n_estimators": 800,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "regression",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

TARGET_COLUMNS: List[str] = ["likes", "reposts", "comments"]


@dataclass
class ModelConfig:
    """Configuration for the multi-target model."""
    backend: str = "lightgbm"           # "lightgbm" | "xgboost"
    targets: List[str] = field(default_factory=lambda: TARGET_COLUMNS)
    log_transform_targets: bool = True  # log1p targets to stabilise variance
    use_scaler: bool = False            # tree models don't need scaling; kept for ablation
    early_stopping_rounds: int = 50
    eval_metric_lgb: str = "rmse"
    eval_metric_xgb: str = "rmse"
    model_dir: str = "models/component3"


class SingleTargetHead(BaseEstimator, RegressorMixin):
    """
    One regression head wrapping either LightGBM or XGBoost.
    Handles log-transform, fitting, prediction, and serialisation.
    """

    def __init__(
        self,
        target: str,
        backend: str = "lightgbm",
        params: Optional[Dict] = None,
        log_transform: bool = True,
        early_stopping_rounds: int = 50,
    ):
        self.target = target
        self.backend = backend
        self.params = params or {}
        self.log_transform = log_transform
        self.early_stopping_rounds = early_stopping_rounds
        self._model = None

    # ── build model ──────────────────────────────────────────────────
    def _build_model(self):
        if self.backend == "lightgbm":
            p = {**DEFAULT_LGB_PARAMS, **self.params}
            return lgb.LGBMRegressor(**p)
        elif self.backend == "xgboost":
            p = {**DEFAULT_XGB_PARAMS, **self.params}
            return xgb.XGBRegressor(**p)
        else:
            raise ValueError(f"Unknown backend: {self.backend!r}")

    # ── transforms ───────────────────────────────────────────────────
    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        return np.log1p(np.clip(y, 0, None)) if self.log_transform else y

    def _inverse_transform_y(self, y: np.ndarray) -> np.ndarray:
        return np.expm1(y) if self.log_transform else y

    # ── sklearn interface ─────────────────────────────────────────────
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "SingleTargetHead":
        self._model = self._build_model()
        y_tr = self._transform_y(y_train)

        fit_kwargs: Dict = {}

        if X_val is not None and y_val is not None:
            y_v = self._transform_y(y_val)
            if self.backend == "lightgbm":
                fit_kwargs = {
                    "eval_set": [(X_val, y_v)],
                    "callbacks": [
                        lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                        lgb.log_evaluation(period=-1),
                    ],
                }
            elif self.backend == "xgboost":
                fit_kwargs = {
                    "eval_set": [(X_val, y_v)],
                    "verbose": False,
                }

        self._model.fit(X_train, y_tr, **fit_kwargs)
        logger.info(
            "[%s] Fitted %s head. Best iteration: %s",
            self.target,
            self.backend,
            getattr(self._model, "best_iteration_", "n/a"),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"Head '{self.target}' has not been fitted.")
        raw = self._model.predict(X)
        return np.clip(self._inverse_transform_y(raw), 0, None)

    # ── SHAP access ───────────────────────────────────────────────────
    @property
    def booster(self):
        """Return the underlying booster for SHAP explainability."""
        if self.backend == "lightgbm":
            return self._model.booster_
        elif self.backend == "xgboost":
            return self._model.get_booster()
        return self._model

    @property
    def feature_importances_(self) -> np.ndarray:
        return self._model.feature_importances_

    # ── serialisation ─────────────────────────────────────────────────
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved %s head → %s", self.target, path)

    @classmethod
    def load(cls, path: Path) -> "SingleTargetHead":
        obj = joblib.load(path)
        logger.info("Loaded head from %s", path)
        return obj


class MultiTargetEngagementModel:
    """
    Three SingleTargetHead instances (likes, reposts, comments) + engagement_rate derivation.

    Usage
    -----
    model = MultiTargetEngagementModel(config)
    model.fit(X_train, y_train_df, X_val, y_val_df)
    preds = model.predict(X_test)           # DataFrame with likes/reposts/comments/engagement_rate
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.heads: Dict[str, SingleTargetHead] = {
            t: SingleTargetHead(
                target=t,
                backend=self.config.backend,
                log_transform=self.config.log_transform_targets,
                early_stopping_rounds=self.config.early_stopping_rounds,
            )
            for t in self.config.targets
        }
        self.scaler: Optional[StandardScaler] = StandardScaler() if self.config.use_scaler else None
        self._feature_names: Optional[List[str]] = None
        self._fitted = False

    # ── helpers ───────────────────────────────────────────────────────
    def _prepare_X(self, X: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        if self.scaler is None:
            return X
        if fit_scaler:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    @staticmethod
    def _extract_target(y_df: pd.DataFrame, target: str) -> np.ndarray:
        if target not in y_df.columns:
            raise KeyError(f"Target column '{target}' missing from y DataFrame.")
        return y_df[target].to_numpy(dtype=np.float64)

    # ── fit ───────────────────────────────────────────────────────────
    def fit(
        self,
        X_train: np.ndarray,
        y_train: pd.DataFrame,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[pd.DataFrame] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "MultiTargetEngagementModel":
        self._feature_names = feature_names
        X_tr = self._prepare_X(X_train, fit_scaler=True)
        X_v = self._prepare_X(X_val) if X_val is not None else None

        for target, head in self.heads.items():
            y_tr = self._extract_target(y_train, target)
            y_v = self._extract_target(y_val, target) if y_val is not None else None
            head.fit(X_tr, y_tr, X_v, y_v)

        self._fitted = True
        return self

    # ── predict ───────────────────────────────────────────────────────
    def predict(
        self,
        X: np.ndarray,
        followers: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Returns a DataFrame with columns:
            likes, reposts, comments, total_interactions, engagement_rate (if followers supplied)
        """
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

        X_p = self._prepare_X(X)
        out: Dict[str, np.ndarray] = {}

        for target, head in self.heads.items():
            out[target] = head.predict(X_p)

        df = pd.DataFrame(out)
        df["total_interactions"] = df["likes"] + df["reposts"] + df["comments"]

        if followers is not None:
            followers = np.clip(np.asarray(followers, dtype=np.float64), 1, None)
            df["engagement_rate"] = df["total_interactions"] / followers
        else:
            df["engagement_rate"] = np.nan

        return df

    # ── feature importance ────────────────────────────────────────────
    def feature_importances(self) -> pd.DataFrame:
        """Aggregate feature importances across all heads."""
        records = []
        for target, head in self.heads.items():
            fi = head.feature_importances_
            names = self._feature_names or [f"f{i}" for i in range(len(fi))]
            for name, imp in zip(names, fi):
                records.append({"target": target, "feature": name, "importance": imp})
        return pd.DataFrame(records)

    # ── serialisation ─────────────────────────────────────────────────
    def save(self, directory: Optional[str] = None) -> Path:
        base = Path(directory or self.config.model_dir)
        base.mkdir(parents=True, exist_ok=True)
        for target, head in self.heads.items():
            head.save(base / f"head_{target}.pkl")
        if self.scaler:
            joblib.dump(self.scaler, base / "scaler.pkl")
        meta = {
            "config": self.config,
            "feature_names": self._feature_names,
            "fitted": self._fitted,
        }
        joblib.dump(meta, base / "meta.pkl")
        logger.info("MultiTargetEngagementModel saved to %s", base)
        return base

    @classmethod
    def load(cls, directory: str) -> "MultiTargetEngagementModel":
        base = Path(directory)
        meta = joblib.load(base / "meta.pkl")
        obj = cls(config=meta["config"])
        obj._feature_names = meta["feature_names"]
        obj._fitted = meta["fitted"]
        for target in obj.config.targets:
            obj.heads[target] = SingleTargetHead.load(base / f"head_{target}.pkl")
        scaler_path = base / "scaler.pkl"
        if scaler_path.exists():
            obj.scaler = joblib.load(scaler_path)
        logger.info("MultiTargetEngagementModel loaded from %s", base)
        return obj
