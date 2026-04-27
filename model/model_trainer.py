"""
model_trainer.py
────────────────
Full training pipeline for Component 3:

  1. Load feature matrix + targets (from Component 2 output)
  2. Run Optuna hyperparameter tuning per target on chronological CV folds
  3. Refit best params on train+val
  4. Train CurveClassifier on predicted 3-point curves
  5. Fit SHAPExplainer on background sample
  6. Evaluate on held-out test set
  7. Save all artefacts

Run
───
    python model_trainer.py --config config.yaml
    python model_trainer.py --config config.yaml --tune --n-trials 50
    python model_trainer.py --config config.yaml --skip-tune  # use defaults
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import TimeSeriesSplit

from curve_classifier import CurveClassifier, apply_shape_adjustment
from evaluator import ModelEvaluator
from multi_target_model import ModelConfig, MultiTargetEngagementModel, TARGET_COLUMNS
from shap_explainer import EngagementSHAPExplainer

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


# ─────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────
DEFAULT_CONFIG: Dict = {
    "data": {
        "feature_table_path": "data/processed/features/train_features.parquet",
        "followers_col": "followers",
        "feature_names_path": "data/processed/features/feature_names.json",
        "t1h_col": "engagement_1h",
        "t6h_col": "engagement_6h",
        "t48h_col": "engagement_48h",
    },
    "model": {
        "backend": "lightgbm",
        "log_transform_targets": True,
        "early_stopping_rounds": 50,
        "model_dir": "models/component3",
    },
    "tuning": {
        "enabled": True,
        "n_trials": 40,
        "cv_folds": 5,
        "metric": "rmse",
    },
    "shap": {
        "background_samples": 200,
    },
    "output": {
        "metrics_dir": "metrics",
        "artefact_dir": "models/component3",
    },
}


def load_config(path: Optional[str]) -> Dict:
    if path and Path(path).exists():
        with open(path) as f:
            user = yaml.safe_load(f)
        return _deep_merge(DEFAULT_CONFIG, user)
    return DEFAULT_CONFIG


def _deep_merge(base: Dict, override: Dict) -> Dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ─────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────
def load_data(cfg: Dict) -> Tuple[np.ndarray, pd.DataFrame, List[str], np.ndarray]:
    """
    Returns (X, targets_df, feature_names, followers)
    where targets_df has columns: likes, reposts, comments,
                                  engagement_1h, engagement_6h, engagement_48h
    """
    d = cfg["data"]
    matrix_path = d.get("feature_matrix_path")
    table_path = d.get("feature_table_path") or d.get("target_path") or "data/processed/features/train_features.parquet"
    names_path = d.get("feature_names_path")

    feature_names: List[str] = []
    targets_df: pd.DataFrame

    matrix_file = _resolve_path(matrix_path) if matrix_path else None
    if matrix_file and matrix_file.exists() and matrix_file.suffix.lower() == ".npy":
        X = np.load(matrix_file)
        targets_path = d.get("target_path")
        if not targets_path:
            raise FileNotFoundError("target_path is required when loading from a feature matrix")
        targets_df = pd.read_parquet(_resolve_path(targets_path))

        if names_path:
            names_file = _resolve_path(names_path)
            if names_file.exists():
                if names_file.suffix.lower() == ".json":
                    feature_names = json.loads(names_file.read_text())
                else:
                    feature_names = names_file.read_text().strip().splitlines()
        if not feature_names:
            feature_names = [f"f{i}" for i in range(X.shape[1])]
    else:
        feature_df = pd.read_parquet(_resolve_path(table_path))
        rename_map = {
            "likes_count": "likes",
            "shares_count": "reposts",
            "comments_count": "comments",
        }
        targets_df = feature_df.rename(columns=rename_map)

        if names_path:
            names_file = _resolve_path(names_path)
            if names_file.exists():
                if names_file.suffix.lower() == ".json":
                    feature_names = json.loads(names_file.read_text())
                else:
                    feature_names = names_file.read_text().strip().splitlines()

        if not feature_names:
            exclude_cols = {
                "brand_name", "timestamp", "text_content", "year",
                "engagement_rate_log", "likes_count", "shares_count",
                "comments_count", "engagement_1h", "engagement_6h",
                "engagement_48h", "followers",
            }
            feature_names = [
                c for c in feature_df.columns
                if c not in exclude_cols and pd.api.types.is_numeric_dtype(feature_df[c])
            ]

        X = feature_df[feature_names].to_numpy(dtype=np.float64)

    if d.get("followers_col") and d["followers_col"] in targets_df.columns:
        followers = targets_df[d["followers_col"]].to_numpy(dtype=np.float64)
    elif "followers_log" in targets_df.columns:
        followers = np.expm1(targets_df["followers_log"].to_numpy(dtype=np.float64))
    else:
        followers = None

    logger.info("Loaded X: %s, targets: %d cols, features: %d names", X.shape, len(targets_df.columns), len(feature_names))
    return X, targets_df, feature_names, followers


# ─────────────────────────────────────────────────────────────────
# Chronological train/val/test split
# ─────────────────────────────────────────────────────────────────
def chronological_split(
    X: np.ndarray,
    targets_df: pd.DataFrame,
    followers: Optional[np.ndarray],
    val_frac: float = 0.10,
    test_frac: float = 0.10,
) -> Tuple:
    """
    Data is already in chronological order from Component 1.
    Split tail of data for val/test — never randomise.
    """
    n = len(X)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    n_train = n - n_val - n_test

    def _slice(arr, start, end):
        if arr is None:
            return None
        if isinstance(arr, pd.DataFrame):
            return arr.iloc[start:end].reset_index(drop=True)
        return arr[start:end]

    splits = {
        "train": (0, n_train),
        "val":   (n_train, n_train + n_val),
        "test":  (n_train + n_val, n),
    }
    result = {}
    for name, (s, e) in splits.items():
        result[name] = {
            "X": _slice(X, s, e),
            "y": _slice(targets_df, s, e),
            "followers": _slice(followers, s, e),
        }
    logger.info("Split sizes — train: %d, val: %d, test: %d", n_train, n_val, n_test)
    return result


# ─────────────────────────────────────────────────────────────────
# Optuna tuning
# ─────────────────────────────────────────────────────────────────
def _suggest_lgb_params(trial: optuna.Trial) -> Dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def _suggest_xgb_params(trial: optuna.Trial) -> Dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def tune_target(
    target: str,
    X_train: np.ndarray,
    y_train: pd.DataFrame,
    backend: str,
    n_trials: int,
    cv_folds: int,
    log_transform: bool,
    early_stopping_rounds: int,
) -> Dict:
    """
    Run Optuna study for one target using TimeSeriesSplit cross-validation.
    Returns best params dict.
    """
    from sklearn.metrics import mean_squared_error
    from multi_target_model import SingleTargetHead

    y = y_train[target].to_numpy(dtype=np.float64)
    tscv = TimeSeriesSplit(n_splits=cv_folds)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_lgb_params(trial) if backend == "lightgbm" else _suggest_xgb_params(trial)
        fold_rmses = []

        for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_train)):
            head = SingleTargetHead(
                target=target,
                backend=backend,
                params=params,
                log_transform=log_transform,
                early_stopping_rounds=early_stopping_rounds,
            )
            head.fit(
                X_train[tr_idx], y[tr_idx],
                X_train[va_idx], y[va_idx],
            )
            preds = head.predict(X_train[va_idx])
            rmse = float(np.sqrt(mean_squared_error(y[va_idx], preds)))
            fold_rmses.append(rmse)

        return float(np.mean(fold_rmses))

    study = optuna.create_study(direction="minimize", study_name=f"tune_{target}")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(
        "[%s] Best RMSE: %.2f | Params: %s",
        target,
        study.best_value,
        study.best_params,
    )
    return study.best_params


# ─────────────────────────────────────────────────────────────────
# Main training pipeline
# ─────────────────────────────────────────────────────────────────
def train(cfg: Dict, run_tuning: bool = True) -> None:
    # ── Load data ─────────────────────────────────────────────────
    X, targets_df, feature_names, followers = load_data(cfg)
    splits = chronological_split(X, targets_df, followers)

    X_train = splits["train"]["X"]
    y_train = splits["train"]["y"]
    X_val   = splits["val"]["X"]
    y_val   = splits["val"]["y"]
    X_test  = splits["test"]["X"]
    y_test  = splits["test"]["y"]
    followers_test = splits["test"]["followers"]

    d_cfg = cfg["data"]
    t1h_col = d_cfg.get("t1h_col", "engagement_t1h")
    t6h_col = d_cfg.get("t6h_col", "engagement_t6h")
    t48h_col = d_cfg.get("t48h_col", "engagement_t48h")

    # ── Tune hyperparameters ──────────────────────────────────────
    m_cfg = cfg["model"]
    t_cfg = cfg["tuning"]

    best_params_per_target: Dict[str, Dict] = {}

    if run_tuning and t_cfg.get("enabled", True):
        logger.info("Running Optuna hyperparameter tuning (%d trials × %d targets)...",
                    t_cfg["n_trials"], len(TARGET_COLUMNS))
        for target in TARGET_COLUMNS:
            best_params_per_target[target] = tune_target(
                target=target,
                X_train=X_train,
                y_train=y_train,
                backend=m_cfg["backend"],
                n_trials=t_cfg["n_trials"],
                cv_folds=t_cfg["cv_folds"],
                log_transform=m_cfg["log_transform_targets"],
                early_stopping_rounds=m_cfg["early_stopping_rounds"],
            )
    else:
        logger.info("Skipping Optuna tuning — using default params.")

    # ── Build & fit multi-target model ───────────────────────────
    config = ModelConfig(
        backend=m_cfg["backend"],
        log_transform_targets=m_cfg["log_transform_targets"],
        early_stopping_rounds=m_cfg["early_stopping_rounds"],
        model_dir=cfg["output"]["artefact_dir"],
    )
    model = MultiTargetEngagementModel(config)

    # Inject tuned params into each head
    if best_params_per_target:
        for target, head in model.heads.items():
            head.params = best_params_per_target.get(target, {})

    logger.info("Fitting final model on train+val...")
    X_full = np.vstack([X_train, X_val])
    y_full = pd.concat([y_train, y_val], ignore_index=True)
    model.fit(X_full, y_full, feature_names=feature_names)

    # ── Predict on test for curve classifier training ─────────────
    logger.info("Generating test-set predictions for CurveClassifier...")
    test_preds = model.predict(X_test, followers=followers_test)

    # Build three-point curves from test predictions
    # In a real setup these would come from time-windowed ground truth.
    # We approximate by scaling total prediction to horizon fractions
    # derived from training data statistics.
    t1h_pred = test_preds["total_interactions"].to_numpy() * 0.15
    t6h_pred = test_preds["total_interactions"].to_numpy() * 0.45
    t48h_pred = test_preds["total_interactions"].to_numpy()

    # ── Curve classifier ─────────────────────────────────────────
    logger.info("Training CurveClassifier...")
    cc = CurveClassifier()
    t1h_tr = y_full[t1h_col].to_numpy() if t1h_col in y_full.columns else t1h_pred * 0
    t6h_tr = y_full[t6h_col].to_numpy() if t6h_col in y_full.columns else t6h_pred * 0
    t48h_tr = y_full[t48h_col].to_numpy() if t48h_col in y_full.columns else t48h_pred * 0

    if t48h_tr.sum() > 0:
        eps = 1e-6
        preview_labels = []
        for t1, t6, t48 in zip(t1h_tr, t6h_tr, t48h_tr):
            r48_6 = t48 / (t6 + eps)
            r6_1 = t6 / (t1 + eps)
            r48_1 = t48 / (t1 + eps)
            if r48_6 > 4.0 and r6_1 > 2.0:
                preview_labels.append("viral_breakout")
            elif t1 > t6 + eps or t6 > t48 * 1.5:
                preview_labels.append("spike_and_die")
            elif r48_1 > 3.0 and t1 < t6 * 0.5:
                preview_labels.append("slow_burn")
            else:
                preview_labels.append("steady")
        u, c = np.unique(np.asarray(preview_labels, dtype=object), return_counts=True)
        logger.info("Curve pseudo-label preview distribution: %s", {str(k): int(v) for k, v in zip(u, c)})
        cc.fit(t1h_tr, t6h_tr, t48h_tr)
    else:
        logger.warning("Three-point curve columns not found in target data. "
                       "CurveClassifier will use rule-based fallback.")

    # ── Apply shape adjustment to test predictions ─────────────────
    if cc._fitted:
        shape_results = cc.predict_batch(t1h_pred, t6h_pred, t48h_pred)
        shapes = shape_results["shape"].tolist()
        from curve_classifier import CurveShape
        adjusted = apply_shape_adjustment(t48h_pred, [CurveShape(s) for s in shapes])
        logger.info("Shape distribution: %s", shape_results["shape"].value_counts().to_dict())

    # ── SHAP explainer ────────────────────────────────────────────
    logger.info("Fitting SHAP explainer...")
    explainer = EngagementSHAPExplainer(model, feature_names)
    bg_size = min(cfg["shap"]["background_samples"], len(X_train))
    bg_idx = np.random.choice(len(X_train), bg_size, replace=False)
    explainer.fit(X_train[bg_idx])

    # ── Evaluate on test ─────────────────────────────────────────
    logger.info("Evaluating on test split...")
    evaluator = ModelEvaluator()
    metrics_dir = _resolve_path(cfg["output"]["metrics_dir"])
    artefact_dir = _resolve_path(cfg["output"]["artefact_dir"])
    report = evaluator.evaluate(
        predictions_df=test_preds,
        y_true_df=y_test,
        curve_classifier=cc,
        t1h_pred=t1h_pred,
        t6h_pred=t6h_pred,
        t48h_pred=t48h_pred,
        t1h_true=y_test[t1h_col].to_numpy() if t1h_col in y_test.columns else None,
        t6h_true=y_test[t6h_col].to_numpy() if t6h_col in y_test.columns else None,
        t48h_true=y_test[t48h_col].to_numpy() if t48h_col in y_test.columns else None,
        followers=followers_test,
        split="test",
    )
    evaluator.print_report(report)
    evaluator.save_report(report, str(metrics_dir / "test_metrics.json"))

    # ── Save artefacts ────────────────────────────────────────────
    logger.info("Saving model artefacts...")
    art_dir = str(artefact_dir)
    model_path = model.save(art_dir)
    cc.save(str(artefact_dir / "curve_classifier.pkl"))
    explainer.save(str(artefact_dir / "shap_explainer.pkl"))
    logger.info("All artefacts saved to %s", art_dir)

    # ── Feature importances ───────────────────────────────────────
    fi_df = model.feature_importances()
    fi_path = metrics_dir / "feature_importances.parquet"
    fi_path.parent.mkdir(parents=True, exist_ok=True)
    fi_df.to_parquet(fi_path, index=False)
    logger.info("Feature importances saved → %s", fi_path)

    logger.info("Training complete.")


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Component 3 — ML model trainer")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning (overrides config)")
    parser.add_argument("--skip-tune", action="store_true", help="Skip Optuna tuning")
    parser.add_argument("--n-trials", type=int, default=None, help="Override Optuna n_trials")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.tune:
        cfg["tuning"]["enabled"] = True
    if args.skip_tune:
        cfg["tuning"]["enabled"] = False
    if args.n_trials is not None:
        cfg["tuning"]["n_trials"] = args.n_trials

    run_tuning = cfg["tuning"].get("enabled", True)
    train(cfg, run_tuning=run_tuning)


if __name__ == "__main__":
    main()
