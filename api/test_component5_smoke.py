"""Smoke tests for Component 5 path alignment with project artefacts."""

from __future__ import annotations

from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_component2_feature_tables_exist_for_replay() -> None:
    root = _project_root()
    feature_dir = root / "data" / "processed" / "features"

    assert (feature_dir / "train_features.parquet").exists()
    assert (feature_dir / "val_features.parquet").exists()


def test_component3_api_expected_artefacts_exist() -> None:
    root = _project_root()
    model_dir = root / "models" / "component3"

    assert (model_dir / "meta.pkl").exists()
    assert (model_dir / "head_likes.pkl").exists()
    assert (model_dir / "head_reposts.pkl").exists()
    assert (model_dir / "head_comments.pkl").exists()
    assert (root / "metrics" / "test_metrics.json").exists()
