"""Smoke tests for Component 3 artefact integrity."""

from __future__ import annotations

import json
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_component3_model_artefacts_exist() -> None:
    root = _project_root()
    model_dir = root / "models" / "component3"

    required = [
        model_dir / "meta.pkl",
        model_dir / "head_likes.pkl",
        model_dir / "head_reposts.pkl",
        model_dir / "head_comments.pkl",
        model_dir / "curve_classifier.pkl",
        model_dir / "shap_explainer.pkl",
    ]

    missing = [str(p.relative_to(root)) for p in required if not p.exists()]
    assert not missing, f"Missing Component 3 artefacts: {missing}"


def test_component3_metrics_schema_present() -> None:
    root = _project_root()
    metrics_path = root / "metrics" / "test_metrics.json"
    assert metrics_path.exists(), "metrics/test_metrics.json not found"

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    regression = data.get("regression", {})

    assert "likes" in regression
    assert "reposts" in regression
    assert "comments" in regression

    shape = data.get("shape", {})
    assert "accuracy" in shape
