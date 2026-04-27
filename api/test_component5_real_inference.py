"""Real-inference smoke test for API Component 5 using Component 3 artefacts."""

from __future__ import annotations

import json
import importlib
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

from schemas import PostIn


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_real_component3_prediction_path() -> None:
    root = Path(__file__).resolve().parent.parent

    model_dir = root / "models" / "component3"
    feature_names_path = root / "data" / "processed" / "features" / "feature_names.json"
    feature_stats_path = root / "data" / "processed" / "features" / "feature_stats.json"

    if not (model_dir / "meta.pkl").exists():
        pytest.skip("Component 3 model artefacts are not present")

    mm = importlib.import_module("model.multi_target_model")
    cm = importlib.import_module("model.curve_classifier")
    sys.modules.setdefault("multi_target_model", mm)
    sys.modules.setdefault("curve_classifier", cm)
    from model.multi_target_model import MultiTargetEngagementModel
    from model.curve_classifier import CurveClassifier

    if "redis.asyncio" not in sys.modules:
        redis_mod = types.ModuleType("redis")
        redis_asyncio_mod = types.ModuleType("redis.asyncio")
        class _DummyRedis:  # pragma: no cover - import stub only
            pass
        redis_asyncio_mod.Redis = _DummyRedis
        redis_mod.asyncio = redis_asyncio_mod
        sys.modules["redis"] = redis_mod
        sys.modules["redis.asyncio"] = redis_asyncio_mod

    if "aiosqlite" not in sys.modules:
        aiosqlite_mod = types.ModuleType("aiosqlite")
        class _DummyRow(dict):  # pragma: no cover - import stub only
            pass
        async def _dummy_connect(*args, **kwargs):  # pragma: no cover - import stub only
            raise RuntimeError("aiosqlite stub should not be used in this test")
        aiosqlite_mod.Row = _DummyRow
        aiosqlite_mod.connect = _dummy_connect
        sys.modules["aiosqlite"] = aiosqlite_mod

    from routes import _predict_with_component3, set_component3_runtime

    model = MultiTargetEngagementModel.load(str(model_dir))
    feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))
    feature_stats = json.loads(feature_stats_path.read_text(encoding="utf-8"))

    curve = None
    curve_path = model_dir / "curve_classifier.pkl"
    if curve_path.exists():
        curve = CurveClassifier()
        curve.load(str(curve_path))

    set_component3_runtime(
        model=model,
        feature_names=feature_names,
        feature_defaults=feature_stats,
        curve_classifier=curve,
    )

    post = PostIn(
        text_content="New drop just launched today. Tell us what you think! #launch #new",
        brand_name="Nike",
        mentions=["@creator1"],
        hashtags=["launch", "new"],
        has_image=True,
        followers_count=1_250_000,
        timestamp=datetime(2026, 4, 1, 19, 30, 0),
        hook_score=0.74,
        style_composite_score=0.18,
        collab_score=0.41,
    )

    pred, shap = _predict_with_component3(post)

    assert pred.likes_log >= 0.0
    assert pred.reposts_log >= 0.0
    assert pred.comments_log >= 0.0
    assert pred.engagement_rate_log >= 0.0
    assert pred.confidence_high >= pred.confidence_low
    assert len(shap.top_features) >= 1
