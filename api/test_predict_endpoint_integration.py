"""Integration test for POST /predict endpoint contract with real Component 3 runtime."""

from __future__ import annotations

import importlib
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _install_optional_dependency_stubs() -> None:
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


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_predict_endpoint_contract_with_real_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_optional_dependency_stubs()

    mm = importlib.import_module("model.multi_target_model")
    cm = importlib.import_module("model.curve_classifier")
    sys.modules.setdefault("multi_target_model", mm)
    sys.modules.setdefault("curve_classifier", cm)

    routes = importlib.import_module("routes")

    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models" / "component3"
    feature_names_path = root / "data" / "processed" / "features" / "feature_names.json"
    feature_stats_path = root / "data" / "processed" / "features" / "feature_stats.json"

    if not (model_dir / "meta.pkl").exists():
        pytest.skip("Component 3 model artefacts are not present")

    model = mm.MultiTargetEngagementModel.load(str(model_dir))
    feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))
    feature_stats = json.loads(feature_stats_path.read_text(encoding="utf-8"))

    curve = None
    curve_path = model_dir / "curve_classifier.pkl"
    if curve_path.exists():
        curve = cm.CurveClassifier()
        curve.load(str(curve_path))

    shap_runtime = None
    shap_path = model_dir / "shap_explainer.pkl"
    if shap_path.exists():
        shap_mod = importlib.import_module("model.shap_explainer")
        shap_runtime = shap_mod.EngagementSHAPExplainer(model, feature_names)
        shap_runtime.load(str(shap_path))

    routes.set_component3_runtime(
        model=model,
        feature_names=feature_names,
        feature_defaults=feature_stats,
        curve_classifier=curve,
        shap_explainer=shap_runtime,
    )

    call_log = {"insert_post": 0, "insert_prediction": 0, "broadcast_prediction": 0, "broadcast_shap": 0}

    async def _insert_post_stub(post):
        from schemas import PostOut

        call_log["insert_post"] += 1
        return PostOut(id=101, received_at=datetime(2026, 4, 26, 12, 0, 0), **post.model_dump())

    async def _insert_prediction_stub(post_id, pred, shap):
        call_log["insert_prediction"] += 1
        return 1

    async def _noop(*args, **kwargs):
        return None

    async def _broadcast_prediction_stub(payload):
        call_log["broadcast_prediction"] += 1
        return None

    async def _broadcast_shap_stub(payload):
        call_log["broadcast_shap"] += 1
        return None

    monkeypatch.setattr(routes._db, "insert_post", _insert_post_stub)
    monkeypatch.setattr(routes._db, "insert_prediction", _insert_prediction_stub)
    monkeypatch.setattr(routes._db, "log_agent_decision", _noop)
    monkeypatch.setattr(routes._cache, "set_latest_prediction", _noop)
    monkeypatch.setattr(routes._cache, "cache_prediction", _noop)
    monkeypatch.setattr(routes._cache, "cache_shap", _noop)
    monkeypatch.setattr(routes.ws_manager, "broadcast_prediction", _broadcast_prediction_stub)
    monkeypatch.setattr(routes.ws_manager, "broadcast_shap", _broadcast_shap_stub)

    app = FastAPI()
    app.include_router(routes.router)

    payload = {
        "text_content": "New launch today. Tell us what you think! #launch #new",
        "brand_name": "Nike",
        "mentions": ["@creator1"],
        "hashtags": ["launch", "new"],
        "has_image": True,
        "followers_count": 1250000,
        "timestamp": "2026-04-01T19:30:00",
        "hook_score": 0.74,
        "style_composite_score": 0.18,
        "collab_score": 0.41,
    }

    client = TestClient(app)
    response = client.post("/predict", json=payload)

    assert response.status_code == 201
    body = response.json()

    assert "post" in body
    assert "prediction" in body
    assert "shap" in body
    assert "inference_ms" in body

    pred = body["prediction"]
    shap = body["shap"]

    assert pred["curve_shape"] in {"SPIKE_AND_DIE", "SLOW_BURN", "STEADY", "VIRAL_BREAKOUT", "UNKNOWN"}
    assert pred["confidence_high"] >= pred["confidence_low"]
    assert isinstance(shap["top_features"], list)
    assert len(shap["top_features"]) >= 1

    assert call_log["insert_post"] == 1
    assert call_log["insert_prediction"] == 1
    assert call_log["broadcast_prediction"] == 1
    assert call_log["broadcast_shap"] == 1
