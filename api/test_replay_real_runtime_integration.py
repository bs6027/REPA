"""Integration test: replay uses the same runtime prediction path as /predict."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest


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
def test_replay_uses_shared_runtime_predictor(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_optional_dependency_stubs()

    mm = importlib.import_module("model.multi_target_model")
    cm = importlib.import_module("model.curve_classifier")
    sys.modules.setdefault("multi_target_model", mm)
    sys.modules.setdefault("curve_classifier", cm)

    routes = importlib.import_module("routes")
    replay_engine = importlib.import_module("replay_engine")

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

    calls = {"runtime_predict": 0, "tick": 0, "insert_prediction": 0}

    original_runtime_predict = routes.predict_post_runtime_or_stub

    def _runtime_predict_wrapper(post, rng):
        calls["runtime_predict"] += 1
        return original_runtime_predict(post, rng)

    monkeypatch.setattr(routes, "predict_post_runtime_or_stub", _runtime_predict_wrapper)
    monkeypatch.setattr(replay_engine, "_check_alerts", lambda *args, **kwargs: [])

    async def _insert_post_stub(post):
        from schemas import PostOut

        return PostOut(id=501, received_at=datetime(2026, 4, 26, 12, 0, 0), **post.model_dump())

    async def _insert_prediction_stub(post_id, pred, shap):
        calls["insert_prediction"] += 1
        assert len(shap.top_features) >= 1
        return 1

    async def _noop(*args, **kwargs):
        return None

    async def _broadcast_replay_tick(payload):
        calls["tick"] += 1
        return None

    cache_mod = importlib.import_module("cache")
    db_mod = importlib.import_module("db")
    ws_mod = importlib.import_module("websocket_handler")

    monkeypatch.setattr(db_mod, "insert_post", _insert_post_stub)
    monkeypatch.setattr(db_mod, "insert_prediction", _insert_prediction_stub)
    monkeypatch.setattr(cache_mod, "set_latest_prediction", _noop)
    monkeypatch.setattr(cache_mod, "cache_prediction", _noop)
    monkeypatch.setattr(cache_mod, "cache_shap", _noop)
    monkeypatch.setattr(cache_mod, "set_agent_state", _noop)
    monkeypatch.setattr(cache_mod, "set_replay_state", _noop)
    monkeypatch.setattr(cache_mod, "is_alert_duplicate", lambda *args, **kwargs: _noop())
    monkeypatch.setattr(ws_mod.manager, "broadcast_alert", _noop)
    monkeypatch.setattr(ws_mod.manager, "broadcast_agent_update", _noop)
    monkeypatch.setattr(ws_mod.manager, "broadcast_confidence_update", _noop)
    monkeypatch.setattr(ws_mod.manager, "broadcast_replay_tick", _broadcast_replay_tick)
    monkeypatch.setattr(ws_mod.manager, "broadcast_system", _noop)

    post = replay_engine.PostIn(
        text_content="New launch today. Tell us what you think! #launch #new",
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

    engine = replay_engine.ReplayEngine()
    engine._state = replay_engine.ReplayState(
        status=replay_engine.ReplayStatus.RUNNING,
        dataset="dataset2",
        speed=10.0,
        loop=False,
        ticks_total=1,
    )

    async def _run_once() -> None:
        cfg = replay_engine.ReplayConfig(dataset="dataset2", speed=10.0, loop=False)
        await engine._run([post], cfg)

    asyncio.run(_run_once())

    assert calls["runtime_predict"] == 1
    assert calls["insert_prediction"] == 1
    assert calls["tick"] == 1
