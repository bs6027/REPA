"""
main.py  — REPA Component 5
FastAPI application entry-point.

Responsibilities
----------------
- Create the FastAPI app with REPA metadata
- Lifespan: init Redis, SQLite, attempt Component 3 model load
- Mount all REST routes  (routes.py)
- Register /live/stream WebSocket endpoint  (websocket_handler.py)
- CORS, GZip, request-timing middleware

Environment Variables
---------------------
REDIS_URL          Redis connection string         (default: redis://localhost:6379/0)
DB_PATH            SQLite file path                (default: repa_history.db)
MODEL_DIR          Component 3 saved model dir     (default: models/component3)
METRICS_JSON       Component 3 metrics path        (default: metrics/test_metrics.json)
FEATURE_STATS_JSON feature_stats.json from Comp 2  (default: data/processed/features/feature_stats.json)
HOST               Uvicorn bind host               (default: 0.0.0.0)
PORT               Uvicorn bind port               (default: 8000)
LOG_LEVEL          Python log level                (default: INFO)
CORS_ORIGINS       Comma-separated origins         (default: *)

Component 3 integration
------------------------
When model_trainer.py has been run, set MODEL_DIR to the output directory.
The app will auto-load:
    • meta.pkl + head_*.pkl  → MultiTargetEngagementModel artefacts
    • test_metrics.json      → RMSE/R²/curve accuracy → /model/metrics
    • feature_importances.parquet (or shap_global_importance.json)

Until then, the prediction routes use the built-in stub predictor that
produces realistic-looking outputs for expo demo purposes.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import cache as _cache
import db as _db
import routes as _routes
from routes import (
    VERSION,
    set_component3_runtime,
    set_feature_importance,
    set_model_metrics,
    set_start_time,
)
from schemas import FeatureImportanceItem, ModelMetrics, TargetMetrics
from websocket_handler import ws_handler

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

REDIS_URL    = os.getenv("REDIS_URL",   "redis://localhost:6379/0")
DB_PATH      = os.getenv("DB_PATH",     "repa_history.db")
MODEL_DIR    = os.getenv("MODEL_DIR",   "models/component3")
METRICS_JSON = os.getenv("METRICS_JSON", "metrics/test_metrics.json")
FEATURE_STATS_JSON = os.getenv("FEATURE_STATS_JSON", "data/processed/features/feature_stats.json")
FEATURE_NAMES_JSON = os.getenv("FEATURE_NAMES_JSON", "data/processed/features/feature_names.json")
HOST         = os.getenv("HOST",        "0.0.0.0")
PORT         = int(os.getenv("PORT",    "8000"))
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_raw_origins = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",")] if _raw_origins != "*" else ["*"]
_raw_allow_credentials = os.getenv("CORS_ALLOW_CREDENTIALS", "").strip().lower()
if _raw_allow_credentials in {"1", "true", "yes", "on"}:
    CORS_ALLOW_CREDENTIALS = True
elif _raw_allow_credentials in {"0", "false", "no", "off"}:
    CORS_ALLOW_CREDENTIALS = False
else:
    # Browsers reject wildcard CORS with credentials enabled.
    CORS_ALLOW_CREDENTIALS = CORS_ORIGINS != ["*"]


# ---------------------------------------------------------------------------
# Component 3 model loader (best-effort — app starts without it)
# ---------------------------------------------------------------------------


def _try_load_component3() -> None:
    """
    Attempt to load the trained Component 3 model artefacts.
    Gracefully no-ops if they are not yet present.

        Integration point: once model_trainer.py has run, this wires in:
            - MultiTargetEngagementModel.load() for live /predict inference
            - CurveClassifier.load() for shape adjustment
            - feature_names.json + feature_stats.json for online feature-vector building
            - metrics report for /model/metrics
    """
    model_dir_path = Path(MODEL_DIR)
    if not model_dir_path.is_absolute():
        model_dir_path = PROJECT_ROOT / model_dir_path

    metrics_candidates = []
    env_metrics = Path(METRICS_JSON)
    metrics_candidates.append(env_metrics if env_metrics.is_absolute() else (PROJECT_ROOT / env_metrics))
    metrics_candidates.append(model_dir_path / "metrics.json")
    metrics_candidates.append(model_dir_path / "test_metrics.json")
    metrics_candidates.append(PROJECT_ROOT / "metrics" / "test_metrics.json")
    metrics_path = next((p for p in metrics_candidates if p.exists()), None)

    # ── metrics ────────────────────────────────────────────────────────────
    if metrics_path:
        try:
            with open(metrics_path) as f:
                raw = json.load(f)

            per_target = []
            if isinstance(raw.get("per_target"), list):
                per_target = [TargetMetrics(**t) for t in raw.get("per_target", [])]
            elif isinstance(raw.get("regression"), dict):
                for target_name, values in raw["regression"].items():
                    per_target.append(
                        TargetMetrics(
                            target=target_name,
                            rmse=float(values.get("rmse", 0.0)),
                            mae=float(values.get("mae", 0.0)),
                            mape=values.get("mape"),
                            r2=float(values.get("r2", 0.0)),
                        )
                    )

            regression = raw.get("regression", {}) if isinstance(raw.get("regression"), dict) else {}
            shape = raw.get("shape", {}) if isinstance(raw.get("shape"), dict) else {}
            metrics = ModelMetrics(
                val_engagement_rate_rmse=float(
                    raw.get("val_engagement_rate_rmse", raw.get("engagement_rate_rmse", 0.0) or 0.0)
                ),
                val_likes_rmse=float(
                    raw.get("val_likes_rmse", regression.get("likes", {}).get("rmse", 0.0))
                ),
                val_reposts_rmse=raw.get("val_reposts_rmse", regression.get("reposts", {}).get("rmse")),
                val_comments_rmse=raw.get("val_comments_rmse", regression.get("comments", {}).get("rmse")),
                curve_shape_accuracy=float(raw.get("curve_shape_accuracy", shape.get("accuracy", 0.0))),
                per_target=per_target,
                per_brand=raw.get("per_brand", {}),
                inference_time_ms=raw.get("inference_time_ms", 0.0),
            )
            set_model_metrics(metrics)
            logger.info(
                "Component 3 metrics loaded from %s — val RMSE=%.4f, curve acc=%.1f%%",
                metrics_path,
                metrics.val_engagement_rate_rmse,
                metrics.curve_shape_accuracy * 100,
            )
        except Exception as exc:
            logger.warning("Could not load metrics from %s: %s", metrics_path, exc)

    # ── feature_importance from SHAP global values ─────────────────────────
    shap_importance_path = model_dir_path / "shap_global_importance.json"
    fi_parquet_path = PROJECT_ROOT / "metrics" / "feature_importances.parquet"
    if shap_importance_path.exists():
        try:
            with open(shap_importance_path) as f:
                raw_fi = json.load(f)
            items = [
                FeatureImportanceItem(
                    rank=i + 1,
                    feature=entry["feature"],
                    importance=entry["importance"],
                    importance_pct=entry.get("importance_pct", 0.0),
                )
                for i, entry in enumerate(raw_fi)
            ]
            set_feature_importance(items)
            logger.info("SHAP global importance loaded — %d features.", len(items))
        except Exception as exc:
            logger.warning("Could not load shap_global_importance.json: %s", exc)
    elif fi_parquet_path.exists():
        try:
            import pandas as pd

            fi = pd.read_parquet(fi_parquet_path)
            if {"feature", "importance"}.issubset(fi.columns):
                agg = fi.groupby("feature", as_index=False)["importance"].mean()
                agg = agg.sort_values("importance", ascending=False)
                total = float(agg["importance"].sum()) or 1.0
                items = [
                    FeatureImportanceItem(
                        rank=i + 1,
                        feature=str(row["feature"]),
                        importance=float(row["importance"]),
                        importance_pct=float(row["importance"]) / total * 100.0,
                    )
                    for i, (_, row) in enumerate(agg.iterrows())
                ]
                set_feature_importance(items)
                logger.info("Feature importances loaded from %s — %d features.", fi_parquet_path, len(items))
        except Exception as exc:
            logger.warning("Could not load feature_importances.parquet: %s", exc)

    # ── MultiTargetModel (Component 3) ───────────────────────────────────
    model_meta = model_dir_path / "meta.pkl"
    required_heads = [model_dir_path / "head_likes.pkl", model_dir_path / "head_reposts.pkl", model_dir_path / "head_comments.pkl"]
    if model_meta.exists() and all(p.exists() for p in required_heads):
        try:
            import importlib, sys
            sys.path.insert(0, str(PROJECT_ROOT))
            comp3 = importlib.import_module("model.multi_target_model")
            sys.modules.setdefault("multi_target_model", comp3)
            model = comp3.MultiTargetEngagementModel.load(str(model_dir_path))

            feature_names_path = Path(FEATURE_NAMES_JSON)
            if not feature_names_path.is_absolute():
                feature_names_path = PROJECT_ROOT / feature_names_path
            feature_names = []
            if feature_names_path.exists():
                feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))

            feature_stats_path = Path(FEATURE_STATS_JSON)
            if not feature_stats_path.is_absolute():
                feature_stats_path = PROJECT_ROOT / feature_stats_path
            feature_defaults = {}
            if feature_stats_path.exists():
                feature_defaults = json.loads(feature_stats_path.read_text(encoding="utf-8"))

            curve_classifier = None
            curve_path = model_dir_path / "curve_classifier.pkl"
            if curve_path.exists():
                curve_mod = importlib.import_module("model.curve_classifier")
                sys.modules.setdefault("curve_classifier", curve_mod)
                curve_classifier = curve_mod.CurveClassifier()
                curve_classifier.load(str(curve_path))

            shap_explainer = None
            shap_path = model_dir_path / "shap_explainer.pkl"
            if shap_path.exists():
                shap_mod = importlib.import_module("model.shap_explainer")
                explainer = shap_mod.EngagementSHAPExplainer(model, feature_names)
                explainer.load(str(shap_path))
                shap_explainer = explainer

            set_component3_runtime(
                model=model,
                feature_names=feature_names,
                feature_defaults=feature_defaults,
                curve_classifier=curve_classifier,
                shap_explainer=shap_explainer,
            )
            logger.info(
                "Component 3 runtime wired (model=%s, features=%d, stats=%d, curve=%s, shap=%s)",
                model_dir_path,
                len(feature_names),
                len(feature_defaults),
                "yes" if curve_classifier is not None else "no",
                "yes" if shap_explainer is not None else "no",
            )
        except Exception as exc:
            logger.warning(
                "Component 3 model not loaded (%s) — using stub predictor.", exc
            )
    else:
        logger.info(
            "Component 3 model artefacts not found in %s — stub predictor active.", model_dir_path
        )


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    logger.info("=== REPA Backend API starting up (v%s) ===", VERSION)

    # Redis
    try:
        await _cache.init_redis(REDIS_URL)
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — predictions will not be cached.", exc)

    # SQLite
    try:
        await _db.init_db(DB_PATH)
    except Exception as exc:
        logger.error("DB init failed: %s", exc)
        raise

    # Component 3
    _try_load_component3()

    set_start_time(t0)
    logger.info("Startup complete in %.2f s — docs at http://%s:%d/docs", time.time() - t0, HOST, PORT)

    yield

    # ── Shutdown ────────────────────────────────────────────────────────
    logger.info("=== REPA Backend API shutting down ===")

    from replay_engine import engine as replay_engine
    if replay_engine.get_state().status.value != "idle":
        logger.info("Stopping replay engine…")
        await replay_engine.stop()

    await _cache.close_redis()
    await _db.close_db()
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="REPA — Real-Time Engagement Prediction Agent API",
    description=(
        "Component 5 of the REPA project.\n\n"
        "**Predict** social media engagement (likes/reposts/comments) at T+1h/6h/48h.\n"
        "**Explain** predictions with SHAP waterfall (Panel 5).\n"
        "**Counterfactual** 'what-if' panel (Panel 6).\n"
        "**Stream** live predictions + alerts + agent weights over WebSocket `/live/stream`.\n"
        "**Replay** Dataset 2 (9,011 real X/Twitter posts) chronologically for expo demo."
    ),
    version=VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

app.add_middleware(GZipMiddleware, minimum_size=1024)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time"]  = f"{ms:.2f}ms"
    response.headers["X-Request-ID"]    = request_id
    response.headers["X-REPA-Version"]  = VERSION
    return response


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "code": "INTERNAL_ERROR"},
    )


# ---------------------------------------------------------------------------
# REST routes
# ---------------------------------------------------------------------------

app.include_router(_routes.router, prefix="")


# ---------------------------------------------------------------------------
# WebSocket — /live/stream
# ---------------------------------------------------------------------------


@app.websocket("/live/stream/{client_id}")
async def live_stream(ws: WebSocket, client_id: str):
    """
    Real-time stream endpoint.

    Pushes every ~10 s (or immediately on events):
      - Engagement predictions  (channel: prediction)
      - SHAP explanations       (channel: prediction)
      - Confidence-band updates (channel: prediction)
      - VIRAL_ALERT / CASCADE / CLASH / BOOST (channel: alert)
      - Agent weight updates    (channel: agent)
      - Dataset 2 replay ticks  (channel: replay)

    Subscribe with:
        {"action": "subscribe", "channel": "alert", "brand_filter": ["Nike"]}
    """
    await ws_handler(ws, client_id)


@app.websocket("/live/stream")
async def live_stream_anon(ws: WebSocket):
    """Anonymous /live/stream — auto-generates client_id."""
    client_id = f"anon-{uuid.uuid4().hex[:8]}"
    await ws_handler(ws, client_id)


# ---------------------------------------------------------------------------
# Root JSON response (must be before StaticFiles catch-all)
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service":    "REPA — Real-Time Engagement Prediction Agent",
        "version":    VERSION,
        "docs":       "/docs",
        "health":     "/health",
        "websocket":  "ws://<host>/live/stream/<client_id>",
        "predict":    "POST /predict",
        "replay":     "POST /replay/start",
        "components": {
            "1_data_pipeline":    "complete",
            "2_feature_engineering": "complete",
            "3_ml_model":         "partial — wire model_trainer.py output to MODEL_DIR",
            "4_agent":            "stub — replace _stub_predict with Component 4 agents",
            "5_backend_api":      "this service",
            "6_dashboard_ui":     "connect to ws://<host>/live/stream",
        },
    }


# ---------------------------------------------------------------------------
# Static files — MUST be last (catch-all for frontend HTML/CSS/JS)
# ---------------------------------------------------------------------------

frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
    logger.info("Frontend static files mounted from %s", frontend_dir)
else:
    logger.warning("Frontend directory not found at %s — UI will not be served by API.", frontend_dir)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=os.getenv("RELOAD", "false").lower() == "true",
        log_level=LOG_LEVEL.lower(),
        ws_ping_interval=20,   # keep /live/stream alive during long demo sessions
        ws_ping_timeout=10,
    )
