"""
db.py  — REPA Component 5
Async SQLite storage for prediction history, SHAP explanations, alerts,
agent decisions, and model metrics.

Tables
------
posts            → every post submitted to /predict
predictions      → ML output per post (with SHAP JSON blob)
alerts           → VIRAL_ALERT, CASCADE, CLASH, BOOST, STYLE_MISMATCH events
agent_decisions  → log of Bayesian weight updates from Component 4 agents
model_metrics    → Component 3 evaluation results (loaded once at startup)
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime
from math import ceil
from typing import Any, Dict, List, Optional, Tuple

import aiosqlite

from schemas import (
    AlertOut,
    AlertType,
    CurveShape,
    EngagementPrediction,
    FeatureImportanceItem,
    ModelMetrics,
    PostIn,
    PostOut,
    SHAPExplanation,
    TargetMetrics,
)

logger = logging.getLogger(__name__)

DB_PATH = "repa_history.db"
_db_path: str = DB_PATH


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


async def init_db(path: str = DB_PATH) -> None:
    global _db_path
    _db_path = path

    async with aiosqlite.connect(_db_path) as db:
        db.row_factory = aiosqlite.Row
        await db.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;

            /* ── Posts ─────────────────────────────────────────────── */
            CREATE TABLE IF NOT EXISTS posts (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                brand_name       TEXT    NOT NULL,
                text_content     TEXT    NOT NULL,
                mentions         TEXT    NOT NULL DEFAULT '[]',
                hashtags         TEXT    NOT NULL DEFAULT '[]',
                has_image        INTEGER NOT NULL DEFAULT 0,
                followers_count  INTEGER NOT NULL DEFAULT 0,
                hook_score       REAL,
                style_score      REAL,
                collab_score     REAL,
                post_ts          TEXT    NOT NULL,
                received_at      TEXT    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_posts_brand
                ON posts (brand_name, post_ts DESC);

            /* ── Predictions ────────────────────────────────────────── */
            CREATE TABLE IF NOT EXISTS predictions (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id              INTEGER NOT NULL REFERENCES posts(id),
                brand_name           TEXT    NOT NULL,
                likes_log            REAL    NOT NULL,
                reposts_log          REAL    NOT NULL,
                comments_log         REAL    NOT NULL,
                engagement_rate_log  REAL    NOT NULL,
                engagement_1h        REAL    NOT NULL,
                engagement_6h        REAL    NOT NULL,
                engagement_48h       REAL    NOT NULL,
                curve_shape          TEXT    NOT NULL DEFAULT 'UNKNOWN',
                curve_adjustment_pct REAL    NOT NULL DEFAULT 0.0,
                confidence           REAL    NOT NULL DEFAULT 0.5,
                confidence_low       REAL    NOT NULL,
                confidence_high      REAL    NOT NULL,
                shap_json            TEXT,          -- SHAPExplanation JSON blob
                predicted_at         TEXT    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_brand
                ON predictions (brand_name, predicted_at DESC);
            CREATE INDEX IF NOT EXISTS idx_predictions_post
                ON predictions (post_id);

            /* ── Alerts ─────────────────────────────────────────────── */
            CREATE TABLE IF NOT EXISTS alerts (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type   TEXT    NOT NULL,
                brand_name   TEXT    NOT NULL,
                post_id      INTEGER,
                message      TEXT    NOT NULL,
                severity     TEXT    NOT NULL DEFAULT 'warning',
                metadata     TEXT    NOT NULL DEFAULT '{}',
                triggered_at TEXT    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_brand
                ON alerts (brand_name, triggered_at DESC);

            /* ── Agent decisions ─────────────────────────────────────── */
            CREATE TABLE IF NOT EXISTS agent_decisions (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT    NOT NULL,
                brand_name TEXT    NOT NULL,
                post_id    INTEGER,
                alpha      REAL    NOT NULL,
                beta       REAL    NOT NULL,
                gamma      REAL    NOT NULL,
                signal     TEXT,
                decided_at TEXT    NOT NULL
            );

            /* ── Model metrics (Component 3 evaluation results) ───── */
            CREATE TABLE IF NOT EXISTS model_metrics (
                id                        INTEGER PRIMARY KEY AUTOINCREMENT,
                val_engagement_rate_rmse  REAL,
                val_likes_rmse            REAL,
                val_reposts_rmse          REAL,
                val_comments_rmse         REAL,
                curve_shape_accuracy      REAL,
                per_target_json           TEXT,
                per_brand_json            TEXT,
                inference_time_ms         REAL,
                trained_at                TEXT,
                loaded_at                 TEXT NOT NULL
            );
            """
        )
        await db.commit()
    logger.info("SQLite DB initialised at %s", _db_path)


async def close_db() -> None:
    logger.info("DB module shut down.")


async def db_ping() -> bool:
    try:
        async with aiosqlite.connect(_db_path) as db:
            await db.execute("SELECT 1")
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Posts
# ---------------------------------------------------------------------------


async def insert_post(post: PostIn) -> PostOut:
    now = datetime.utcnow()
    async with aiosqlite.connect(_db_path) as db:
        cur = await db.execute(
            """
            INSERT INTO posts
              (brand_name, text_content, mentions, hashtags, has_image,
               followers_count, hook_score, style_score, collab_score,
               post_ts, received_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                post.brand_name,
                post.text_content,
                json.dumps(post.mentions),
                json.dumps(post.hashtags),
                int(post.has_image),
                post.followers_count,
                post.hook_score,
                post.style_composite_score,
                post.collab_score,
                post.timestamp.isoformat(),
                now.isoformat(),
            ),
        )
        await db.commit()
        row_id = cur.lastrowid

    return PostOut(id=row_id, received_at=now, **post.model_dump())


async def get_post(post_id: int) -> Optional[PostOut]:
    async with aiosqlite.connect(_db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT * FROM posts WHERE id = ?", (post_id,)
        )
    if not rows:
        return None
    r = rows[0]
    return PostOut(
        id=r["id"],
        brand_name=r["brand_name"],
        text_content=r["text_content"],
        mentions=json.loads(r["mentions"]),
        hashtags=json.loads(r["hashtags"]),
        has_image=bool(r["has_image"]),
        followers_count=r["followers_count"],
        hook_score=r["hook_score"],
        style_composite_score=r["style_score"],
        collab_score=r["collab_score"],
        timestamp=datetime.fromisoformat(r["post_ts"]),
        received_at=datetime.fromisoformat(r["received_at"]),
    )


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


async def insert_prediction(
    post_id: int,
    pred: EngagementPrediction,
    shap: Optional[SHAPExplanation] = None,
) -> int:
    shap_json = shap.model_dump_json() if shap else None
    async with aiosqlite.connect(_db_path) as db:
        cur = await db.execute(
            """
            INSERT INTO predictions
              (post_id, brand_name, likes_log, reposts_log, comments_log,
               engagement_rate_log, engagement_1h, engagement_6h, engagement_48h,
               curve_shape, curve_adjustment_pct,
               confidence, confidence_low, confidence_high,
               shap_json, predicted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                post_id,
                pred.brand_name,
                pred.likes_log,
                pred.reposts_log,
                pred.comments_log,
                pred.engagement_rate_log,
                pred.engagement_1h,
                pred.engagement_6h,
                pred.engagement_48h,
                pred.curve_shape.value,
                pred.curve_adjustment_pct,
                pred.confidence,
                pred.confidence_low,
                pred.confidence_high,
                shap_json,
                pred.predicted_at.isoformat(),
            ),
        )
        await db.commit()
        return cur.lastrowid  # type: ignore[return-value]


async def get_predictions(
    brand_name: Optional[str] = None,
    curve_shape: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    clauses, params = [], []
    if brand_name:
        clauses.append("brand_name = ?"); params.append(brand_name)
    if curve_shape:
        clauses.append("curve_shape = ?"); params.append(curve_shape)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    async with aiosqlite.connect(_db_path) as db:
        db.row_factory = aiosqlite.Row
        cnt = await db.execute_fetchall(
            f"SELECT COUNT(*) as n FROM predictions {where}", params
        )
        total = cnt[0]["n"] if cnt else 0
        rows = await db.execute_fetchall(
            f"SELECT * FROM predictions {where} ORDER BY predicted_at DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )

    return [dict(r) for r in rows], total


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


async def insert_alert(
    alert_type: AlertType,
    brand_name: str,
    message: str,
    severity: str = "warning",
    post_id: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> AlertOut:
    now = datetime.utcnow()
    async with aiosqlite.connect(_db_path) as db:
        cur = await db.execute(
            """
            INSERT INTO alerts (alert_type, brand_name, post_id, message, severity, metadata, triggered_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert_type.value,
                brand_name,
                post_id,
                message,
                severity,
                json.dumps(metadata or {}),
                now.isoformat(),
            ),
        )
        await db.commit()
        row_id = cur.lastrowid

    return AlertOut(
        id=row_id,
        alert_type=alert_type,
        brand_name=brand_name,
        post_id=post_id,
        message=message,
        severity=severity,
        triggered_at=now,
        metadata=metadata or {},
    )


async def get_alerts(
    brand_name: Optional[str] = None,
    alert_type: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Tuple[List[AlertOut], int]:
    clauses, params = [], []
    if brand_name:
        clauses.append("brand_name = ?"); params.append(brand_name)
    if alert_type:
        clauses.append("alert_type = ?"); params.append(alert_type)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    async with aiosqlite.connect(_db_path) as db:
        db.row_factory = aiosqlite.Row
        cnt = await db.execute_fetchall(
            f"SELECT COUNT(*) as n FROM alerts {where}", params
        )
        total = cnt[0]["n"] if cnt else 0
        rows = await db.execute_fetchall(
            f"SELECT * FROM alerts {where} ORDER BY triggered_at DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )

    return [
        AlertOut(
            id=r["id"],
            alert_type=AlertType(r["alert_type"]),
            brand_name=r["brand_name"],
            post_id=r["post_id"],
            message=r["message"],
            severity=r["severity"],
            triggered_at=datetime.fromisoformat(r["triggered_at"]),
            metadata=json.loads(r["metadata"]),
        )
        for r in rows
    ], total


# ---------------------------------------------------------------------------
# Agent decisions
# ---------------------------------------------------------------------------


async def log_agent_decision(
    agent_name: str,
    brand_name: str,
    alpha: float,
    beta: float,
    gamma: float,
    signal: Optional[str] = None,
    post_id: Optional[int] = None,
) -> None:
    now = datetime.utcnow()
    async with aiosqlite.connect(_db_path) as db:
        await db.execute(
            """
            INSERT INTO agent_decisions
              (agent_name, brand_name, post_id, alpha, beta, gamma, signal, decided_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (agent_name, brand_name, post_id, alpha, beta, gamma, signal, now.isoformat()),
        )
        await db.commit()


# ---------------------------------------------------------------------------
# Model metrics (Component 3 bridge)
# ---------------------------------------------------------------------------


async def store_model_metrics(metrics: ModelMetrics) -> None:
    now = datetime.utcnow()
    async with aiosqlite.connect(_db_path) as db:
        await db.execute(
            """
            INSERT INTO model_metrics
              (val_engagement_rate_rmse, val_likes_rmse, val_reposts_rmse,
               val_comments_rmse, curve_shape_accuracy,
               per_target_json, per_brand_json, inference_time_ms,
               trained_at, loaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metrics.val_engagement_rate_rmse,
                metrics.val_likes_rmse,
                metrics.val_reposts_rmse,
                metrics.val_comments_rmse,
                metrics.curve_shape_accuracy,
                json.dumps([t.model_dump() for t in metrics.per_target]),
                json.dumps(metrics.per_brand),
                metrics.inference_time_ms,
                metrics.trained_at.isoformat() if metrics.trained_at else None,
                now.isoformat(),
            ),
        )
        await db.commit()
    logger.info(
        "Model metrics stored — val RMSE=%.4f, curve acc=%.1f%%",
        metrics.val_engagement_rate_rmse,
        metrics.curve_shape_accuracy * 100,
    )


async def get_latest_model_metrics() -> Optional[ModelMetrics]:
    async with aiosqlite.connect(_db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT * FROM model_metrics ORDER BY loaded_at DESC LIMIT 1"
        )
    if not rows:
        return None
    r = rows[0]
    per_target = [TargetMetrics(**t) for t in json.loads(r["per_target_json"] or "[]")]
    return ModelMetrics(
        val_engagement_rate_rmse=r["val_engagement_rate_rmse"],
        val_likes_rmse=r["val_likes_rmse"],
        val_reposts_rmse=r["val_reposts_rmse"],
        val_comments_rmse=r["val_comments_rmse"],
        curve_shape_accuracy=r["curve_shape_accuracy"],
        per_target=per_target,
        per_brand=json.loads(r["per_brand_json"] or "{}"),
        inference_time_ms=r["inference_time_ms"],
        trained_at=datetime.fromisoformat(r["trained_at"]) if r["trained_at"] else None,
    )
