"""
cache.py  — REPA Component 5
Redis client + typed cache helpers.

Key namespaces
--------------
pred:latest:<brand>      → latest EngagementPrediction per brand
pred:history:<post_id>   → full prediction for a specific post (1 h TTL)
shap:<post_id>           → SHAPExplanation (expensive to compute, cache 1 h)
cf:<fingerprint>         → CounterfactualResponse (5 min TTL)
velocity:<brand>         → sorted-set of (timestamp, likes_per_min) for Agent 2
agent:state              → AgentStatus JSON (singleton)
alert:dedup:<fp>         → dedup window for repeated alerts (30 s)
replay:state             → ReplayState JSON (singleton)
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import redis.asyncio as aioredis
from redis.asyncio import Redis

from schemas import AgentStatus, CounterfactualResponse, EngagementPrediction, SHAPExplanation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REDIS_URL_DEFAULT = "redis://localhost:6379/0"

PREFIX_PRED_LATEST  = "pred:latest:"
PREFIX_PRED_HISTORY = "pred:history:"
PREFIX_SHAP         = "shap:"
PREFIX_CF           = "cf:"
PREFIX_VELOCITY     = "velocity:"
PREFIX_ALERT_DEDUP  = "alert:dedup:"
KEY_AGENT_STATE     = "agent:state"
KEY_REPLAY_STATE    = "replay:state"

TTL_PRED_LATEST  = 3_600   # 1 h — last-known-good per brand
TTL_PRED_HISTORY = 3_600   # 1 h — per-post lookup
TTL_SHAP         = 3_600   # 1 h — SHAP is expensive
TTL_CF           = 300     # 5 min — counterfactuals are session-scoped
TTL_VELOCITY     = 1_800   # 30 min rolling window
TTL_ALERT_DEDUP  = 30      # 30 s dedup window
VELOCITY_MAX_LEN = 200     # keep last N velocity readings per brand

# ---------------------------------------------------------------------------
# In-memory fallback store (used when Redis is unavailable)
# ---------------------------------------------------------------------------
# Stores critical singleton keys so that agent state, replay state, and
# alert dedup all work within the same process lifetime without Redis.

_mem_store: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Client lifecycle
# ---------------------------------------------------------------------------

_redis: Optional[Redis] = None
_redis_available: bool = False


async def init_redis(url: str = REDIS_URL_DEFAULT) -> Redis:
    global _redis, _redis_available
    _redis = aioredis.from_url(
        url,
        encoding="utf-8",
        decode_responses=True,
        max_connections=20,
    )
    await _redis.ping()
    _redis_available = True
    logger.info("Redis connected: %s", url)
    return _redis


async def close_redis() -> None:
    global _redis
    if _redis:
        await _redis.aclose()
        _redis = None
        logger.info("Redis connection closed.")


def get_redis() -> Redis:
    if not _redis_available or _redis is None:
        raise RuntimeError("Redis not available.")
    return _redis


async def redis_ping() -> bool:
    try:
        return await get_redis().ping()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Latest prediction per brand
# ---------------------------------------------------------------------------


async def set_latest_prediction(pred: EngagementPrediction) -> None:
    """Cache the most-recent prediction for a brand (overwrites previous)."""
    key = f"{PREFIX_PRED_LATEST}{pred.brand_name}"
    await get_redis().set(key, pred.model_dump_json(), ex=TTL_PRED_LATEST)


async def get_latest_prediction(brand_name: str) -> Optional[EngagementPrediction]:
    raw = await get_redis().get(f"{PREFIX_PRED_LATEST}{brand_name}")
    return EngagementPrediction.model_validate_json(raw) if raw else None


async def get_all_latest_predictions() -> Dict[str, EngagementPrediction]:
    """Return {brand_name: EngagementPrediction} for every cached brand."""
    r = get_redis()
    keys = await r.keys(f"{PREFIX_PRED_LATEST}*")
    if not keys:
        return {}
    values = await r.mget(*keys)
    result: Dict[str, EngagementPrediction] = {}
    for key, raw in zip(keys, values):
        if raw:
            brand = key.removeprefix(PREFIX_PRED_LATEST)
            result[brand] = EngagementPrediction.model_validate_json(raw)
    return result


# ---------------------------------------------------------------------------
# Per-post prediction lookup
# ---------------------------------------------------------------------------


async def cache_prediction(post_id: int, pred: EngagementPrediction) -> None:
    key = f"{PREFIX_PRED_HISTORY}{post_id}"
    await get_redis().set(key, pred.model_dump_json(), ex=TTL_PRED_HISTORY)


async def get_cached_prediction(post_id: int) -> Optional[EngagementPrediction]:
    raw = await get_redis().get(f"{PREFIX_PRED_HISTORY}{post_id}")
    return EngagementPrediction.model_validate_json(raw) if raw else None


# ---------------------------------------------------------------------------
# SHAP explanation cache (expensive to compute)
# ---------------------------------------------------------------------------


async def cache_shap(post_id: int, shap: SHAPExplanation) -> None:
    key = f"{PREFIX_SHAP}{post_id}"
    await get_redis().set(key, shap.model_dump_json(), ex=TTL_SHAP)


async def get_cached_shap(post_id: int) -> Optional[SHAPExplanation]:
    raw = await get_redis().get(f"{PREFIX_SHAP}{post_id}")
    return SHAPExplanation.model_validate_json(raw) if raw else None


# ---------------------------------------------------------------------------
# Counterfactual cache (keyed by content fingerprint)
# ---------------------------------------------------------------------------


async def cache_counterfactual(fingerprint: str, result: CounterfactualResponse) -> None:
    key = f"{PREFIX_CF}{fingerprint}"
    await get_redis().set(key, result.model_dump_json(), ex=TTL_CF)


async def get_cached_counterfactual(fingerprint: str) -> Optional[CounterfactualResponse]:
    raw = await get_redis().get(f"{PREFIX_CF}{fingerprint}")
    return CounterfactualResponse.model_validate_json(raw) if raw else None


# ---------------------------------------------------------------------------
# Brand velocity tracking (sorted-set, for Agent 2)
# ---------------------------------------------------------------------------


async def push_velocity(brand_name: str, ts: float, likes_per_min: float) -> None:
    """
    Record a likes-per-minute sample in the brand's velocity sorted-set.
    Score = unix timestamp; member = JSON {ts, lpm}.
    """
    r = get_redis()
    key = f"{PREFIX_VELOCITY}{brand_name}"
    member = json.dumps({"ts": ts, "lpm": likes_per_min})
    await r.zadd(key, {member: ts})
    # Trim to keep at most VELOCITY_MAX_LEN entries
    await r.zremrangebyrank(key, 0, -(VELOCITY_MAX_LEN + 1))
    await r.expire(key, TTL_VELOCITY)


async def get_velocity_window(
    brand_name: str,
    start_ts: float = 0.0,
    end_ts: float = float("inf"),
    limit: int = 50,
) -> List[Dict[str, float]]:
    """Return recent velocity samples as list of {ts, lpm} dicts."""
    r = get_redis()
    key = f"{PREFIX_VELOCITY}{brand_name}"
    raws = await r.zrangebyscore(key, start_ts, end_ts, start=0, num=limit)
    return [json.loads(raw) for raw in raws]


async def get_brand_baseline_lpm(brand_name: str) -> float:
    """Compute the average likes-per-minute over the last 30 min window."""
    samples = await get_velocity_window(brand_name, limit=VELOCITY_MAX_LEN)
    if not samples:
        return 1.0   # safe default to avoid div-by-zero
    return sum(s["lpm"] for s in samples) / len(samples)


# ---------------------------------------------------------------------------
# Alert deduplication
# ---------------------------------------------------------------------------


async def is_alert_duplicate(fingerprint: str) -> bool:
    """
    Return True if this alert fingerprint was seen within ALERT_DEDUP_TTL.
    Falls back to an in-memory set when Redis is unavailable.
    """
    dedup_key = f"{PREFIX_ALERT_DEDUP}{fingerprint}"
    try:
        result = await get_redis().set(
            dedup_key, "1",
            ex=TTL_ALERT_DEDUP, nx=True
        )
        return result is None   # None = key already existed → duplicate
    except Exception:
        pass
    # In-memory fallback: use _mem_store as a simple seen-set
    if dedup_key in _mem_store:
        return True
    _mem_store[dedup_key] = True
    return False


# ---------------------------------------------------------------------------
# Agent state (Bayesian weights + active alerts)
# ---------------------------------------------------------------------------


async def set_agent_state(state: AgentStatus) -> None:
    """Persist agent state to Redis with in-memory fallback."""
    payload = state.model_dump_json()
    _mem_store[KEY_AGENT_STATE] = payload          # always write in-memory
    try:
        await get_redis().set(KEY_AGENT_STATE, payload)
    except Exception:
        pass  # Redis unavailable — in-memory copy is sufficient


async def get_agent_state() -> Optional[AgentStatus]:
    """Read agent state from Redis, falling back to in-memory store."""
    try:
        raw = await get_redis().get(KEY_AGENT_STATE)
        if raw:
            return AgentStatus.model_validate_json(raw)
    except Exception:
        pass
    # Redis unavailable — use in-memory fallback
    raw = _mem_store.get(KEY_AGENT_STATE)
    return AgentStatus.model_validate_json(raw) if raw else None


# ---------------------------------------------------------------------------
# Replay state
# ---------------------------------------------------------------------------


async def set_replay_state(state: Dict[str, Any]) -> None:
    """Persist replay state to Redis with in-memory fallback."""
    payload = json.dumps(state, default=str)
    _mem_store[KEY_REPLAY_STATE] = payload         # always write in-memory
    try:
        await get_redis().set(KEY_REPLAY_STATE, payload)
    except Exception:
        pass  # Redis unavailable — in-memory copy is sufficient


async def get_replay_state() -> Optional[Dict[str, Any]]:
    """Read replay state from Redis, falling back to in-memory store."""
    try:
        raw = await get_redis().get(KEY_REPLAY_STATE)
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    # Redis unavailable — use in-memory fallback
    raw = _mem_store.get(KEY_REPLAY_STATE)
    return json.loads(raw) if raw else None


async def clear_replay_state() -> None:
    await get_redis().delete(KEY_REPLAY_STATE)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


async def set_json(key: str, value: Any, ttl: int = 300) -> None:
    await get_redis().set(key, json.dumps(value, default=str), ex=ttl)


async def get_json(key: str) -> Optional[Any]:
    raw = await get_redis().get(key)
    return json.loads(raw) if raw else None


async def incr(key: str, amount: int = 1, ttl: Optional[int] = None) -> int:
    r = get_redis()
    val = await r.incrby(key, amount)
    if ttl and val == amount:
        await r.expire(key, ttl)
    return val


async def invalidate(key: str) -> int:
    return await get_redis().delete(key)
