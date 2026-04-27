"""
websocket_handler.py  — REPA Component 5
WebSocket connection manager for /live/stream.

Pushed every ~10 s (or immediately on events):
  • EngagementPrediction updates (channel: prediction)
  • SHAPExplanation          (channel: prediction)
  • Confidence-band updates  (channel: prediction)
  • VIRAL_ALERT / CASCADE / CLASH / BOOST / STYLE_MISMATCH (channel: alert)
  • AgentStatus / Bayesian weight shifts   (channel: agent)
  • Dataset 2 replay ticks  (channel: replay)

Subscription protocol (client → server)
----------------------------------------
    {"action": "subscribe",   "channel": "alert",  "brand_filter": ["Nike"]}
    {"action": "unsubscribe", "channel": "replay"}

brand_filter: empty list means receive all brands on that channel.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket, WebSocketDisconnect

from schemas import WSSChannel, WSMessage, WSSubscribeMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-connection state
# ---------------------------------------------------------------------------


@dataclass
class _Connection:
    ws:           WebSocket
    client_id:    str
    channels:     Set[WSSChannel]  = field(default_factory=lambda: {WSSChannel.ALL})
    brand_filter: Set[str]         = field(default_factory=set)   # empty = all brands
    connected_at: datetime         = field(default_factory=datetime.utcnow)

    def matches(self, msg: WSMessage) -> bool:
        # Channel gate
        if (
            WSSChannel.ALL not in self.channels
            and msg.channel != WSSChannel.ALL
            and msg.channel not in self.channels
        ):
            return False

        # Brand filter (applies to prediction, alert, replay channels)
        if self.brand_filter and msg.channel in (
            WSSChannel.PREDICTION,
            WSSChannel.ALERT,
            WSSChannel.REPLAY,
        ):
            payload = msg.payload
            brand = (
                payload.get("brand_name")
                if isinstance(payload, dict)
                else None
            )
            if brand and brand not in self.brand_filter:
                return False

        return True


# ---------------------------------------------------------------------------
# Connection Manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: Dict[str, _Connection] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self, ws: WebSocket, client_id: str) -> _Connection:
        await ws.accept()
        conn = _Connection(ws=ws, client_id=client_id)
        async with self._lock:
            self._connections[client_id] = conn
        logger.info("WS connected: %s  (total=%d)", client_id, len(self._connections))
        return conn

    async def disconnect(self, client_id: str) -> None:
        async with self._lock:
            self._connections.pop(client_id, None)
        logger.info("WS disconnected: %s  (total=%d)", client_id, len(self._connections))

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------

    async def handle_subscribe(self, client_id: str, msg: WSSubscribeMessage) -> None:
        async with self._lock:
            conn = self._connections.get(client_id)
            if not conn:
                return
            if msg.action == "subscribe":
                conn.channels.add(msg.channel)
                conn.brand_filter.update(msg.brand_filter)
            elif msg.action == "unsubscribe":
                conn.channels.discard(msg.channel)
                for b in msg.brand_filter:
                    conn.brand_filter.discard(b)
        logger.debug("Client %s %s channel=%s brands=%s",
                     client_id, msg.action, msg.channel, msg.brand_filter or "*")

    # ------------------------------------------------------------------
    # Broadcast
    # ------------------------------------------------------------------

    async def broadcast(self, msg: WSMessage) -> int:
        """Fan-out to all matching connections. Returns count of successful sends."""
        payload_text = msg.model_dump_json()
        stale: List[str] = []

        async with self._lock:
            targets = [c for c in self._connections.values() if c.matches(msg)]

        async def _send(conn: _Connection) -> Optional[str]:
            try:
                await conn.ws.send_text(payload_text)
                return None
            except Exception as exc:
                logger.warning("Send failed for %s (%s)", conn.client_id, exc)
                return conn.client_id

        results = await asyncio.gather(*[_send(c) for c in targets], return_exceptions=True)
        stale = [r for r in results if isinstance(r, str)]

        if stale:
            async with self._lock:
                for cid in stale:
                    self._connections.pop(cid, None)
            logger.info("Pruned %d stale WS connection(s).", len(stale))

        return len(targets) - len(stale)

    async def broadcast_prediction(self, payload: Dict[str, Any]) -> None:
        await self.broadcast(WSMessage(
            type="prediction", channel=WSSChannel.PREDICTION, payload=payload
        ))

    async def broadcast_shap(self, payload: Dict[str, Any]) -> None:
        await self.broadcast(WSMessage(
            type="shap", channel=WSSChannel.PREDICTION, payload=payload
        ))

    async def broadcast_alert(self, payload: Dict[str, Any]) -> None:
        await self.broadcast(WSMessage(
            type="alert", channel=WSSChannel.ALERT, payload=payload
        ))

    async def broadcast_agent_update(self, payload: Dict[str, Any]) -> None:
        await self.broadcast(WSMessage(
            type="agent_update", channel=WSSChannel.AGENT, payload=payload
        ))

    async def broadcast_confidence_update(
        self, post_id: int, brand_name: str,
        confidence: float, low: float, high: float
    ) -> None:
        await self.broadcast(WSMessage(
            type="confidence_update",
            channel=WSSChannel.PREDICTION,
            payload={
                "post_id": post_id,
                "brand_name": brand_name,
                "confidence": confidence,
                "confidence_low": low,
                "confidence_high": high,
                "band_width": round(high - low, 4),
            },
        ))

    async def broadcast_replay_tick(self, payload: Dict[str, Any]) -> None:
        await self.broadcast(WSMessage(
            type="replay_tick", channel=WSSChannel.REPLAY, payload=payload
        ))

    async def broadcast_system(self, message: str) -> None:
        await self.broadcast(WSMessage(
            type="system", channel=WSSChannel.ALL, payload={"message": message}
        ))

    async def send_to(self, client_id: str, msg: WSMessage) -> bool:
        async with self._lock:
            conn = self._connections.get(client_id)
        if conn is None:
            return False
        try:
            await conn.ws.send_text(msg.model_dump_json())
            return True
        except Exception:
            await self.disconnect(client_id)
            return False

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    def connection_info(self) -> List[Dict[str, Any]]:
        return [
            {
                "client_id":    c.client_id,
                "channels":     [ch.value for ch in c.channels],
                "brand_filter": sorted(c.brand_filter),
                "connected_at": c.connected_at.isoformat(),
            }
            for c in self._connections.values()
        ]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

manager = ConnectionManager()


# ---------------------------------------------------------------------------
# WebSocket handler loop
# ---------------------------------------------------------------------------


async def ws_handler(ws: WebSocket, client_id: str) -> None:
    """
    Full lifecycle handler for a single /live/stream connection.

    Usage:
        @app.websocket("/live/stream/{client_id}")
        async def endpoint(ws: WebSocket, client_id: str):
            await ws_handler(ws, client_id)
    """
    conn = await manager.connect(ws, client_id)

    await manager.send_to(
        client_id,
        WSMessage(
            type="system",
            channel=WSSChannel.ALL,
            payload={
                "message": (
                    f"Connected as {client_id}. "
                    "Subscribe with: {\"action\":\"subscribe\",\"channel\":\"prediction\","
                    "\"brand_filter\":[\"Nike\"]}"
                ),
                "available_channels": [c.value for c in WSSChannel],
            },
        ),
    )

    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await manager.send_to(client_id, WSMessage(
                    type="error", channel=WSSChannel.ALL,
                    payload={"detail": "Invalid JSON — expected {action, channel, brand_filter}"}
                ))
                continue

            if "action" in data:
                try:
                    sub = WSSubscribeMessage.model_validate(data)
                    await manager.handle_subscribe(client_id, sub)
                    await manager.send_to(client_id, WSMessage(
                        type="system", channel=WSSChannel.ALL,
                        payload={"message": f"ack: {sub.action} channel={sub.channel.value}"}
                    ))
                except Exception as exc:
                    await manager.send_to(client_id, WSMessage(
                        type="error", channel=WSSChannel.ALL,
                        payload={"detail": str(exc)}
                    ))
            else:
                await manager.send_to(client_id, WSMessage(
                    type="error", channel=WSSChannel.ALL,
                    payload={"detail": "Unknown command. Send {action, channel, brand_filter}."}
                ))

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.exception("Unexpected WS error for %s: %s", client_id, exc)
    finally:
        await manager.disconnect(client_id)
