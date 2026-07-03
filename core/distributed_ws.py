"""Distributed WebSocket via Redis Pub/Sub for multi-worker scaling."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class WSMessage:
    event: str
    data: Dict[str, Any]
    room: str = "global"
    user_id: str = ""


class RedisPubSubManager:
    """Pub/sub bridge for distributed WebSocket across workers.

    Each worker subscribes to Redis channels and publishes messages
    that get fanned out to all connected clients across all workers.
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        self.redis_url = redis_url
        self._pub = None
        self._sub = None
        self._handlers: Dict[str, List[Callable]] = {}
        self._running = False

    async def connect(self) -> None:
        try:
            import aioredis
            self._pub = await aioredis.from_url(self.redis_url)
            self._sub = aioredis.from_url(self.redis_url)
            self._running = True
            asyncio.create_task(self._listen())
            logger.info("Redis Pub/Sub connected: %s", self.redis_url)
        except Exception as exc:
            logger.warning("Redis not available, running in-memory only: %s", exc)

    async def publish(self, message: WSMessage) -> None:
        if self._pub is None:
            return
        channel = f"ws:{message.room}"
        payload = json.dumps({"event": message.event, "data": message.data, "user_id": message.user_id})
        await self._pub.publish(channel, payload)

    async def subscribe(self, room: str, handler: Callable) -> None:
        if room not in self._handlers:
            self._handlers[room] = []
        self._handlers[room].append(handler)

    async def _listen(self) -> None:
        if self._sub is None:
            return
        try:
            async with self._sub as conn:
                ps = conn.pubsub()
                await ps.subscribe("ws:global")
                async for msg in ps.listen():
                    if msg["type"] != "message":
                        continue
                    try:
                        payload = json.loads(msg["data"])
                        await self._dispatch(payload)
                    except json.JSONDecodeError:
                        continue
        except Exception as exc:
            logger.error("Redis listener error: %s", exc)

    async def _dispatch(self, payload: dict) -> None:
        room = payload.get("room", "global")
        handlers = self._handlers.get(room, []) + self._handlers.get("global", [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(payload)
                else:
                    handler(payload)
            except Exception as exc:
                logger.error("Handler error: %s", exc)

    async def disconnect(self) -> None:
        self._running = False
        if self._pub:
            await self._pub.close()
        if self._sub:
            await self._sub.close()


class ConnectionManager:
    """Manages active WebSocket connections with room-based grouping."""

    def __init__(self) -> None:
        self._connections: Dict[str, Any] = {}
        self._rooms: Dict[str, Set[str]] = {"global": set()}

    async def connect(self, ws: Any, user_id: str) -> None:
        self._connections[user_id] = ws
        self._rooms["global"].add(user_id)
        logger.info("WS connected: %s (total: %d)", user_id, len(self._connections))

    async def disconnect(self, user_id: str) -> None:
        self._connections.pop(user_id, None)
        for room in self._rooms.values():
            room.discard(user_id)

    async def send_to(self, user_id: str, event: str, data: dict) -> None:
        ws = self._connections.get(user_id)
        if ws:
            try:
                await ws.send_json({"event": event, "data": data})
            except Exception:
                await self.disconnect(user_id)

    async def broadcast(self, event: str, data: dict, room: str = "global") -> None:
        for user_id in list(self._rooms.get(room, set())):
            await self.send_to(user_id, event, data)


pubsub_manager = RedisPubSubManager()
connection_manager = ConnectionManager()
