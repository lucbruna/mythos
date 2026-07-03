"""Background task queue using Redis."""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from redis import Redis

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_PREFIX = "mythos:queue:"


def get_redis() -> Redis:
    return Redis.from_url(REDIS_URL, decode_responses=True)


class TaskQueue:
    """Simple Redis-backed task queue for background processing."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.queue_key = f"{QUEUE_PREFIX}{name}"
        self.processing_key = f"{QUEUE_PREFIX}{name}:processing"
        self.redis = get_redis()

    def enqueue(
        self,
        task_type: str,
        payload: dict[str, Any],
        priority: int = 0,
        delay_seconds: int = 0,
    ) -> str:
        task_id = str(uuid.uuid4())
        task = {
            "id": task_id,
            "type": task_type,
            "payload": payload,
            "priority": priority,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "attempts": 0,
            "max_attempts": 3,
        }
        score = (priority * -10000) + (datetime.now(timezone.utc).timestamp() + delay_seconds)
        self.redis.zadd(self.queue_key, {json.dumps(task): score})
        logger.info("Enqueued task %s: %s", task_id, task_type)
        return task_id

    def dequeue(self, timeout: int = 5) -> Optional[dict[str, Any]]:
        """Atomically pop the highest-priority task."""
        result = self.redis.zpopmin(self.queue_key, count=1)
        if not result:
            return None
        task_str, _ = result[0]
        task: dict[str, Any] = json.loads(task_str)
        task["attempts"] += 1
        pipe = self.redis.pipeline()
        pipe.hset(self.processing_key, task["id"], json.dumps(task))
        pipe.expire(self.processing_key, timeout)
        pipe.execute()
        return task

    def complete(self, task_id: str) -> None:
        self.redis.hdel(self.processing_key, task_id)
        logger.debug("Task %s completed", task_id)

    def fail(self, task_id: str, error: str) -> Optional[str]:
        raw = self.redis.hget(self.processing_key, task_id)
        if not raw:
            return None
        task: dict[str, Any] = json.loads(raw)
        task["error"] = error
        if task["attempts"] < task["max_attempts"]:
            task["attempts"] += 1
            score = datetime.now(timezone.utc).timestamp() + (task["attempts"] * 10)
            self.redis.zadd(self.queue_key, {json.dumps(task): score})
            logger.warning("Re-enqueued task %s (attempt %d/%d)", task_id, task["attempts"], task["max_attempts"])
            return "retry"
        logger.error("Task %s failed permanently: %s", task_id, error)
        self.redis.hdel(self.processing_key, task_id)
        return "failed"

    def stats(self) -> dict[str, Any]:
        return {
            "pending": self.redis.zcard(self.queue_key),
            "processing": self.redis.hlen(self.processing_key),
            "queue": self.name,
        }


class TaskWorker:
    """Simple worker that processes tasks from a queue."""

    def __init__(self, queue: TaskQueue, handlers: dict[str, Callable]) -> None:
        self.queue = queue
        self.handlers = handlers
        self._running = False

    def start(self, poll_interval: float = 0.5) -> None:
        self._running = True
        logger.info("Worker started for queue '%s'", self.queue.name)
        while self._running:
            task = self.queue.dequeue(timeout=5)
            if task is None:
                continue
            handler = self.handlers.get(task["type"])
            if handler is None:
                logger.error("No handler for task type: %s", task["type"])
                self.queue.fail(task["id"], "No handler")
                continue
            try:
                handler(task["payload"])
                self.queue.complete(task["id"])
            except Exception as e:
                logger.exception("Task %s failed", task["id"])
                self.queue.fail(task["id"], str(e))

    def stop(self) -> None:
        self._running = False
