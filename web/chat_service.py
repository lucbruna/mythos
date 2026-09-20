"""Async boundary between the ASGI gateway and the synchronous agent engine."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import AsyncIterator
from typing import Any, Callable

from core.performance_metrics import performance_metrics


class QueueFullError(Exception):
    """Raised when admission control rejects work to protect throughput."""


class AdmissionScheduler:
    """Bounded-priority, single-worker scheduler for a stateful agent.

    Admission control rejects work early when the global queue is saturated or
    a single session already holds its share of slots, and enforces a deadline
    so a caller never waits unboundedly for a slot.
    """

    def __init__(
        self,
        max_queue_depth: int = 256,
        max_per_scope: int = 8,
        default_timeout: float | None = None,
    ) -> None:
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._sequence = itertools.count()
        self._worker: asyncio.Task | None = None
        self._max_queue_depth = max_queue_depth
        self._max_per_scope = max_per_scope
        self._default_timeout = default_timeout
        self._pending_by_scope: dict[str, int] = {}

    async def submit(
        self,
        priority: int,
        operation: Callable[[], Any],
        *,
        scope: str = "",
        timeout: float | None = None,
    ) -> Any:
        """Execute an operation in priority order and return its result."""
        self._ensure_worker()
        if self._queue.qsize() >= self._max_queue_depth:
            performance_metrics.increment("chat_admission_rejected_total")
            raise QueueFullError("admission queue saturated")
        if scope and self._pending_by_scope.get(scope, 0) >= self._max_per_scope:
            performance_metrics.increment("chat_admission_scope_rejected_total")
            raise QueueFullError("session concurrency limit reached")

        future = asyncio.get_running_loop().create_future()
        submitted_at = time.perf_counter()
        if scope:
            self._pending_by_scope[scope] = self._pending_by_scope.get(scope, 0) + 1
        await self._queue.put((-priority, next(self._sequence), submitted_at, operation, future))

        deadline = timeout if timeout is not None else self._default_timeout
        try:
            if deadline is not None:
                return await asyncio.wait_for(future, timeout=deadline)
            return await future
        except asyncio.TimeoutError:
            performance_metrics.increment("chat_admission_timeouts_total")
            raise
        finally:
            if scope:
                remaining = self._pending_by_scope.get(scope, 1) - 1
                if remaining > 0:
                    self._pending_by_scope[scope] = remaining
                else:
                    self._pending_by_scope.pop(scope, None)

    def status(self) -> dict:
        """Return bounded operational queue state."""
        return {
            "queued": self._queue.qsize(),
            "worker_running": bool(self._worker and not self._worker.done()),
            "max_queue_depth": self._max_queue_depth,
            "max_per_scope": self._max_per_scope,
            "active_scopes": len(self._pending_by_scope),
        }

    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="mythos-chat-admission")

    async def _run(self) -> None:
        while True:
            _, _, submitted_at, operation, future = await self._queue.get()
            performance_metrics.record_latency("chat_queue_wait", (time.perf_counter() - submitted_at) * 1_000)
            try:
                result = await asyncio.to_thread(operation)
            except Exception as exc:
                if not future.cancelled():
                    future.set_exception(exc)
            else:
                if not future.cancelled():
                    future.set_result(result)
            finally:
                self._queue.task_done()


class ChatService:
    """Serialize access to the stateful agent while keeping ASGI non-blocking.

    ``AIAgent`` mutates conversation state and callback attributes during a
    response. Until it is made session-isolated, one in-process generation at a
    time is the safe concurrency limit. The gateway can nevertheless continue
    serving health checks, static assets, and queued clients.
    """

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._scheduler = AdmissionScheduler()

    async def complete(
        self,
        message: str,
        priority: int = 5,
        *,
        scope: str = "",
        timeout: float | None = None,
    ) -> str:
        """Run a complete response outside the event loop."""
        return await self._scheduler.submit(
            priority,
            lambda: self._agent.process_message(message),
            scope=scope,
            timeout=timeout,
        )

    async def stream(
        self,
        message: str,
        priority: int = 5,
        *,
        scope: str = "",
        timeout: float | None = None,
    ) -> AsyncIterator[dict]:
        """Yield token, status, and completion events from one agent request."""
        events: asyncio.Queue[dict] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        emitted_tokens = False
        started = time.perf_counter()
        first_token_at: float | None = None
        token_count = 0

        def emit(event_type: str, payload: dict) -> None:
            loop.call_soon_threadsafe(events.put_nowait, {"type": event_type, **payload})

        def on_token(token: str) -> None:
            emit("token", {"token": token})

        def on_status(status: str) -> None:
            emit("status", {"status": status})

        def process() -> str:
            previous_token = getattr(self._agent, "on_token", None)
            previous_status = getattr(self._agent, "on_status", None)
            self._agent.on_token = on_token
            self._agent.on_status = on_status
            try:
                return self._agent.process_message(message)
            finally:
                self._agent.on_token = previous_token
                self._agent.on_status = previous_status

        task = asyncio.create_task(
            self._scheduler.submit(priority, process, scope=scope, timeout=timeout)
        )
        while not task.done() or not events.empty():
            try:
                event = await asyncio.wait_for(events.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            if event["type"] == "token":
                emitted_tokens = True
                token_count += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    performance_metrics.record_latency("chat_ttft", (first_token_at - started) * 1_000)
            yield event

        response = await task
        if first_token_at is not None and token_count:
            decode_ms = (time.perf_counter() - first_token_at) * 1_000
            per_token_ms = decode_ms / (token_count - 1) if token_count > 1 else decode_ms
            performance_metrics.record_latency("chat_tpot", per_token_ms)
            performance_metrics.increment("chat_tokens_total", token_count)
        if not emitted_tokens and response:
            yield {"type": "token", "token": response}
        yield {"type": "done", "response": response}

    def status(self) -> dict:
        """Return admission queue state for operational endpoints."""
        return self._scheduler.status()
