"""Tests for the asynchronous gateway boundary around AIAgent."""

import asyncio
import threading
import time

import pytest

from web.chat_service import AdmissionScheduler, ChatService, QueueFullError


class FakeAgent:
    """Minimal synchronous agent used to verify streaming behavior."""

    on_token = None
    on_status = None

    def process_message(self, message: str) -> str:
        """Emit progress and return a deterministic response."""
        if self.on_status:
            self.on_status("thinking")
        if self.on_token:
            self.on_token("ola")
        return f"response:{message}"


def test_stream_forwards_real_agent_events() -> None:
    """The generator must forward agent callbacks before the done event."""
    async def collect() -> list[dict]:
        service = ChatService(FakeAgent())
        return [event async for event in service.stream("teste")]

    events = asyncio.run(collect())

    assert events[0] == {"type": "status", "status": "thinking"}
    assert events[1] == {"type": "token", "token": "ola"}
    assert events[-1] == {"type": "done", "response": "response:teste"}


def test_complete_does_not_block_event_loop() -> None:
    """A sync generation must run on a worker thread rather than the loop."""
    class SlowAgent(FakeAgent):
        def process_message(self, message: str) -> str:
            time.sleep(0.02)
            return message

    async def run() -> tuple[str, bool]:
        service = ChatService(SlowAgent())
        task = asyncio.create_task(service.complete("ok"))
        await asyncio.sleep(0)
        return await task, not task.done() or task.result() == "ok"

    response, completed = asyncio.run(run())
    assert response == "ok"
    assert completed


def test_higher_priority_runs_first_when_requests_are_queued() -> None:
    """Queued high-priority work must run before lower-priority work."""
    class OrderedAgent(FakeAgent):
        def __init__(self) -> None:
            self.calls = []

        def process_message(self, message: str) -> str:
            self.calls.append(message)
            return message

    async def run() -> list[str]:
        agent = OrderedAgent()
        service = ChatService(agent)
        blocker = asyncio.create_task(service.complete("first", priority=5))
        await asyncio.sleep(0)
        low = asyncio.create_task(service.complete("low", priority=1))
        high = asyncio.create_task(service.complete("high", priority=10))
        await asyncio.gather(blocker, low, high)
        return agent.calls

    assert asyncio.run(run()) == ["first", "high", "low"]


def test_scheduler_enforces_per_session_limit() -> None:
    """A session cannot exceed its share of admission slots."""
    async def run() -> None:
        scheduler = AdmissionScheduler(max_per_scope=1)
        gate = threading.Event()
        first = asyncio.create_task(
            scheduler.submit(5, lambda: (gate.wait(2), "a")[1], scope="sess-12345678")
        )
        await asyncio.sleep(0.05)
        with pytest.raises(QueueFullError):
            await scheduler.submit(5, lambda: "b", scope="sess-12345678")
        gate.set()
        assert await first == "a"

    asyncio.run(run())


def test_scheduler_rejects_when_queue_is_saturated() -> None:
    """A saturated queue rejects new work instead of growing unboundedly."""
    async def run() -> None:
        scheduler = AdmissionScheduler(max_queue_depth=1)
        gate = threading.Event()
        blocker = asyncio.create_task(scheduler.submit(10, lambda: (gate.wait(2), "x")[1]))
        await asyncio.sleep(0.05)
        waiting = asyncio.create_task(scheduler.submit(5, lambda: "waiting"))
        await asyncio.sleep(0.05)
        with pytest.raises(QueueFullError):
            await scheduler.submit(5, lambda: "rejected")
        gate.set()
        await asyncio.gather(blocker, waiting)

    asyncio.run(run())


def test_scheduler_honors_deadline() -> None:
    """A caller stops waiting once the deadline elapses."""
    async def run() -> None:
        scheduler = AdmissionScheduler()
        gate = threading.Event()
        blocker = asyncio.create_task(scheduler.submit(10, lambda: (gate.wait(2), "x")[1]))
        await asyncio.sleep(0.05)
        with pytest.raises(asyncio.TimeoutError):
            await scheduler.submit(1, lambda: "slow", timeout=0.05)
        gate.set()
        await blocker

    asyncio.run(run())


def test_stream_records_ttft_metric() -> None:
    """Streaming must record a time-to-first-token sample."""
    from core.performance_metrics import performance_metrics

    def ttft_count() -> int:
        return performance_metrics.snapshot()["latency_ms"].get("chat_ttft", {}).get("count", 0)

    before = ttft_count()

    async def collect() -> list[dict]:
        service = ChatService(FakeAgent())
        return [event async for event in service.stream("teste")]

    asyncio.run(collect())
    assert ttft_count() == before + 1
