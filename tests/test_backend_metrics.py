"""Tests for metrics-driven backend routing signals."""

import threading

from core.backend_metrics import BackendMetrics
from llm.llm_router import LLMConfig, LLMRouter


def _router_with_backends(*backends: str) -> LLMRouter:
    """Build a router with isolated state so no network probing happens."""
    router = LLMRouter.__new__(LLMRouter)
    router.backends = {
        name: LLMConfig(backend=name, model="m", api_key="", api_url="", priority=10, available=True)
        for name in backends
    }
    router._lock = threading.Lock()
    router._backend_latency_ms = {}
    router._backend_failures = {}
    router._rate_limit_cooldown = {}
    router._rate_limit_counts = {}
    return router


def test_lower_ttft_scores_higher() -> None:
    """A backend answering sooner must receive a better adjustment."""
    metrics = BackendMetrics()
    metrics.record_ttft("fast", 80.0)
    metrics.record_ttft("slow", 3_500.0)

    assert metrics.score_adjustment("fast") > metrics.score_adjustment("slow")


def test_failures_lower_adjustment() -> None:
    """Repeated failures must penalize a backend."""
    metrics = BackendMetrics()
    for _ in range(4):
        metrics.record_result("bad", success=False)

    assert metrics.score_adjustment("bad") < metrics.score_adjustment("good")


def test_throughput_rewards_faster_decoding() -> None:
    """Higher tokens-per-second must be preferred."""
    metrics = BackendMetrics()
    metrics.record_throughput("quick", tokens=100, elapsed_ms=1_000)
    metrics.record_throughput("slow", tokens=10, elapsed_ms=1_000)

    assert metrics.score_adjustment("quick") > metrics.score_adjustment("slow")


def test_quality_is_scored_per_task() -> None:
    """Per-task quality must differentiate backends for that task only."""
    metrics = BackendMetrics()
    metrics.record_quality("specialist", "coding", 0.95)
    metrics.record_quality("generalist", "coding", 0.1)

    assert metrics.score_adjustment("specialist", "coding") > metrics.score_adjustment("generalist", "coding")


def test_queue_and_in_flight_penalize_load() -> None:
    """Saturated queue or in-flight load must reduce the adjustment."""
    metrics = BackendMetrics()
    metrics.set_queue_depth("busy", 40)
    metrics.begin_call("busy")
    metrics.begin_call("busy")

    assert metrics.score_adjustment("busy") <= -3.0
    assert metrics.score_adjustment("idle") == 0.0


def test_adjustment_is_bounded() -> None:
    """Adjustments must stay within the documented [-6, 4] window."""
    metrics = BackendMetrics()
    metrics.record_ttft("x", 1.0)
    metrics.record_throughput("x", tokens=1_000, elapsed_ms=1_000)
    metrics.record_quality("x", "general", 1.0)

    assert -6.0 <= metrics.score_adjustment("x") <= 4.0


def test_router_prefers_backend_with_better_metrics(monkeypatch) -> None:
    """Equal-priority backends are separated by observed runtime quality."""
    metrics = BackendMetrics()
    metrics.record_ttft("alpha", 60.0)
    metrics.record_ttft("beta", 4_000.0)
    monkeypatch.setattr("llm.llm_router.backend_metrics", metrics)

    router = _router_with_backends("alpha", "beta")

    assert router.get_best_backend("general") == "alpha"


def test_snapshot_lists_observed_backends() -> None:
    """Operational snapshots must expose the recorded signal names."""
    metrics = BackendMetrics()
    metrics.record_ttft("alpha", 100.0)
    metrics.record_throughput("beta", tokens=50, elapsed_ms=1_000)

    snapshot = metrics.snapshot()

    assert snapshot["backends"] == ["alpha", "beta"]
    assert snapshot["ttft_ms"]["alpha"] == 100.0
