"""Regression benchmark scenarios and quality gates."""

import asyncio
import time

from core.benchmark_harness import BenchmarkHarness, QualityGate
from core.rag_pipeline import RAGPipeline, RAGResult
from core.safe_response_cache import session_response_cache
from web.chat_service import ChatService


class FakeAgent:
    """Minimal synchronous agent for benchmark scenarios."""

    on_token = None
    on_status = None

    def process_message(self, message: str) -> str:
        """Emit one token and return a deterministic response."""
        if self.on_token:
            self.on_token("ok")
        return f"echo:{message}"


class FakeReranker:
    """Deterministic reranker so the RAG scenario never touches the network."""

    top_k = 3

    def rerank(self, query: str, documents: list[str]):
        return [float(index) for index in range(len(documents))]


def _simple_operation() -> None:
    async def run() -> None:
        service = ChatService(FakeAgent())
        await service.complete("hello", scope="session-12345678")

    asyncio.run(run())


def _concurrency_operation() -> None:
    async def run() -> None:
        service = ChatService(FakeAgent())
        await asyncio.gather(*(service.complete(f"m{i}", scope="session-12345678") for i in range(5)))

    asyncio.run(run())


def _cache_operation() -> None:
    session_response_cache.put("bench-scope", "qual e a capital do brasil", "Brasilia")
    assert session_response_cache.get("bench-scope", "qual e a capital do brasil") == "Brasilia"


def test_harness_records_latency_percentiles() -> None:
    """The harness must report a coherent latency distribution."""
    result = BenchmarkHarness().run("noop", lambda: None, iterations=20, warmup=2)

    assert result.iterations == 20
    assert result.p50_ms >= 0
    assert result.p95_ms >= result.p50_ms
    assert result.max_ms >= result.p95_ms
    assert result.errors == 0
    assert result.throughput_per_second > 0


def test_gate_passes_within_tolerance() -> None:
    """A generous tolerance must not flag a harmless run."""
    baseline = BenchmarkHarness()
    baseline.run("s", lambda: time.sleep(0.002), iterations=5)
    current = BenchmarkHarness()
    current.run("s", lambda: time.sleep(0.002), iterations=5)

    assert current.passed(baseline, QualityGate(metric="p95_ms", max_regression_ratio=10.0))


def test_gate_fails_on_latency_regression() -> None:
    """A slower p95 must fail the gate."""
    baseline = BenchmarkHarness()
    baseline.run("s", lambda: time.sleep(0.002), iterations=5)
    current = BenchmarkHarness()
    current.run("s", lambda: time.sleep(0.02), iterations=5)

    assert current.passed(baseline, QualityGate(metric="p95_ms", max_regression_ratio=2.0)) is False


def test_gate_fails_on_throughput_drop() -> None:
    """A throughput drop must fail the gate even though latency is not compared."""
    baseline = BenchmarkHarness()
    baseline.run("s", lambda: time.sleep(0.001), iterations=20)
    current = BenchmarkHarness()
    current.run("s", lambda: time.sleep(0.01), iterations=20)

    assert current.passed(baseline, QualityGate(metric="throughput_per_second", max_regression_ratio=1.5)) is False


def test_core_scenarios_run_without_errors(monkeypatch) -> None:
    """Simple, concurrency, cache, and RAG scenarios must all succeed."""
    monkeypatch.setattr("core.rag_pipeline.reranker", FakeReranker())
    pipeline = RAGPipeline()
    results = [
        RAGResult(content="a", score=0.9),
        RAGResult(content="bb", score=0.5),
        RAGResult(content="ccc", score=0.3),
    ]

    harness = BenchmarkHarness()
    harness.run("simple", _simple_operation, iterations=3, warmup=1)
    harness.run("concurrency", _concurrency_operation, iterations=3, warmup=1)
    harness.run("cache", _cache_operation, iterations=5, warmup=1)
    harness.run("rag", lambda: pipeline._apply_reranker("qual", results), iterations=5, warmup=1)

    assert [result["name"] for result in harness.results()] == ["simple", "concurrency", "cache", "rag"]
    assert all(result["errors"] == 0 for result in harness.results())
