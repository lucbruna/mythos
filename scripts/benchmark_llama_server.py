"""Benchmark the MYTHOS inference runtime and gateway, reporting p50/p95.

Runtime discovery for the model scenario:

1. an external ``llama-server`` (``LLAMA_SERVER_URL``, default ``:8080/v1``) when
   it answers ``/v1/models``;
2. otherwise the in-process llama-cpp engine with the smallest local GGUF, and
   only when ``--model`` is passed (loading a multi-GB model is intentionally
   opt-in).

Scenarios that need a runtime are reported as ``skipped`` with a reason rather
than fabricating numbers. Gateway, cache, and RAG scenarios have no server
dependency and are always measured.

Usage:
    python scripts/benchmark_llama_server.py
    python scripts/benchmark_llama_server.py --model --iterations 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from core import config
from core.backend_metrics import backend_metrics
from core.benchmark_harness import BenchmarkHarness
from core.rag_pipeline import RAGPipeline, RAGResult
from core.safe_response_cache import session_response_cache
from llm.llm_router import LLMRouter
from web.chat_service import ChatService


def _percentile(values: list[float], value: int) -> float:
    """Return a nearest-rank percentile, or 0.0 for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil((value / 100) * len(ordered)) - 1)
    return round(ordered[index], 2)


def _stream_metrics(factory, iterations: int) -> dict:
    """Measure TTFT and decode throughput for a streaming chunk factory."""
    ttft_ms: list[float] = []
    tokens_per_s: list[float] = []
    errors = 0
    for _ in range(max(1, iterations)):
        started = time.perf_counter()
        first_at: float | None = None
        tokens = 0
        try:
            for _chunk in factory():
                if first_at is None:
                    first_at = time.perf_counter()
                tokens += 1
        except Exception:
            errors += 1
            continue
        if first_at is not None and tokens:
            ttft_ms.append((first_at - started) * 1_000)
            tokens_per_s.append(tokens / max(1e-9, time.perf_counter() - first_at))
    return {
        "samples": len(ttft_ms),
        "errors": errors,
        "ttft_ms": {"p50": _percentile(ttft_ms, 50), "p95": _percentile(ttft_ms, 95)},
        "tokens_per_s": {"p50": _percentile(tokens_per_s, 50), "p95": _percentile(tokens_per_s, 95)},
    }


def llama_server_url() -> str:
    """Return the configured llama-server OpenAI-compatible base URL."""
    return os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def llama_server_available() -> tuple[bool, str]:
    """Probe llama-server and return its availability with a reason."""
    url = llama_server_url()
    try:
        response = httpx.get(f"{url}/models", timeout=3.0)
    except httpx.HTTPError as exc:
        return False, f"{url} inacessivel ({type(exc).__name__})"
    if response.status_code != 200:
        return False, f"{url} respondeu HTTP {response.status_code}"
    return True, url


def smallest_gguf() -> Path | None:
    """Return the smallest local GGUF so the opt-in model run stays affordable."""
    models = sorted(Path(config.MODELS_DIR).glob("*.gguf"), key=lambda path: path.stat().st_size)
    return models[0] if models else None


class _StubAgent:
    """Dispatch-cost stub: isolates gateway overhead from model latency."""

    on_token = None
    on_status = None

    def process_message(self, message: str) -> str:
        if self.on_token:
            self.on_token("ok")
        return f"stub:{message}"


def _gateway_operation() -> None:
    async def run() -> None:
        service = ChatService(_StubAgent())
        await service.complete("benchmark", scope="bench-scope-0001")

    asyncio.run(run())


def _cache_operation() -> None:
    session_response_cache.put("bench-scope", "qual e a capital do brasil", "Brasilia")
    session_response_cache.get("bench-scope", "qual e a capital do brasil")


def _measure_gateway(harness: BenchmarkHarness, iterations: int, rerank_local: bool = False) -> None:
    """Measure the server-independent paths that run on every request."""
    harness.run("gateway.admission", _gateway_operation, iterations=iterations)
    harness.run("gateway.cache", _cache_operation, iterations=max(iterations, 10))

    if rerank_local:
        # Opt-in: the in-process cross-encoder is heavy, so it is measured only
        # when explicitly requested instead of silently running in ``auto``.
        config.RAG_RERANK_BACKEND = "local"
    pipeline = RAGPipeline()
    results = [RAGResult(content=f"chunk {index}", score=0.9 - index * 0.1) for index in range(6)]
    name = "rag.rerank.local" if rerank_local else "rag.rerank.tei"
    harness.run(name, lambda: pipeline._apply_reranker("capital do brasil", results), iterations=max(iterations, 5))


def _print_table(harness: BenchmarkHarness) -> None:
    print(f"\n{'cenario':<22}{'p50_ms':>10}{'p95_ms':>10}{'max_ms':>10}{'thr/s':>10}{'err':>6}")
    print("-" * 68)
    for result in harness.results():
        print(
            f"{result['name']:<22}{result['p50_ms']:>10.3f}{result['p95_ms']:>10.3f}"
            f"{result['max_ms']:>10.3f}{result['throughput_per_second']:>10.1f}{result['errors']:>6}"
        )


def main() -> None:
    """Detect the runtime, run the scenarios, and print the report."""
    parser = argparse.ArgumentParser(description="MYTHOS llama-server / gateway benchmark")
    parser.add_argument("--iterations", type=int, default=8, help="measured iterations per scenario")
    parser.add_argument("--model", action="store_true", help="also benchmark in-process llama-cpp (loads a GGUF)")
    parser.add_argument("--rerank-local", action="store_true", help="measure the heavy in-process cross-encoder reranker")
    parser.add_argument("--json-out", default="", help="optional path to write the report as JSON")
    args = parser.parse_args()

    report: dict = {"runtime": {}, "scenarios": [], "stream": {}}

    available, detail = llama_server_available()
    report["runtime"]["llama_server"] = {"available": available, "detail": detail}
    if available:
        router = LLMRouter()
        messages = [{"role": "user", "content": "Responda apenas: ok"}]
        report["stream"]["llama_server"] = _stream_metrics(
            lambda: router.chat_stream(messages, backend="llama_server", task_type="quick", max_tokens=16),
            args.iterations,
        )
    else:
        report["stream"]["llama_server"] = {"skipped": detail}

    model = smallest_gguf()
    if args.model and available:
        report["stream"]["in_process"] = {"skipped": "llama-server ativo tem prioridade"}
    elif args.model and model is not None:
        from llama_cpp import Llama

        print(f"Carregando modelo local: {model.name}")
        instance = Llama(model_path=str(model), n_ctx=2048, n_threads=config.MODEL_THREADS, n_gpu_layers=0, verbose=False)
        messages = [{"role": "user", "content": "Responda apenas: ok"}]
        report["stream"]["in_process"] = _stream_metrics(
            lambda: (
                delta
                for chunk in instance.create_chat_completion(messages=messages, max_tokens=16, stream=True)
                if (delta := chunk["choices"][0].get("delta", {}).get("content", ""))
            ),
            args.iterations,
        )
    elif args.model:
        report["stream"]["in_process"] = {"skipped": f"nenhum GGUF em {config.MODELS_DIR}"}
    else:
        report["stream"]["in_process"] = {"skipped": "use --model para medir inferencia local"}

    harness = BenchmarkHarness()
    _measure_gateway(harness, args.iterations, rerank_local=args.rerank_local)
    report["scenarios"] = harness.results()
    report["backend_metrics"] = backend_metrics.snapshot()

    _print_table(harness)
    print("\nStreaming (p50/p95):")
    for name, metrics in report["stream"].items():
        if "ttft_ms" in metrics:
            print(
                f"  {name:<14} TTFT {metrics['ttft_ms']['p50']:.1f}/{metrics['ttft_ms']['p95']:.1f} ms"
                f"  |  {metrics['tokens_per_s']['p50']:.1f}/{metrics['tokens_per_s']['p95']:.1f} tok/s"
                f"  (n={metrics['samples']}, err={metrics['errors']})"
            )
        else:
            print(f"  {name:<14} skipped: {metrics.get('skipped')}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nJSON escrito em {args.json_out}")


if __name__ == "__main__":
    main()
