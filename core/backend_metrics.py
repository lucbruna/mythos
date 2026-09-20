"""Runtime backend signals for metrics-driven routing.

Collects bounded, thread-safe observations of what each inference backend is
actually doing — time to first token, decode throughput, outcome, quality per
task, in-flight load, queue depth, and VRAM pressure — and turns them into a
single score adjustment used to rank backends.
"""

from __future__ import annotations

import threading
from collections import deque
from statistics import median
from typing import Deque, Dict, Optional, Tuple


class BackendMetrics:
    """Bounded, thread-safe per-backend performance and quality signals."""

    def __init__(self, max_samples: int = 200) -> None:
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self._ttft_ms: Dict[str, Deque[float]] = {}
        self._tokens_per_second: Dict[str, Deque[float]] = {}
        self._quality: Dict[Tuple[str, str], Deque[float]] = {}
        self._latency_ms: Dict[str, Deque[float]] = {}
        self._failures: Dict[str, int] = {}
        self._in_flight: Dict[str, int] = {}
        self._queue_depth: Dict[str, int] = {}
        self._vram: Dict[str, Dict[str, float]] = {}

    # ── Recording ──────────────────────────────────────────────

    def _append(self, bucket: Dict, key, value: float) -> None:
        samples = bucket.setdefault(key, deque(maxlen=self._max_samples))
        samples.append(float(value))

    def record_ttft(self, backend: str, milliseconds: float) -> None:
        """Record time to first token for a streaming call."""
        with self._lock:
            self._append(self._ttft_ms, backend, max(0.0, milliseconds))

    def record_latency(self, backend: str, milliseconds: float) -> None:
        """Record the wall-clock latency of a completed (non-streaming) call."""
        with self._lock:
            self._append(self._latency_ms, backend, max(0.0, milliseconds))

    def record_throughput(self, backend: str, tokens: int, elapsed_ms: float) -> None:
        """Record decode throughput (tokens per second) for a completed call."""
        if tokens <= 0 or elapsed_ms <= 0:
            return
        with self._lock:
            self._append(self._tokens_per_second, backend, tokens / (elapsed_ms / 1_000))

    def record_quality(self, backend: str, task_type: str, score: float) -> None:
        """Record a normalized (0..1) quality score for a backend and task."""
        clamped = min(1.0, max(0.0, float(score)))
        with self._lock:
            self._append(self._quality, (backend, task_type or "general"), clamped)

    def record_result(self, backend: str, success: bool) -> None:
        """Track consecutive failures so an unhealthy backend loses priority."""
        with self._lock:
            if success:
                self._failures[backend] = 0
            else:
                self._failures[backend] = min(10, self._failures.get(backend, 0) + 1)

    def begin_call(self, backend: str) -> None:
        """Mark one in-flight call so load balancing can prefer idle backends."""
        with self._lock:
            self._in_flight[backend] = self._in_flight.get(backend, 0) + 1

    def end_call(self, backend: str) -> None:
        """Mark one in-flight call as complete."""
        with self._lock:
            self._in_flight[backend] = max(0, self._in_flight.get(backend, 1) - 1)

    def set_queue_depth(self, backend: str, depth: int) -> None:
        """Publish the current admission queue depth for a backend."""
        with self._lock:
            self._queue_depth[backend] = max(0, int(depth))

    def set_vram(self, backend: str, used_mb: float, total_mb: float) -> None:
        """Publish VRAM usage so heavily saturated backends are penalized."""
        if total_mb <= 0:
            return
        with self._lock:
            self._vram[backend] = {"used_mb": float(used_mb), "total_mb": float(total_mb)}

    # ── Reading ────────────────────────────────────────────────

    @staticmethod
    def _median(samples: Optional[Deque[float]]) -> Optional[float]:
        if not samples:
            return None
        return median(samples)

    def score_adjustment(self, backend: str, task_type: str = "general") -> float:
        """Return a bounded bonus/penalty (higher is better) for a backend.

        The adjustment combines latency, throughput, per-task quality, in-flight
        load, queue depth, and VRAM pressure. It is clamped to ``[-6, 4]`` so it
        refines selection without overriding configured capability priorities.
        """
        with self._lock:
            adjustment = 0.0

            ttft = self._median(self._ttft_ms.get(backend))
            if ttft is not None:
                adjustment += max(-3.0, min(3.0, (750 - ttft) / 500))

            tps = self._median(self._tokens_per_second.get(backend))
            if tps is not None:
                adjustment += max(-2.0, min(2.0, (tps - 20) / 40))

            quality = self._median(self._quality.get((backend, task_type or "general")))
            if quality is None:
                quality = self._median(self._quality.get((backend, "general")))
            if quality is not None:
                adjustment += (quality - 0.5) * 4

            adjustment -= min(3.0, self._queue_depth.get(backend, 0) / 8)
            adjustment -= min(2.0, self._in_flight.get(backend, 0) / 4)
            adjustment -= min(2.0, self._failures.get(backend, 0) * 0.5)

            vram = self._vram.get(backend)
            if vram and vram["total_mb"] > 0:
                pressure = vram["used_mb"] / vram["total_mb"]
                if pressure > 0.9:
                    adjustment -= 1.5

            return round(max(-6.0, min(4.0, adjustment)), 3)

    def snapshot(self) -> dict:
        """Return a bounded operational view of all recorded signals."""
        with self._lock:
            return {
                "backends": sorted(
                    set(self._ttft_ms) | set(self._tokens_per_second)
                    | set(self._latency_ms) | set(self._failures)
                    | set(self._queue_depth) | set(self._in_flight)
                ),
                "ttft_ms": {name: self._median(samples) for name, samples in self._ttft_ms.items()},
                "tokens_per_second": {
                    name: self._median(samples) for name, samples in self._tokens_per_second.items()
                },
                "failures": dict(self._failures),
                "in_flight": dict(self._in_flight),
                "queue_depth": dict(self._queue_depth),
                "vram": dict(self._vram),
            }


backend_metrics = BackendMetrics()
