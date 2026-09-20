"""Deterministic benchmark harness with quality gates for regression testing.

The harness runs named scenarios, records p50/p95/max latency and throughput,
and compares results against a baseline so a deployment can be gated on real
regressions instead of intuition. It has no network or GPU dependency: scenarios
are plain callables, which keeps results reproducible in CI.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class ScenarioResult:
    """Aggregated timings for one benchmark scenario."""

    name: str
    iterations: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    throughput_per_second: float
    errors: int = 0

    def to_dict(self) -> dict:
        """Return a JSON-serializable view of the result."""
        return {
            "name": self.name,
            "iterations": self.iterations,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "throughput_per_second": self.throughput_per_second,
            "errors": self.errors,
        }


@dataclass
class QualityGate:
    """Fail a run when a metric regresses beyond ``max_regression_ratio``.

    For latency metrics a higher value is worse; for ``throughput_per_second``
    the comparison is inverted so a throughput drop still fails the gate.
    """

    metric: str = "p95_ms"
    max_regression_ratio: float = 1.25

    _INVERTED = ("throughput_per_second",)

    def evaluate(self, baseline: ScenarioResult, current: ScenarioResult) -> dict:
        """Return the gate verdict comparing ``current`` against ``baseline``."""
        reference = getattr(baseline, self.metric)
        observed = getattr(current, self.metric)
        if reference <= 0:
            ratio: Optional[float] = None
            passed = True
        elif self.metric in self._INVERTED:
            ratio = reference / observed if observed > 0 else math.inf
            passed = ratio <= self.max_regression_ratio
        else:
            ratio = observed / reference
            passed = ratio <= self.max_regression_ratio

        return {
            "metric": self.metric,
            "baseline": reference,
            "current": observed,
            "ratio": None if ratio is None else round(ratio, 3),
            "max_regression_ratio": self.max_regression_ratio,
            "passed": passed,
        }


class BenchmarkHarness:
    """Run named scenarios and retain their results for gating."""

    def __init__(self) -> None:
        self._results: dict[str, ScenarioResult] = {}

    def run(
        self,
        name: str,
        operation: Callable[[], object],
        iterations: int = 10,
        warmup: int = 1,
    ) -> ScenarioResult:
        """Execute ``operation`` repeatedly and record its latency distribution.

        Args:
            name: Scenario identifier used to store and compare the result.
            operation: Zero-argument callable exercising the path under test.
            iterations: Number of measured executions.
            warmup: Unmeasured executions to prime caches and lazy imports.

        Returns:
            The aggregated :class:`ScenarioResult` for this scenario.
        """
        for _ in range(max(0, warmup)):
            try:
                operation()
            except Exception:
                # Warmup failures are expected to surface in the measured loop.
                pass

        durations_ms: list[float] = []
        errors = 0
        started = time.perf_counter()
        for _ in range(max(1, iterations)):
            step = time.perf_counter()
            try:
                operation()
            except Exception:
                errors += 1
            durations_ms.append((time.perf_counter() - step) * 1_000)
        elapsed = max(1e-9, time.perf_counter() - started)

        ordered = sorted(durations_ms)
        p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
        result = ScenarioResult(
            name=name,
            iterations=len(ordered),
            p50_ms=round(statistics.median(ordered), 3),
            p95_ms=round(ordered[p95_index], 3),
            max_ms=round(ordered[-1], 3),
            throughput_per_second=round(len(ordered) / elapsed, 1),
            errors=errors,
        )
        self._results[name] = result
        return result

    def baseline(self, name: str) -> Optional[ScenarioResult]:
        """Return the stored result for a scenario, if it has been run."""
        return self._results.get(name)

    def compare(self, baseline: "BenchmarkHarness", gate: QualityGate) -> list[dict]:
        """Evaluate ``gate`` for every scenario present in both harnesses."""
        verdicts = []
        for name, current in self._results.items():
            reference = baseline.baseline(name)
            if reference is None:
                continue
            verdict = gate.evaluate(reference, current)
            verdict["name"] = name
            verdicts.append(verdict)
        return verdicts

    def results(self) -> list[dict]:
        """Return all stored results as serializable dictionaries."""
        return [result.to_dict() for result in self._results.values()]

    def passed(self, baseline: "BenchmarkHarness", gate: QualityGate) -> bool:
        """Return whether every comparable scenario satisfies the gate."""
        verdicts = self.compare(baseline, gate)
        return all(verdict["passed"] for verdict in verdicts)
