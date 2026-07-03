"""Observation and telemetry module using Langfuse."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

logger = logging.getLogger(__name__)


class Telemetry:
    """Production telemetry: tracing, metrics, health.

    Uses Langfuse when configured, falls back to local logging otherwise.
    """

    def __init__(self) -> None:
        self._langfuse = None
        self._enabled = os.getenv("MYTHOS_TELEMETRY", "false").lower() == "true"
        self._metrics: Dict[str, Any] = {}
        self._traces: list = []

    async def initialize(self) -> None:
        if not self._enabled:
            logger.info("Telemetry disabled")
            return
        try:
            from langfuse import Langfuse
            self._langfuse = Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY", ""),
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
            logger.info("Langfuse tracing initialized")
        except Exception as exc:
            logger.warning("Langfuse not available, using local logging: %s", exc)

    def trace(self, name: str, **tags: Any) -> "_TraceSpan":
        return _TraceSpan(self, name, tags)

    @contextmanager
    def span(self, name: str, **tags: Any) -> Iterator[None]:
        start = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start
            self._metrics[f"span.{name}"] = elapsed
            logger.debug("Span %s: %.2fs", name, elapsed)

    def record_metric(self, key: str, value: Any) -> None:
        self._metrics[key] = value

    def get_metrics(self) -> Dict[str, Any]:
        return dict(self._metrics)

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "telemetry": self._enabled,
            "metrics_count": len(self._metrics),
            "langfuse_connected": self._langfuse is not None,
        }

    def get_lag_ms(self) -> float:
        """Approximate event loop lag by measuring a no-op."""
        start = time.perf_counter()
        _ = [i for i in range(1000)]
        return (time.perf_counter() - start) * 1000


class _TraceSpan:
    def __init__(self, telemetry: Telemetry, name: str, tags: Dict[str, Any]) -> None:
        self._telemetry = telemetry
        self._name = name
        self._tags = tags
        self._start = time.time()

    def __enter__(self) -> "_TraceSpan":
        if self._telemetry._langfuse:
            self._trace = self._telemetry._langfuse.trace(name=self._name, **self._tags)
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed = time.time() - self._start
        self._telemetry.record_metric(f"trace.{self._name}", elapsed)
        logger.debug("Trace %s: %.2fs", self._name, elapsed)

    def span(self, name: str) -> "_SpanContext":
        return _SpanContext(self, name)


class _SpanContext:
    def __init__(self, parent: _TraceSpan, name: str) -> None:
        self._parent = parent
        self._name = name
        self._start = time.time()

    def __enter__(self) -> "_SpanContext":
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed = time.time() - self._start
        logger.debug("Span %s.%s: %.2fs", self._parent._name, self._name, elapsed)


telemetry = Telemetry()
