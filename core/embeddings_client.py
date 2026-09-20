"""Dedicated embeddings client for a Text Embeddings Inference (TEI) server.

The client only depends on ``httpx`` and is designed to fail fast: when the
remote service is unreachable it returns ``None`` so the RAG pipeline can fall
back to its in-process encoder instead of blocking a request.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import httpx

from core import config
from core.performance_metrics import performance_metrics

logger = logging.getLogger(__name__)


class EmbeddingsClient:
    """Batch embeddings calls against a TEI/OpenAI-compatible ``/embed`` endpoint."""

    def __init__(
        self,
        url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.url = (url or getattr(config, "EMBEDDINGS_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.model = model or getattr(config, "EMBEDDINGS_MODEL", "intfloat/multilingual-e5-small")
        self.timeout = float(timeout or getattr(config, "EMBEDDINGS_TIMEOUT", 2.0))
        self.batch_size = max(1, int(batch_size or getattr(config, "EMBEDDINGS_BATCH_SIZE", 32)))
        self._cooldown_seconds = float(getattr(config, "EMBEDDINGS_COOLDOWN", 30.0))
        self._unavailable_until = 0.0
        self._available: Optional[bool] = None

    def is_enabled(self) -> bool:
        """Return whether the remote backend is selected by configuration."""
        return getattr(config, "EMBEDDINGS_BACKEND", "auto") in ("auto", "tei", "remote")

    @property
    def available(self) -> Optional[bool]:
        """Last observed reachability, or ``None`` before the first call."""
        return self._available

    def embed(self, texts: list[str]) -> Optional[list[list[float]]]:
        """Return one vector per text, or ``None`` when the service is unusable.

        Args:
            texts: Documents or queries to embed. Empty input yields an empty list.

        Returns:
            A list of embedding vectors in the same order as ``texts``, or
            ``None`` when the remote service failed and a fallback is required.
        """
        if not texts:
            return []
        if not self.is_enabled():
            return None
        if time.monotonic() < self._unavailable_until:
            # Circuit open: skip the network instead of paying the connect
            # timeout on every request while the server is down.
            performance_metrics.increment("embeddings_remote_skipped_total")
            return None

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                response = httpx.post(
                    f"{self.url}/embed",
                    json={"inputs": batch, "model": self.model},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, list) or len(payload) != len(batch):
                    raise ValueError("unexpected embeddings payload shape")
                vectors.extend([[float(value) for value in row] for row in payload])
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            self._available = False
            self._unavailable_until = time.monotonic() + self._cooldown_seconds
            performance_metrics.increment("embeddings_remote_failures_total")
            logger.warning("TEI embeddings indisponivel (%s); usando fallback local", exc)
            return None

        self._available = True
        self._unavailable_until = 0.0
        performance_metrics.increment("embeddings_remote_calls_total")
        performance_metrics.increment("embeddings_vectors_total", len(vectors))
        return vectors

    def embed_query(self, query: str) -> Optional[list[float]]:
        """Return the embedding of a single query, or ``None`` on failure."""
        vectors = self.embed([query])
        return vectors[0] if vectors else None

    def health(self) -> dict:
        """Probe the remote service for operational status endpoints."""
        try:
            response = httpx.get(f"{self.url}/health", timeout=self.timeout)
            reachable = response.status_code == 200
        except httpx.HTTPError:
            reachable = False
        return {"available": reachable, "enabled": self.is_enabled(), "url": self.url, "model": self.model}


embeddings_client = EmbeddingsClient()
