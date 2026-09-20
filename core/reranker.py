"""Multilingual reranker for the RAG pipeline.

Backends:

* ``auto`` / ``tei`` / ``remote`` — a TEI ``/rerank`` endpoint (no local
  download, fails fast). ``auto`` never falls back to the in-process model
  because loading it on the request path costs seconds per query on CPU.
* ``local`` — an explicitly opt-in in-process cross-encoder.
* ``off`` — reranking disabled.

Scoring is applied only to the top-k candidates to keep latency bounded; when
no backend is usable the caller keeps its lexical/heuristic ranking.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

import httpx

from core import config
from core.performance_metrics import performance_metrics

logger = logging.getLogger(__name__)


class Reranker:
    """Re-rank candidate documents by query relevance."""

    def __init__(
        self,
        url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self.url = (url or getattr(config, "RAG_RERANK_URL", "http://127.0.0.1:8081")).rstrip("/")
        self.model = model or getattr(config, "RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
        self.timeout = float(timeout or getattr(config, "RAG_RERANK_TIMEOUT", 2.0))
        self.top_k = max(1, int(top_k or getattr(config, "RAG_RERANK_TOP_K", 10)))
        self._encoder = None
        self._encoder_failed = False
        self._cooldown_seconds = float(getattr(config, "RAG_RERANK_COOLDOWN", 30.0))
        self._unavailable_until = 0.0

    def is_enabled(self) -> bool:
        """Return whether reranking is enabled by configuration."""
        if not getattr(config, "RAG_RERANK_ENABLED", True):
            return False
        return getattr(config, "RAG_RERANK_BACKEND", "auto") != "off"

    def rerank(self, query: str, documents: Sequence[str]) -> Optional[list[float]]:
        """Return one relevance score per document, or ``None`` when unavailable.

        Args:
            query: User query used as the ranking anchor.
            documents: Candidate texts, already truncated to the top-k window.

        Returns:
            Scores aligned with ``documents``, or ``None`` to signal that the
            caller must keep its own ranking.
        """
        if not query or not documents or not self.is_enabled():
            return None
        if time.monotonic() < self._unavailable_until:
            # Circuit open: skip the network entirely instead of paying the
            # connect timeout on every request while the server is down.
            performance_metrics.increment("rag_rerank_skipped_total")
            return None

        backend = getattr(config, "RAG_RERANK_BACKEND", "auto")
        if backend in ("auto", "tei", "remote"):
            scores = self._rerank_tei(query, list(documents))
            if scores is not None:
                return scores
            # ``auto`` never loads a multi-GB cross-encoder on the request path:
            # the local backend stays an explicit opt-in (``RAG_RERANK_BACKEND=local``).
            return None
        if backend == "local":
            return self._rerank_local(query, list(documents))
        return None

    def _rerank_tei(self, query: str, documents: list[str]) -> Optional[list[float]]:
        """Score documents through a TEI ``/rerank`` endpoint."""
        try:
            response = httpx.post(
                f"{self.url}/rerank",
                json={"query": query, "texts": documents, "raw_scores": False, "truncate": True},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            by_index = {int(item["index"]): float(item["score"]) for item in payload}
            if len(by_index) != len(documents):
                raise ValueError("rerank returned an unexpected number of scores")
            scores = [by_index[index] for index in range(len(documents))]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            performance_metrics.increment("rag_rerank_remote_failures_total")
            self._unavailable_until = time.monotonic() + self._cooldown_seconds
            logger.debug("TEI reranker indisponivel (%s)", exc)
            return None

        self._unavailable_until = 0.0
        performance_metrics.increment("rag_rerank_remote_calls_total")
        return scores

    def _rerank_local(self, query: str, documents: list[str]) -> Optional[list[float]]:
        """Score documents with a lazily loaded in-process cross-encoder."""
        if self._encoder_failed:
            return None
        if self._encoder is None:
            try:
                from sentence_transformers import CrossEncoder
                self._encoder = CrossEncoder(
                    self.model,
                    max_length=getattr(config, "RAG_RERANK_MAX_LENGTH", 512),
                )
            except Exception as exc:
                self._encoder_failed = True
                performance_metrics.increment("rag_rerank_local_failures_total")
                logger.warning("Reranker local indisponivel (%s); usando ranking heuristico", exc)
                return None

        try:
            pairs = [(query, document) for document in documents]
            return [float(score) for score in self._encoder.predict(pairs)]
        except Exception as exc:
            self._encoder_failed = True
            performance_metrics.increment("rag_rerank_local_failures_total")
            logger.warning("Falha ao executar o reranker local (%s)", exc)
            return None


reranker = Reranker()
