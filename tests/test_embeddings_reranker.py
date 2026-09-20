"""Tests for the dedicated embeddings server client and multilingual reranker."""

import httpx
import pytest

from core import config
from core.embeddings_client import EmbeddingsClient
from core.rag_pipeline import RAGPipeline, RAGResult
from core.reranker import Reranker


class _FakeResponse:
    """Minimal httpx response stub."""

    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)

    def json(self) -> object:
        return self._payload


def test_embeddings_client_batches_requests(monkeypatch) -> None:
    """Large inputs are split into bounded batches and parsed in order."""
    calls: list[list[str]] = []

    def fake_post(url, json, timeout):  # noqa: A002 - mirrors httpx signature
        calls.append(list(json["inputs"]))
        return _FakeResponse([[float(len(text))] * 2 for text in json["inputs"]])

    monkeypatch.setattr("core.embeddings_client.httpx.post", fake_post)
    monkeypatch.setattr(config, "EMBEDDINGS_BACKEND", "auto")

    client = EmbeddingsClient(url="http://tei:8080", batch_size=2)
    vectors = client.embed(["a", "bb", "ccc"])

    assert [len(batch) for batch in calls] == [2, 1]
    assert vectors is not None and len(vectors) == 3
    assert client.available is True


def test_embeddings_client_returns_none_on_transport_error(monkeypatch) -> None:
    """An unreachable server must not raise, only signal a fallback."""
    def fake_post(url, json, timeout):  # noqa: A002
        raise httpx.ConnectError("boom")

    monkeypatch.setattr("core.embeddings_client.httpx.post", fake_post)
    monkeypatch.setattr(config, "EMBEDDINGS_BACKEND", "auto")

    client = EmbeddingsClient(url="http://tei:8080")
    assert client.embed(["text"]) is None
    assert client.available is False


def test_embeddings_client_respects_disabled_backend(monkeypatch) -> None:
    """``EMBEDDINGS_BACKEND=off`` disables the remote call entirely."""
    monkeypatch.setattr(config, "EMBEDDINGS_BACKEND", "off")
    monkeypatch.setattr(
        "core.embeddings_client.httpx.post",
        lambda *args, **kwargs: pytest.fail("remote call must not happen"),
    )

    assert EmbeddingsClient().embed(["text"]) is None


def test_reranker_tei_returns_scores_in_document_order(monkeypatch) -> None:
    """TEI returns indexed scores that must be re-aligned with the input order."""
    monkeypatch.setattr(config, "RAG_RERANK_ENABLED", True)
    monkeypatch.setattr(config, "RAG_RERANK_BACKEND", "tei")
    monkeypatch.setattr(
        "core.reranker.httpx.post",
        lambda url, json, timeout: _FakeResponse([  # noqa: A002
            {"index": 1, "score": 0.9},
            {"index": 0, "score": 0.1},
        ]),
    )

    assert Reranker().rerank("consulta", ["doc a", "doc b"]) == [0.1, 0.9]


def test_reranker_falls_back_when_tei_unavailable(monkeypatch) -> None:
    """An unavailable TEI endpoint must return ``None`` instead of raising."""
    def fake_post(url, json, timeout):  # noqa: A002
        raise httpx.ConnectError("down")

    monkeypatch.setattr(config, "RAG_RERANK_ENABLED", True)
    monkeypatch.setattr(config, "RAG_RERANK_BACKEND", "tei")
    monkeypatch.setattr("core.reranker.httpx.post", fake_post)

    assert Reranker().rerank("consulta", ["doc a"]) is None


def test_embeddings_client_circuit_opens_after_failure(monkeypatch) -> None:
    """A failed remote call must stop paying the connect timeout afterwards."""
    calls = {"count": 0}

    def fake_post(url, json, timeout):  # noqa: A002
        calls["count"] += 1
        raise httpx.ConnectError("down")

    monkeypatch.setattr("core.embeddings_client.httpx.post", fake_post)
    monkeypatch.setattr(config, "EMBEDDINGS_BACKEND", "auto")

    client = EmbeddingsClient(url="http://tei:8080")
    assert client.embed(["a"]) is None
    assert client.embed(["b"]) is None
    assert calls["count"] == 1


def test_reranker_circuit_opens_after_failure(monkeypatch) -> None:
    """A down reranker must be skipped instead of retried on every query."""
    calls = {"count": 0}

    def fake_post(url, json, timeout):  # noqa: A002
        calls["count"] += 1
        raise httpx.ConnectError("down")

    monkeypatch.setattr(config, "RAG_RERANK_ENABLED", True)
    monkeypatch.setattr(config, "RAG_RERANK_BACKEND", "auto")
    monkeypatch.setattr("core.reranker.httpx.post", fake_post)

    reranker = Reranker()
    assert reranker.rerank("consulta", ["doc a"]) is None
    assert reranker.rerank("consulta", ["doc a"]) is None
    assert calls["count"] == 1


def test_reranker_auto_never_loads_local_encoder(monkeypatch) -> None:
    """``auto`` must not silently fall back to the heavy local cross-encoder."""
    monkeypatch.setattr(config, "RAG_RERANK_ENABLED", True)
    monkeypatch.setattr(config, "RAG_RERANK_BACKEND", "auto")
    monkeypatch.setattr("core.reranker.httpx.post", lambda *a, **k: _raise_connect())

    reranker = Reranker()
    monkeypatch.setattr(reranker, "_rerank_local", lambda *a, **k: pytest.fail("local encoder must not run in auto"))

    assert reranker.rerank("consulta", ["doc a"]) is None


def _raise_connect():
    raise httpx.ConnectError("down")


def test_reranker_disabled_returns_none(monkeypatch) -> None:
    """Disabling reranking short-circuits without any backend call."""
    monkeypatch.setattr(config, "RAG_RERANK_ENABLED", False)
    assert Reranker().rerank("consulta", ["doc a"]) is None


class _FakeReranker:
    """Records the scored window and returns fixed scores."""

    def __init__(self, scores, top_k: int = 3) -> None:
        self.top_k = top_k
        self._scores = scores
        self.calls: list[list[str]] = []

    def rerank(self, query: str, documents: list[str]):
        self.calls.append(list(documents))
        return self._scores


def test_apply_reranker_reorders_top_k_only(monkeypatch) -> None:
    """Only the top-k window is scored and reordered; the tail keeps its order."""
    fake = _FakeReranker(scores=[0.0, 0.5, 1.0], top_k=3)
    monkeypatch.setattr("core.rag_pipeline.reranker", fake)
    monkeypatch.setattr(config, "RAG_RERANK_WEIGHT", 0.7)

    pipeline = RAGPipeline()
    results = [
        RAGResult(content="a", score=0.9),
        RAGResult(content="b", score=0.5),
        RAGResult(content="c", score=0.3),
        RAGResult(content="d", score=0.1),
    ]

    ordered = pipeline._apply_reranker("consulta", results)

    assert fake.calls == [["a", "b", "c"]]
    assert [r.content for r in ordered] == ["c", "b", "a", "d"]


def test_apply_reranker_keeps_order_when_unavailable(monkeypatch) -> None:
    """A reranker returning ``None`` must leave the heuristic order untouched."""
    fake = _FakeReranker(scores=None, top_k=3)
    monkeypatch.setattr("core.rag_pipeline.reranker", fake)

    pipeline = RAGPipeline()
    results = [
        RAGResult(content="a", score=0.9),
        RAGResult(content="b", score=0.5),
    ]

    assert [r.content for r in pipeline._apply_reranker("consulta", results)] == ["a", "b"]
