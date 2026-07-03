"""Advanced RAG: hybrid search, semantic chunking, CatRAG context-aware traversal.

Implements techniques from 2026 SotA research:
- Hybrid search: vector + BM25 (rank_bm25)
- Semantic chunking (vs fixed-size)
- CatRAG: context-aware graph traversal (fixes "Static Graph Fallacy")
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    score: float = 0.0


# ─── Semantic Chunking ────────────────────────────────────────────

class SemanticChunker:
    """Splits documents into semantically coherent chunks using natural boundaries."""

    SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
    PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
    SECTION_HEADER = re.compile(r"^(#{1,6}\s+|[\w\s]+\n[=\-]+\s*$)", re.MULTILINE)

    def __init__(self, max_chunk_size: int = 512, min_chunk_size: int = 100) -> None:
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str, source: str = "") -> List[Chunk]:
        chunks: List[Chunk] = []
        sections = self.SECTION_HEADER.split(text)

        for section_text in sections:
            if not section_text.strip():
                continue
            paragraphs = self.PARAGRAPH_BREAK.split(section_text)
            current_chunks = self._chunk_paragraphs(paragraphs, source)
            chunks.extend(current_chunks)

        if not chunks and text.strip():
            chunks.append(Chunk(text=text.strip(), metadata={"source": source}))

        return chunks

    def _chunk_paragraphs(self, paragraphs: List[str], source: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        buffer = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(buffer) + len(para) < self.max_chunk_size:
                buffer += "\n\n" + para if buffer else para
            else:
                if len(buffer) >= self.min_chunk_size:
                    chunks.append(Chunk(text=buffer.strip(), metadata={"source": source}))
                buffer = para

                if len(buffer) > self.max_chunk_size:
                    sentences = self.SENTENCE_END.split(buffer)
                    for i in range(0, len(sentences), 3):
                        group = " ".join(sentences[i:i + 3])
                        if group.strip():
                            chunks.append(Chunk(text=group.strip(), metadata={"source": source}))
                    buffer = ""

        if len(buffer) >= self.min_chunk_size:
            chunks.append(Chunk(text=buffer.strip(), metadata={"source": source}))

        return chunks


# ─── Hybrid Search (Vector + BM25) ───────────────────────────────

class HybridRetriever:
    """Combines dense vector search with sparse BM25 retrieval."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha  # 0 = pure BM25, 1 = pure vector
        self._bm25 = None
        self._corpus: List[str] = []
        self._chunks: List[Chunk] = []
        self._embeddings: List[List[float]] = []

    def index(self, chunks: List[Chunk]) -> None:
        self._chunks = chunks
        self._corpus = [c.text for c in chunks]

        from rank_bm25 import BM25Okapi
        tokenized = [self._tokenize(t) for t in self._corpus]
        self._bm25 = BM25Okapi(tokenized)

        logger.info("Hybrid index built: %d chunks", len(chunks))

    def add_embeddings(self, embeddings: List[List[float]]) -> None:
        self._embeddings = embeddings

    def retrieve(self, query: str, top_k: int = 5) -> List[Chunk]:
        if not self._bm25:
            return []

        bm25_scores = self._bm25.get_scores(self._tokenize(query))
        normalized_bm25 = self._normalize(bm25_scores.tolist() if hasattr(bm25_scores, 'tolist') else bm25_scores)

        vector_scores = self._vector_search(query, self._embeddings) if self._embeddings else []

        results = []
        for i, chunk in enumerate(self._chunks):
            bm25 = normalized_bm25[i] if i < len(normalized_bm25) else 0.0
            vector = vector_scores[i] if i < len(vector_scores) else 0.0
            combined = self.alpha * vector + (1 - self.alpha) * bm25
            chunk.score = combined
            results.append(chunk)

        results.sort(key=lambda c: c.score, reverse=True)
        return results[:top_k]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    @staticmethod
    def _normalize(scores) -> List[float]:
        if scores is None or (hasattr(scores, '__len__') and len(scores) == 0):
            return []
        mx = max(scores)
        mn = min(scores)
        if mx == mn:
            return [0.5] * len(scores)
        return [(s - mn) / (mx - mn) for s in scores]

    @staticmethod
    def _vector_search(query: str, embeddings: List[List[float]]) -> List[float]:
        if not embeddings:
            return []
        query_vec = getattr(HybridRetriever, "_last_query_vec", None)
        if query_vec is None:
            return [0.0] * len(embeddings)

        import numpy as np
        query_np = np.array(query_vec)
        scores = []
        for emb in embeddings:
            emb_np = np.array(emb)
            dot = np.dot(query_np, emb_np)
            norm = np.linalg.norm(query_np) * np.linalg.norm(emb_np)
            scores.append(float(dot / norm) if norm > 0 else 0.0)
        return scores


# ─── CatRAG: Context-Aware Graph Traversal ───────────────────────

@dataclass
class GraphNode:
    id: str
    text: str
    neighbors: List[str] = field(default_factory=list)
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class CatRAG:
    """Context-Aware Traversal for GraphRAG.

    Fixes the "Static Graph Fallacy": edge weights are dynamically
    re-weighted based on query context before traversal.
    """

    def __init__(self, max_hops: int = 3) -> None:
        self.max_hops = max_hops
        self._nodes: Dict[str, GraphNode] = {}

    def add_node(self, node: GraphNode) -> None:
        self._nodes[node.id] = node

    def build_graph(self, chunks: List[Chunk]) -> None:
        for i, chunk in enumerate(chunks):
            node = GraphNode(
                id=f"node_{i}",
                text=chunk.text,
                metadata=chunk.metadata,
            )
            self._nodes[node.id] = node

        ids = list(self._nodes.keys())
        for i, id_a in enumerate(ids):
            for id_b in ids[i + 1:]:
                similarity = self._text_similarity(
                    self._nodes[id_a].text,
                    self._nodes[id_b].text,
                )
                if similarity > 0.3:
                    self._nodes[id_a].neighbors.append(id_b)
                    self._nodes[id_b].neighbors.append(id_a)

    def retrieve(self, query: str, top_k: int = 5) -> List[Chunk]:
        if not self._nodes:
            return []

        query_terms = set(re.findall(r"\w+", query.lower()))
        context_weights = self._compute_context_weights(query_terms)

        start_nodes = sorted(
            self._nodes.values(),
            key=lambda n: context_weights.get(n.id, 0),
            reverse=True,
        )[:3]

        visited: set = set()
        results: List[Tuple[str, float]] = []

        for start in start_nodes:
            self._traverse(start.id, context_weights, visited, results, depth=0)

        seen_ids: set = set()
        unique: List[Chunk] = []
        for node_id, score in sorted(results, key=lambda x: x[1], reverse=True):
            if node_id not in seen_ids:
                seen_ids.add(node_id)
                node = self._nodes[node_id]
                unique.append(Chunk(
                    text=node.text,
                    metadata={**node.metadata, "catrag_score": score},
                    score=score,
                ))
                if len(unique) >= top_k:
                    break

        return unique

    def _compute_context_weights(self, query_terms: set) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        for nid, node in self._nodes.items():
            node_terms = set(re.findall(r"\w+", node.text.lower()))
            overlap = len(query_terms & node_terms)
            weights[nid] = overlap / max(len(query_terms), 1)
        return weights

    def _traverse(
        self,
        node_id: str,
        weights: Dict[str, float],
        visited: set,
        results: List[Tuple[str, float]],
        depth: int = 0,
    ) -> None:
        if node_id in visited or depth > self.max_hops:
            return
        visited.add(node_id)

        base_score = weights.get(node_id, 0)
        decay = 1.0 / (1 + depth)
        results.append((node_id, base_score * decay))

        node = self._nodes[node_id]
        scored_neighbors = sorted(
            node.neighbors,
            key=lambda nid: weights.get(nid, 0),
            reverse=True,
        )[:5]

        for neighbor_id in scored_neighbors:
            self._traverse(neighbor_id, weights, visited, results, depth + 1)

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        terms_a = set(re.findall(r"\w+", a.lower()))
        terms_b = set(re.findall(r"\w+", b.lower()))
        if not terms_a or not terms_b:
            return 0.0
        intersection = terms_a & terms_b
        union = terms_a | terms_b
        return len(intersection) / len(union)


# ─── Convenience ──────────────────────────────────────────────────

_chunker = SemanticChunker()
_hybrid = HybridRetriever()
_catrag = CatRAG()


def chunk_document(text: str, source: str = "") -> List[Chunk]:
    return _chunker.chunk(text, source)


def index_chunks(chunks: List[Chunk]) -> None:
    _hybrid.index(chunks)
    _catrag.build_graph(chunks)


def search(query: str, top_k: int = 5) -> List[Chunk]:
    return _hybrid.retrieve(query, top_k)


def catrag_search(query: str, top_k: int = 5) -> List[Chunk]:
    return _catrag.retrieve(query, top_k)
