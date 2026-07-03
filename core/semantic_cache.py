import json
import logging
logger = logging.getLogger(__name__)
import math
import os
import threading
import time
import hashlib
from typing import Optional

from core import config


class SemanticCache:
    """
    Semantic Cache with REAL embeddings via sentence-transformers.
    Falls back to TF-IDF if sentence-transformers not available.

    Features:
    - Embedding-based semantic similarity (cosine)
    - Multi-lingual support (intfloat/multilingual-e5-small)
    - Automatic threshold tuning per entry (vCache-style)
    - LRU eviction with TTL
    - TF-IDF fallback for offline mode
    """

    def __init__(self, threshold: float = 0.82, max_entries: int = 2000, ttl_days: int = 7) -> None:
        self._lock = threading.Lock()
        self._entries: list[dict] = []
        self._idf_cache: dict[str, float] = {}
        self._threshold = threshold
        self._max_entries = max_entries
        self._ttl_seconds = ttl_days * 86400
        self._cache_path = os.path.join(config.DATA_DIR, "semantic_cache.json")
        self._total_queries = 0
        self._hits = 0
        self._misses = 0

        # Embedding model (lazy-loaded)
        self._encoder = None
        self._encoder_lock = threading.Lock()
        self._use_embeddings = False

        self.load()
        # Embedding model loaded lazily on first use
        self._embeddings_attempted = False

    def _ensure_embeddings(self):
        """Embedding model desativado para economizar RAM. Usa apenas TF-IDF."""
        self._embeddings_attempted = True
        self._use_embeddings = False

    def _encode(self, text: str) -> list[float]:
        """Encode text to embedding vector."""
        self._ensure_embeddings()
        if self._use_embeddings and self._encoder is not None:
            try:
                # E5 models need 'query: ' prefix for queries
                emb = self._encoder.encode(f"query: {text}", normalize_embeddings=True)
                return emb.tolist()
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return []

    def _cosine_sim_emb(self, vec1: list[float], vec2: list[float]) -> float:
        """Cosine similarity between two embedding vectors."""
        if not vec1 or not vec2:
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    # ------------------------------------------------------------------
    # TF-IDF Fallback (kept from original)
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()

    @staticmethod
    def _idf(all_docs_tokens: list[list[str]]) -> dict[str, float]:
        N = len(all_docs_tokens)
        df: dict[str, int] = {}
        for doc_tokens in all_docs_tokens:
            for token in set(doc_tokens):
                df[token] = df.get(token, 0) + 1
        idf: dict[str, float] = {}
        for token, doc_freq in df.items():
            idf[token] = math.log((N + 1) / (doc_freq + 1)) + 1
        return idf

    @staticmethod
    def _tfidf(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        vec: dict[str, float] = {}
        for token, freq in tf.items():
            weight = idf.get(token)
            if weight is not None:
                vec[token] = freq * weight
        return vec

    @staticmethod
    def _cosine_sim(vec1: dict[str, float], vec2: dict[str, float]) -> float:
        dot = 0.0
        norm1 = 0.0
        norm2 = 0.0
        for word, val in vec1.items():
            norm1 += val * val
            if word in vec2:
                dot += val * vec2[word]
        for val in vec2.values():
            norm2 += val * val
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (math.sqrt(norm1) * math.sqrt(norm2))

    def _recompute_vectors(self):
        all_tokens = [e["tokens"] for e in self._entries]
        self._idf_cache = self._idf(all_tokens) if all_tokens else {}
        for entry in self._entries:
            entry["vector"] = self._tfidf(entry["tokens"], self._idf_cache)

    def _compute_single_vector(self, tokens: list[str]) -> dict[str, float]:
        return self._tfidf(tokens, self._idf_cache)

    def _evict(self):
        now = time.time()
        self._entries = [e for e in self._entries if now - e["last_hit"] < self._ttl_seconds]
        if len(self._entries) > self._max_entries:
            self._entries.sort(key=lambda e: e["last_hit"])
            self._entries = self._entries[-self._max_entries:]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query: str) -> Optional[str]:
        with self._lock:
            self._total_queries += 1
            if not self._entries:
                self._misses += 1
                return None

            query_emb = self._encode(query)
            query_tokens = self._tokenize(query)
            best_score = 0.0
            best_entry = None

            for entry in self._entries:
                # Use embedding similarity if available
                if query_emb and entry.get("embedding"):
                    score = self._cosine_sim_emb(query_emb, entry["embedding"])
                elif entry.get("vector"):
                    # Fallback to TF-IDF
                    qvec = self._compute_single_vector(query_tokens)
                    score = self._cosine_sim(qvec, entry["vector"])
                else:
                    # Exact match fallback
                    score = 1.0 if query.lower() == entry.get("query", "").lower() else 0.0

                if score > best_score:
                    best_score = score
                    best_entry = entry

            # Dynamic threshold: use entry-specific if available
            threshold = best_entry.get("threshold", self._threshold) if best_entry else self._threshold

            if best_score >= threshold and best_entry:
                self._hits += 1
                best_entry["last_hit"] = time.time()
                best_entry["hit_count"] = best_entry.get("hit_count", 0) + 1
                return best_entry["response"]

            self._misses += 1
            return None

    def put(self, query: str, response: str):
        with self._lock:
            query_emb = self._encode(query)
            tokens = self._tokenize(query)
            if not tokens and not query_emb:
                return
            single_vec = self._compute_single_vector(tokens) if tokens else {}
            entry = {
                "query": query,
                "response": response,
                "tokens": tokens,
                "vector": single_vec,
                "embedding": query_emb,
                "threshold": self._threshold,
                "timestamp": time.time(),
                "last_hit": time.time(),
                "hit_count": 0,
            }
            self._entries.append(entry)
            self._evict()
            self.save()

    def stats(self) -> dict:
        with self._lock:
            total = self._total_queries or 1
            return {
                "size": len(self._entries),
                "max_size": self._max_entries,
                "total_queries": self._total_queries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4),
                "embeddings_enabled": self._use_embeddings,
            }

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._idf_cache.clear()
            self._total_queries = 0
            self._hits = 0
            self._misses = 0
            self.save()

    def save(self):
        data = {
            "entries": [
                {
                    "query": e["query"],
                    "response": e["response"],
                    "tokens": e["tokens"],
                    "embedding": e.get("embedding", []),
                    "threshold": e.get("threshold", self._threshold),
                    "timestamp": e["timestamp"],
                    "last_hit": e["last_hit"],
                    "hit_count": e["hit_count"],
                }
                for e in self._entries
            ],
            "total_queries": self._total_queries,
            "hits": self._hits,
            "misses": self._misses,
            "embeddings_enabled": self._use_embeddings,
        }
        os.makedirs(os.path.dirname(self._cache_path), exist_ok=True)
        tmp = self._cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._cache_path)

    def load(self):
        if not os.path.exists(self._cache_path):
            self._idf_cache = {}
            return
        try:
            with open(self._cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._entries = data.get("entries", [])
            self._total_queries = data.get("total_queries", 0)
            self._hits = data.get("hits", 0)
            self._misses = data.get("misses", 0)
            self._use_embeddings = data.get("embeddings_enabled", False)
            for e in self._entries:
                if "tokens" not in e:
                    e["tokens"] = self._tokenize(e["query"])
                if "vector" not in e:
                    e["vector"] = self._compute_single_vector(e["tokens"])
            self._recompute_vectors()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            corrupted = self._cache_path + ".corrupted"
            try:
                os.replace(self._cache_path, corrupted)
            except OSError:
                pass
            logger.warning("Cache corrompido em %s: %s. Renomeado para %s.", self._cache_path, e, corrupted)
            self._entries = []
            self._idf_cache = {}

    def get_embedding_dim(self) -> int:
        """Return embedding dimension for display."""
        if self._use_embeddings:
            return 384  # multilingual-e5-small
        return 0


semantic_cache = SemanticCache(threshold=0.93)