"""
╔══════════════════════════════════════════════════════════════╗
║             RAG PIPELINE - Retrieval-Augmented Generation    ║
╚══════════════════════════════════════════════════════════════╝

Pipeline RAG completo:
- Retrieval de múltiplas fontes (vetorial, BM25,关键词)
- Re-ranking de resultados
- Context window management
- Injeção de contexto no prompt
- Source tracking e citations
- Cache de queries frequentes
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import re
import hashlib
import threading
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict

from core import config
from core.embeddings_client import embeddings_client
from core.reranker import reranker


@dataclass
class RAGResult:
    """Resultado de uma operação RAG."""
    content: str = ""
    source: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    position: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RAGResponse:
    """Resposta completa do pipeline RAG."""
    query: str = ""
    results: List[RAGResult] = field(default_factory=list)
    context: str = ""
    sources_used: List[str] = field(default_factory=list)
    total_tokens_estimated: int = 0
    retrieval_time_ms: float = 0.0
    rerank_time_ms: float = 0.0
    cache_hit: bool = False

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "results_count": len(self.results),
            "context_length": len(self.context),
            "sources_used": self.sources_used,
            "total_tokens_estimated": self.total_tokens_estimated,
            "retrieval_time_ms": round(self.retrieval_time_ms, 1),
            "rerank_time_ms": round(self.rerank_time_ms, 1),
            "cache_hit": self.cache_hit,
        }


class RAGPipeline:
    """
    Pipeline RAG que combina múltiplas fontes de conhecimento.
    
    Fontes:
    1. Memória vetorial (semantic search)
    2. Base de conhecimento (learning system)
    3. Cache de respostas
    4. Banco de dados SQLite
    5. Documentos locais
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rag_dir = os.path.join(config.DATA_DIR, "rag")
        os.makedirs(self.rag_dir, exist_ok=True)

        self.query_cache_file = os.path.join(self.rag_dir, "query_cache.json")
        self.query_cache: Dict[str, Dict] = {}
        self._load_cache()

        # Config
        self.max_context_tokens = 4000
        self.max_results_per_source = 5
        self.min_relevance_score = 0.2
        self.enable_reranking = True

        # Tokenizer lazy-loaded on first use
        self._tokenizer = None

        # Lazy imports to avoid circular dependencies
        self._memory_store = None
        self._learning = None
        self._db = None
        self._cache = None
        self._knowledge_base = None
        self._solution_finder = None
        self._qdrant_store = None

    def _get_memory_store(self):
        if self._memory_store is None:
            try:
                from memory.memory_vector import memory_store
                self._memory_store = memory_store
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._memory_store

    def _get_learning(self):
        if self._learning is None:
            try:
                from core.learning import learning
                self._learning = learning
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._learning

    def _get_db(self):
        if self._db is None:
            try:
                from core.database import db
                self._db = db
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._db

    def _get_cache(self):
        if self._cache is None:
            try:
                from core.cache_manager import cache
                self._cache = cache
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._cache

    def _get_knowledge_base(self):
        if self._knowledge_base is None:
            try:
                from core.knowledge_loader import knowledge_base
                self._knowledge_base = knowledge_base
            except ImportError:
                logger.debug("knowledge_loader not available")
        return self._knowledge_base

    def _get_solution_finder(self):
        if self._solution_finder is None:
            try:
                from core.solution_finder import solution_finder
                self._solution_finder = solution_finder
            except ImportError:
                logger.debug("solution_finder not available")
        return self._solution_finder

    def _get_qdrant_store(self):
        """Load Qdrant only when the optional remote backend is enabled."""
        if not getattr(config, "QDRANT_ENABLED", False):
            return None
        if self._qdrant_store is None:
            from core.qdrant_store import qdrant_store
            self._qdrant_store = qdrant_store
        return self._qdrant_store

    def _load_cache(self):
        if os.path.exists(self.query_cache_file):
            try:
                with open(self.query_cache_file, "r", encoding="utf-8") as f:
                    self.query_cache = json.load(f)
            except Exception:
                self.query_cache = {}

    def _save_cache(self):
        try:
            # Keep only top 500 cached queries
            if len(self.query_cache) > 500:
                sorted_items = sorted(
                    self.query_cache.items(),
                    key=lambda x: x[1].get("timestamp", 0),
                    reverse=True
                )
                self.query_cache = dict(sorted_items[:500])

            with open(self.query_cache_file, "w", encoding="utf-8") as f:
                json.dump(self.query_cache, f, ensure_ascii=False)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ═══ Hybrid Search: Embeddings + BM25 ═══
    _encoder = None
    _encoder_lock = threading.Lock()

    def _get_encoder(self):
        """Lazy-load embedding model for semantic search."""
        if self._encoder is None:
            with self._encoder_lock:
                if self._encoder is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        self._encoder = SentenceTransformer(
                            'intfloat/multilingual-e5-small',
                            device='cpu',
                            cache_folder=os.path.join(config.DATA_DIR, "models", "embeddings")
                        )
                    except Exception:
                        self._encoder = False
        return self._encoder if self._encoder is not False else None

    def _embed_query(self, query: str) -> list:
        """Get the query embedding, preferring the remote embeddings server."""
        remote = embeddings_client.embed_query(query)
        if remote:
            return remote
        encoder = self._get_encoder()
        if encoder is None:
            return []
        try:
            emb = encoder.encode(f"query: {query}", normalize_embeddings=True)
            return emb.tolist()
        except Exception:
            return []

    def _cosine_sim(self, vec1: list, vec2: list) -> float:
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        import math
        dot = sum(a * b for a, b in zip(vec1, vec2))
        n1 = math.sqrt(sum(a * a for a in vec1))
        n2 = math.sqrt(sum(b * b for b in vec2))
        return dot / (n1 * n2) if n1 and n2 else 0.0

    def hybrid_search(self, query: str, documents: List[Dict],
                       bm25_weight: float = 0.4, embedding_weight: float = 0.6) -> List[Dict]:
        """
        Hybrid search combining BM25 and embedding similarity.
        Returns re-ranked results with combined scores.
        """
        if not documents:
            return documents

        query_emb = self._embed_query(query)
        query_keywords = self._extract_keywords(query)
        avg_len = sum(len(d.get("content", "")) for d in documents) / max(len(documents), 1)

        scored = []
        for doc in documents:
            content = doc.get("content", "")
            bm25_score = self._calculate_bm25_score(query_keywords, content, avg_len) if query_keywords else 0.0
            emb_score = 0.0
            if query_emb and doc.get("embedding"):
                emb_score = self._cosine_sim(query_emb, doc["embedding"])
            combined = bm25_score * bm25_weight + emb_score * embedding_weight
            doc["_hybrid_score"] = combined
            scored.append(doc)

        scored.sort(key=lambda x: x["_hybrid_score"], reverse=True)
        return scored

    # ─── Retrieval Sources ──────────────────────────────────

    def _retrieve_from_memory(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Recupera da memória vetorial."""
        store = self._get_memory_store()
        if not store:
            return []

        try:
            results = store.search(query, limit=limit, min_score=self.min_relevance_score)
            return [
                RAGResult(
                    content=r.get("content", ""),
                    source="memory_vector",
                    score=r.get("score", 0),
                    metadata={"type": r.get("type", ""), "tags": r.get("tags", [])},
                    chunk_id=r.get("id", ""),
                )
                for r in results
            ]
        except Exception:
            return []

    def _retrieve_from_qdrant(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Retrieve persistent vector matches from the optional Qdrant service."""
        store = self._get_qdrant_store()
        if store is None:
            return []
        points = store.search(self._embed_query(query), limit=limit)
        return [
            RAGResult(
                content=point.get("payload", {}).get("content", ""),
                source="qdrant",
                score=point.get("score", 0.0),
                metadata=point.get("payload", {}),
                chunk_id=str(point.get("id", "")),
            )
            for point in points
            if point.get("payload", {}).get("content")
        ]

    def _retrieve_from_knowledge(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Recupera da base de conhecimento."""
        learning = self._get_learning()
        if not learning:
            return []

        try:
            entries = learning.get_relevant_knowledge(query, limit=limit)
            return [
                RAGResult(
                    content=f"{e.title}\n{e.content}",
                    source="knowledge",
                    score=e.confidence,
                    metadata={
                        "category": e.category,
                        "success_count": e.success_count,
                        "tags": e.tags,
                    },
                    chunk_id=e.id,
                )
                for e in entries
            ]
        except Exception:
            return []

    def _retrieve_from_database(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Recupera do banco de dados SQLite."""
        database = self._get_db()
        if not database:
            return []

        try:
            knowledge = database.search_knowledge(query, limit=limit)
            return [
                RAGResult(
                    content=f"{k.get('title', '')}\n{k.get('content', '')}",
                    source="database",
                    score=k.get("confidence", 0.5),
                    metadata={
                        "category": k.get("category", ""),
                        "tags": json.loads(k.get("tags", "[]")),
                    },
                    chunk_id=k.get("id", ""),
                )
                for k in knowledge
            ]
        except Exception:
            return []

    def _retrieve_from_cache(self, query: str) -> List[RAGResult]:
        """Verifica cache de respostas."""
        cache = self._get_cache()
        if not cache:
            return []

        try:
            cached = cache.get_cached_response(query)
            if cached and cached.get("response"):
                return [RAGResult(
                    content=cached["response"],
                    source="cache",
                    score=0.9,
                    metadata={"hits": cached.get("hits", 1)},
                )]
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return []

    def _retrieve_from_static_kb(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Recupera dos modulos de conhecimento estatico (code_patterns, qa, commands, etc)."""
        kb = self._get_knowledge_base()
        if not kb:
            return []

        try:
            kb_results = kb.search(query)
            results = []
            for item in kb_results[:limit]:
                if isinstance(item, dict):
                    content = item.get("content", item.get("description", ""))
                    title = item.get("title", item.get("name", ""))
                    category = item.get("category", "")
                elif isinstance(item, str):
                    content = item
                    title = ""
                    category = ""
                else:
                    continue
                if content:
                    results.append(RAGResult(
                        content=f"{title}\n{content}" if title else content,
                        source="static_knowledge",
                        score=0.6,
                        metadata={"category": category, "title": title},
                    ))
            return results
        except Exception:
            return []

    def _retrieve_from_solutions(self, query: str, limit: int = 5) -> List[RAGResult]:
        """Recupera solucoes, caminhos, atalhos e implementacoes."""
        finder = self._get_solution_finder()
        if not finder:
            return []

        try:
            solutions = finder.find(query, max_results=limit)
            results = []
            for sol in solutions:
                content_parts = []
                if sol.title:
                    content_parts.append(f"## {sol.title}")
                if sol.steps:
                    content_parts.append("**Passos:**")
                    for i, step in enumerate(sol.steps, 1):
                        content_parts.append(f"  {i}. {step}")
                if sol.code_example:
                    content_parts.append(f"```python\n{sol.code_example[:1500]}\n```")
                if sol.shortcut:
                    content_parts.append(f"**Atalho:** `{sol.shortcut}`")
                if sol.content:
                    content_parts.append(sol.content[:1000])

                results.append(RAGResult(
                    content="\n".join(content_parts),
                    source="solution_finder",
                    score=sol.confidence,
                    metadata={
                        "category": sol.category,
                        "tags": sol.tags,
                        "source_detail": sol.source,
                    },
                ))
            return results
        except Exception:
            return []

    # ─── Query Processing ───────────────────────────────────

    def _extract_keywords(self, query: str) -> List[str]:
        """Extrai palavras-chave da query."""
        # Remove stopwords
        stopwords = {
            'o', 'a', 'os', 'as', 'um', 'uma', 'uns', 'umas',
            'de', 'do', 'da', 'dos', 'das', 'no', 'na', 'nos', 'nas',
            'por', 'para', 'com', 'sem', 'sob', 'entre',
            'e', 'ou', 'mas', 'que', 'se', 'como', 'qual',
            'este', 'esta', 'estes', 'estas', 'esse', 'essa',
            'meu', 'minha', 'meus', 'minhas',
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be',
            'to', 'of', 'in', 'for', 'on', 'with', 'by', 'at',
            'and', 'or', 'but', 'not', 'this', 'that', 'it',
        }

        words = re.findall(r'\w+', query.lower())
        keywords = [w for w in words if len(w) > 2 and w not in stopwords]
        return keywords

    def _calculate_bm25_score(self, query_keywords: List[str],
                               document: str, avg_doc_len: float = 100,
                               k1: float = 1.5, b: float = 0.75) -> float:
        """Calcula score BM25 simplificado."""
        doc_words = document.lower().split()
        doc_len = len(doc_words)

        if doc_len == 0:
            return 0.0

        score = 0.0
        for keyword in query_keywords:
            tf = doc_words.count(keyword.lower())
            if tf > 0:
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
                score += numerator / denominator

        return score / max(len(query_keywords), 1)

    def _rerank_results(self, query: str, results: List[RAGResult]) -> List[RAGResult]:
        """Re-rank resultados usando score combinado."""
        if not self.enable_reranking or len(results) <= 1:
            return results

        query_keywords = self._extract_keywords(query)

        for r in results:
            # BM25 component
            bm25_score = self._calculate_bm25_score(query_keywords, r.content)

            # Semantic score (from retrieval)
            semantic_score = r.score

            # Keyword match bonus
            content_lower = r.content.lower()
            keyword_hits = sum(1 for kw in query_keywords if kw in content_lower)
            keyword_score = keyword_hits / max(len(query_keywords), 1)

            # Combined score
            r.score = (
                semantic_score * 0.5 +
                keyword_score * 0.3 +
                min(bm25_score * 0.1, 0.2)  # Cap BM25 contribution
            )

        # Sort by combined score
        results.sort(key=lambda r: r.score, reverse=True)

        # Multilingual cross-encoder re-scoring, applied only to the top-k window
        return self._apply_reranker(query, results)

    def _apply_reranker(self, query: str, results: List[RAGResult]) -> List[RAGResult]:
        """Re-score the top-k candidates with the multilingual reranker, if available."""
        window = min(reranker.top_k, len(results))
        if window <= 1:
            return results

        candidates = results[:window]
        scores = reranker.rerank(query, [r.content for r in candidates])
        if scores is None:
            return results

        low, high = min(scores), max(scores)
        if high <= low:
            return results

        weight = float(getattr(config, "RAG_RERANK_WEIGHT", 0.7))
        for candidate, score in zip(candidates, scores):
            normalized = (score - low) / (high - low)
            candidate.score = normalized * weight + candidate.score * (1 - weight)
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates + results[window:]

    # ─── Context Building ──────────────────────────────────

    def _estimate_tokens(self, text: str) -> int:
        """Estima número de tokens (~4 chars por token para português)."""
        return max(1, len(text) // 4)

    def _build_context(self, results: List[RAGResult],
                       max_tokens: int = None) -> str:
        """Constrói contexto a partir dos resultados."""
        max_tokens = max_tokens or self.max_context_tokens

        context_parts = []
        current_tokens = 0
        sources_used = set()

        for r in results:
            est_tokens = self._estimate_tokens(r.content)
            if current_tokens + est_tokens > max_tokens:
                # Try to fit a truncated version
                remaining_tokens = max_tokens - current_tokens
                if remaining_tokens > 50:
                    truncated = r.content[:remaining_tokens * 4]
                    context_parts.append(f"[Fonte: {r.source}] {truncated}...")
                    sources_used.add(r.source)
                break

            context_parts.append(f"[Fonte: {r.source}] {r.content}")
            sources_used.add(r.source)
            current_tokens += est_tokens

        return "\n\n---\n\n".join(context_parts)

    # ─── Main Pipeline ──────────────────────────────────────

    def retrieve(self, query: str, max_context_tokens: int = None,
                 use_cache: bool = True, sources: List[str] = None) -> RAGResponse:
        """
        Executa o pipeline RAG completo.
        
        Args:
            query: Consulta do usuário
            max_context_tokens: Limite de tokens do contexto
            use_cache: Usar cache de queries
            sources: Fontes específicas para buscar
            
        Returns:
            RAGResponse com contexto e metadados
        """
        start_time = time.time()
        response = RAGResponse(query=query)

        with self._lock:
            return self._retrieve_unlocked(query, max_context_tokens, use_cache, sources, start_time)

    def _retrieve_unlocked(self, query: str, max_context_tokens: int = None,
                            use_cache: bool = True, sources: List[str] = None,
                            start_time: float = None) -> RAGResponse:
        response = RAGResponse(query=query)

        start_time = start_time or time.time()

        # Use provided max_context_tokens or default
        effective_max_tokens = max_context_tokens or self.max_context_tokens

        # Check query cache
        if use_cache:
            cache_key = hashlib.md5(query.lower().strip().encode()).hexdigest()
            if cache_key in self.query_cache:
                cached = self.query_cache[cache_key]
                if time.time() - cached.get("timestamp", 0) < 3600:  # 1 hour
                    response.context = cached.get("context", "")
                    response.cache_hit = True
                    response.retrieval_time_ms = (time.time() - start_time) * 1000
                    return response

        # Retrieve from all sources
        all_results = []

        # 1. Memory vector (semantic search)
        if sources is None or "memory" in sources:
            mem_results = self._retrieve_from_memory(query, self.max_results_per_source)
            all_results.extend(mem_results)

        if sources is None or "qdrant" in sources:
            all_results.extend(self._retrieve_from_qdrant(query, self.max_results_per_source))

        # 2. Knowledge base
        if sources is None or "knowledge" in sources:
            kb_results = self._retrieve_from_knowledge(query, self.max_results_per_source)
            all_results.extend(kb_results)

        # 3. Database
        if sources is None or "database" in sources:
            db_results = self._retrieve_from_database(query, self.max_results_per_source)
            all_results.extend(db_results)

        # 4. Response cache
        if sources is None or "cache" in sources:
            cache_result = self._retrieve_from_cache(query)
            if cache_result:
                all_results.extend(cache_result)

        # 5. Static knowledge (code patterns, Q&A, commands, architecture)
        if sources is None or "static_knowledge" in sources:
            static_results = self._retrieve_from_static_kb(query, self.max_results_per_source)
            all_results.extend(static_results)

        # 6. Solution finder (paths, shortcuts, implementations)
        if sources is None or "solutions" in sources:
            sol_results = self._retrieve_from_solutions(query, self.max_results_per_source)
            all_results.extend(sol_results)

        response.retrieval_time_ms = (time.time() - start_time) * 1000

        # Rerank
        rerank_start = time.time()
        all_results = self._rerank_results(query, all_results)
        response.rerank_time_ms = (time.time() - rerank_start) * 1000

        # Filter by minimum score
        all_results = [r for r in all_results if r.score >= self.min_relevance_score]

        response.results = all_results

        # Build context
        response.context = self._build_context(all_results, effective_max_tokens)
        response.total_tokens_estimated = self._estimate_tokens(response.context)
        response.sources_used = list(set(r.source for r in all_results))

        # Cache the result
        if use_cache and response.context:
            cache_key = hashlib.md5(query.lower().strip().encode()).hexdigest()
            self.query_cache[cache_key] = {
                "context": response.context,
                "timestamp": time.time(),
                "sources": response.sources_used,
            }
            self._save_cache()

        return response

    def add_to_knowledge(self, content: str, source: str = "rag",
                         metadata: dict = None):
        """Adiciona conteúdo ao pipeline para busca futura."""
        with self._lock:
            memory = self._get_memory_store()
        if memory:
            memory.add(
                content,
                entry_type="rag_knowledge",
                tags=metadata.get("tags", []) if metadata else [],
                importance=metadata.get("importance", 0.5) if metadata else 0.5,
                metadata=metadata or {},
            )
        store = self._get_qdrant_store()
        if store:
            vector = self._embed_query(content)
            store.upsert(content, vector, {"source": source, **(metadata or {})})

    def get_stats(self) -> dict:
        """Retorna estatísticas do pipeline."""
        memory = self._get_memory_store()
        knowledge = self._get_learning()
        database = self._get_db()

        return {
            "query_cache_size": len(self.query_cache),
            "max_context_tokens": self.max_context_tokens,
            "min_relevance_score": self.min_relevance_score,
            "memory_available": memory is not None,
            "knowledge_available": knowledge is not None,
            "database_available": database is not None,
            "sources": ["memory_vector", "qdrant", "knowledge", "database", "cache"],
        }


# Singleton
rag_pipeline = RAGPipeline()
