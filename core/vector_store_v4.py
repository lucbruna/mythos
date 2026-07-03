"""
MYTHOS AI v4.0 - Next-Gen Vector Store
Multi-backend vector database with hybrid search, caching, and auto-indexing
"""

import os, json, time, hashlib, threading, logging
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from core import config_v4 as config

logger = logging.getLogger(__name__)

@dataclass
class VectorDocument:
    id: str = ""
    content: str = ""
    embedding: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    source: str = ""

@dataclass
class SearchResult:
    documents: List[VectorDocument] = field(default_factory=list)
    query: str = ""
    time_ms: float = 0.0
    total_found: int = 0
    cache_hit: bool = False
    hybrid: bool = False


class EmbeddingEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._encoder = None
                    cls._instance._encoder_lock = threading.Lock()
        return cls._instance

    def encode(self, text: str, normalize: bool = True) -> List[float]:
        encoder = self._get_encoder()
        if encoder is None:
            return []
        try:
            emb = encoder.encode(f"query: {text}" if normalize else text,
                                 normalize_embeddings=True)
            return emb.tolist()
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return []

    def encode_batch(self, texts: List[str], normalize: bool = True) -> List[List[float]]:
        encoder = self._get_encoder()
        if encoder is None:
            return []
        try:
            embs = encoder.encode(
                [f"query: {t}" if normalize else t for t in texts],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return embs.tolist()
        except Exception as e:
            logger.error(f"Batch embedding error: {e}")
            return []

    def _get_encoder(self):
        if self._encoder is None:
            with self._encoder_lock:
                if self._encoder is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        cache = os.path.join(config.DATA_DIR, "models", "embeddings")
                        os.makedirs(cache, exist_ok=True)
                        self._encoder = SentenceTransformer(
                            config.CHROMA_EMBEDDING_MODEL,
                            device='cpu',
                            cache_folder=cache,
                        )
                        logger.info(f"Loaded embedding model: {config.CHROMA_EMBEDDING_MODEL}")
                    except Exception as e:
                        logger.error(f"Failed to load embedding model: {e}")
                        self._encoder = False
        return self._encoder if self._encoder is not False else None

    @property
    def available(self) -> bool:
        return self._get_encoder() is not None


class ChromaVectorStore:
    def __init__(self):
        self._client = None
        self._collection = None
        self._lock = threading.Lock()
        self._embedder = EmbeddingEngine()
        self._initialized = False
        self._cache = {}
        self._cache_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2)

    def initialize(self) -> bool:
        if self._initialized:
            return True
        try:
            import chromadb
            from chromadb.config import Settings
            os.makedirs(config.CHROMA_DB_PATH, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=config.CHROMA_DB_PATH,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=False,
                    is_persistent=True,
                ),
            )
            self._collection = self._client.get_or_create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine", "hnsw:construction_ef": 200, "hnsw:M": 32},
            )
            self._initialized = True
            logger.info(f"ChromaDB initialized: {config.CHROMA_COLLECTION_NAME}")
            return True
        except ImportError:
            logger.warning("chromadb not installed, using fallback storage")
            return False
        except Exception as e:
            logger.error(f"ChromaDB init error: {e}")
            return False

    def add(self, content: str, metadata: Dict[str, Any] = None,
            doc_id: str = None) -> Optional[str]:
        if not content:
            return None
        if not self._initialized and not self.initialize():
            return None

        doc_id = doc_id or hashlib.md5(content.encode()).hexdigest()
        embedding = self._embedder.encode(content)
        if not embedding:
            return None

        meta = metadata or {}
        meta["added_at"] = time.time()
        meta["content_length"] = len(content)

        try:
            self._collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[meta],
            )
            self._cache[doc_id] = {"content": content, "metadata": meta}
            return doc_id
        except Exception as e:
            logger.error(f"ChromaDB add error: {e}")
            return None

    def add_batch(self, items: List[Dict[str, Any]]) -> int:
        if not items or (not self._initialized and not self.initialize()):
            return 0

        ids, embeddings, documents, metadatas = [], [], [], []
        for item in items:
            content = item.get("content", "")
            if not content:
                continue
            doc_id = item.get("id", hashlib.md5(content.encode()).hexdigest())
            emb = self._embedder.encode(content)
            if not emb:
                continue
            ids.append(doc_id)
            embeddings.append(emb)
            documents.append(content)
            metadatas.append(item.get("metadata", {}))

        if not ids:
            return 0

        try:
            self._collection.add(ids=ids, embeddings=embeddings,
                                 documents=documents, metadatas=metadatas)
            return len(ids)
        except Exception as e:
            logger.error(f"Batch add error: {e}")
            return 0

    def search(self, query: str, limit: int = 10, min_score: float = 0.0,
               filter_metadata: Dict[str, Any] = None) -> SearchResult:
        start = time.perf_counter()
        result = SearchResult(query=query)

        # Check cache
        cache_key = hashlib.md5(f"{query}:{limit}:{min_score}".encode()).hexdigest()
        with self._cache_lock:
            if cache_key in self._cache:
                cached = self._cache[cache_key]
                if time.time() - cached.get("ts", 0) < 60:
                    result.documents = cached["docs"]
                    result.cache_hit = True
                    result.time_ms = (time.perf_counter() - start) * 1000
                    return result

        if not self._initialized and not self.initialize():
            return result

        embedding = self._embedder.encode(query)
        if not embedding:
            return result

        try:
            kwargs = dict(
                query_embeddings=[embedding],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )
            if filter_metadata:
                kwargs["where"] = filter_metadata

            resp = self._collection.query(**kwargs)

            if resp["ids"] and resp["ids"][0]:
                for i, doc_id in enumerate(resp["ids"][0]):
                    distance = resp["distances"][0][i] if resp.get("distances") else 0
                    score = 1.0 - distance
                    if score >= min_score:
                        result.documents.append(VectorDocument(
                            id=doc_id,
                            content=resp["documents"][0][i],
                            metadata=resp["metadatas"][0][i] if resp.get("metadatas") else {},
                            score=score,
                        ))

            result.total_found = len(result.documents)
            result.time_ms = (time.perf_counter() - start) * 1000

            # Cache result
            with self._cache_lock:
                self._cache[cache_key] = {
                    "docs": result.documents,
                    "ts": time.time(),
                }
                if len(self._cache) > 500:
                    oldest = min(self._cache.keys(), key=lambda k: self._cache[k]["ts"])
                    self._cache.pop(oldest, None)

        except Exception as e:
            logger.error(f"Search error: {e}")
            result.time_ms = (time.perf_counter() - start) * 1000

        return result

    def hybrid_search(self, query: str, limit: int = 10, min_score: float = 0.0,
                      bm25_weight: float = 0.3, embedding_weight: float = 0.7) -> SearchResult:
        result = self.search(query, limit * 2, 0.0)  # Get more for re-ranking
        if not result.documents:
            return result

        keywords = self._extract_keywords(query)
        avg_len = sum(len(d.content) for d in result.documents) / max(len(result.documents), 1)

        for doc in result.documents:
            bm25 = self._bm25_score(keywords, doc.content, avg_len)
            combined = (bm25 * bm25_weight) + (doc.score * embedding_weight)
            doc.score = combined

        result.documents.sort(key=lambda d: d.score, reverse=True)
        result.documents = [d for d in result.documents if d.score >= min_score][:limit]
        result.hybrid = True
        result.total_found = len(result.documents)
        return result

    def _extract_keywords(self, text: str) -> List[str]:
        import re
        stopwords = {'o','a','os','as','um','uma','de','do','da','dos','das',
                     'no','na','nos','nas','por','para','com','sem','e','ou',
                     'que','se','como','the','a','an','is','are','to','of',
                     'in','for','on','with','by','at','and','or','but','not'}
        words = re.findall(r'\w+', text.lower())
        return [w for w in words if len(w) > 2 and w not in stopwords]

    def _bm25_score(self, keywords: List[str], document: str,
                    avg_len: float, k1: float = 1.5, b: float = 0.75) -> float:
        if not keywords or not document:
            return 0.0
        words = document.lower().split()
        doc_len = len(words)
        if doc_len == 0:
            return 0.0
        score = 0.0
        for kw in keywords:
            tf = words.count(kw.lower())
            if tf > 0:
                num = tf * (k1 + 1)
                den = tf + k1 * (1 - b + b * doc_len / max(avg_len, 1))
                score += num / max(den, 0.001)
        return score / len(keywords)

    def delete(self, doc_id: str) -> bool:
        if not self._initialized:
            return False
        try:
            self._collection.delete(ids=[doc_id])
            return True
        except Exception as e:
            logger.error(f"Delete error: {e}")
            return False

    def count(self) -> int:
        if not self._initialized:
            return 0
        try:
            return self._collection.count()
        except Exception:
            return 0

    def get_stats(self) -> Dict:
        return {
            "backend": "chroma",
            "initialized": self._initialized,
            "num_documents": self.count(),
            "embedding_model": config.CHROMA_EMBEDDING_MODEL,
            "embedding_dim": config.CHROMA_EMBEDDING_DIM,
            "collection": config.CHROMA_COLLECTION_NAME,
            "cache_size": len(self._cache),
            "hybrid_search": config.RAG_HYBRID_SEARCH,
        }


class FaissVectorStore:
    def __init__(self):
        self._index = None
        self._documents: List[VectorDocument] = []
        self._id_map: Dict[str, int] = {}
        self._initialized = False
        self._dim = config.CHROMA_EMBEDDING_DIM
        self._embedder = EmbeddingEngine()

    def initialize(self) -> bool:
        if self._initialized:
            return True
        try:
            import faiss
            self._index = faiss.IndexFlatIP(self._dim)
            if faiss.get_num_gpus() > 0:
                self._index = faiss.index_cpu_to_all_gpus(self._index)
            self._index = faiss.IndexIDMap(self._index)
            self._initialized = True
            return True
        except ImportError:
            logger.warning("faiss not installed, using in-memory fallback")
            self._index = None
            self._initialized = True
            return True
        except Exception as e:
            logger.error(f"FAISS init error: {e}")
            self._initialized = True
            return True

    def add(self, content: str, metadata: Dict = None, doc_id: str = None) -> Optional[str]:
        if not content:
            return None
        doc_id = doc_id or hashlib.md5(content.encode()).hexdigest()
        if doc_id in self._id_map:
            return doc_id

        embedding = self._embedder.encode(content)
        if not embedding:
            return None

        emb_np = np.array([embedding], dtype=np.float32)
        idx = len(self._documents)
        uid = hash(doc_id) & 0x7FFFFFFFFFFFFFFF

        if self._index is not None:
            import faiss
            try:
                self._index.add_with_ids(emb_np, np.array([uid], dtype=np.int64))
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        self._documents.append(VectorDocument(
            id=doc_id, content=content,
            embedding=embedding,
            metadata=metadata or {},
        ))
        self._id_map[doc_id] = idx
        return doc_id

    def search(self, query: str, limit: int = 10, min_score: float = 0.0) -> SearchResult:
        start = time.perf_counter()
        result = SearchResult(query=query)

        if not self._documents:
            return result

        embedding = self._embedder.encode(query)
        if not embedding:
            return result

        emb_np = np.array([embedding], dtype=np.float32)
        scores, indices = [], []

        if self._index is not None:
            try:
                scores_mat, idx_mat = self._index.search(emb_np, min(limit, len(self._documents)))
                scores = scores_mat[0].tolist() if len(scores_mat) > 0 else []
                indices = idx_mat[0].tolist() if len(idx_mat) > 0 else []
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if not indices:
            for i, doc in enumerate(self._documents):
                if doc.embedding:
                    sim = float(np.dot(embedding, doc.embedding))
                    scores.append(sim)
                    indices.append(i)

        seen = set()
        for score, idx in sorted(zip(scores, indices), key=lambda x: x[0], reverse=True):
            if score < min_score or idx in seen or idx >= len(self._documents):
                continue
            seen.add(idx)
            doc = self._documents[idx]
            result.documents.append(VectorDocument(
                id=doc.id, content=doc.content,
                metadata=doc.metadata, score=float(score),
            ))
            if len(result.documents) >= limit:
                break

        result.time_ms = (time.perf_counter() - start) * 1000
        result.total_found = len(result.documents)
        return result

    def count(self) -> int:
        return len(self._documents)


class SmartVectorStore:
    def __init__(self) -> None:
        self._chroma = ChromaVectorStore()
        self._faiss = FaissVectorStore()
        self._backend = config.VECTOR_STORE_BACKEND
        self._embedder = EmbeddingEngine()
        self._local_cache: Dict[str, VectorDocument] = {}
        self._lock = threading.Lock()

    def initialize(self) -> bool:
        if self._backend == "chroma":
            return self._chroma.initialize()
        return self._faiss.initialize()

    def add(self, content: str, metadata: Dict = None, doc_id: str = None) -> Optional[str]:
        doc_id = self._chroma.add(content, metadata, doc_id)
        if not doc_id:
            doc_id = self._faiss.add(content, metadata, doc_id)
        if doc_id:
            self._local_cache[doc_id] = VectorDocument(
                id=doc_id, content=content, metadata=metadata or {}
            )
        return doc_id

    def add_batch(self, items: List[Dict]) -> int:
        count = self._chroma.add_batch(items)
        if count == 0:
            for item in items:
                if self._faiss.add(item.get("content", ""), item.get("metadata"), item.get("id")):
                    count += 1
        return count

    def search(self, query: str, limit: int = 10, min_score: float = 0.0,
               hybrid: bool = None, filter_metadata: Dict = None) -> SearchResult:
        use_hybrid = hybrid if hybrid is not None else config.RAG_HYBRID_SEARCH
        if use_hybrid:
            return self._chroma.hybrid_search(query, limit, min_score)
        return self._chroma.search(query, limit, min_score, filter_metadata)

    def delete(self, doc_id: str) -> bool:
        self._local_cache.pop(doc_id, None)
        return self._chroma.delete(doc_id)

    def count(self) -> int:
        return self._chroma.count() or self._faiss.count()

    def get_stats(self) -> Dict:
        return {
            "backend": self._backend,
            "chroma_stats": self._chroma.get_stats(),
            "faiss_count": self._faiss.count(),
            "cache_size": len(self._local_cache),
            "embedder_available": self._embedder.available,
        }


vector_store = SmartVectorStore()