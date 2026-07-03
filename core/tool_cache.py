"""
╔══════════════════════════════════════════════════════════════╗
║           TOOL CACHE - Unified Result Cache (Fable 5)         ║
╚══════════════════════════════════════════════════════════════╝

Sistema de cache unificado para resultados de ferramentas e agentes.

O Fable 5 usava cache agressivo de resultados para evitar recomputação:
- Cache de respostas de web_scraper (uma URL já foi scrapeada?)
- Cache de resultados de code_searcher (mesma busca já foi feita?)
- Cache de embeddings de arquivos (já foram embedados?)
- Cache de pensamentos do orchestrator (mesma análise já foi feita?)

Usa diskcache para persistência com TTL configurável por tipo de ferramenta.
Substitui e unifica os 4 sistemas de cache anteriores:
- CacheManager (responses/commands JSON)
- SemanticCache (TF-IDF)
- RAGPipeline query_cache
- LRUCache em memória
"""

import os
import json
import time
import hashlib
import threading
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("tool_cache")


class ToolType(Enum):
    """Types of tool results that can be cached."""
    LLM_RESPONSE = "llm_response"          # Respostas de LLM
    EMBEDDING = "embedding"                # Embeddings computados
    WEB_SCRAPE = "web_scrape"              # Resultados de web scraping
    CODE_SEARCH = "code_search"            # Resultados de busca de código
    FILE_INDEX = "file_index"              # Índices de arquivos
    AGENT_THOUGHT = "agent_thought"        # Análises/pensamentos do agente
    TOOL_EXECUTION = "tool_execution"      # Resultados de ferramentas
    COMMAND_RESULT = "command_result"      # Resultados de comandos
    SEARCH_RESULT = "search_result"        # Resultados de busca
    SYNTHESIS = "synthesis"               # Sínteses de múltiplos resultados


@dataclass
class CacheEntry:
    """A cached result with metadata."""
    key: str = ""
    tool_type: str = ""
    value: Any = None
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    access_count: int = 1
    ttl_seconds: float = 3600.0
    size_bytes: int = 0
    metadata: Dict = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)


# Default TTLs per tool type (in seconds)
DEFAULT_TTLS = {
    ToolType.LLM_RESPONSE: 300,        # 5 min - LLM responses change
    ToolType.EMBEDDING: 86400,         # 24h - embeddings are stable
    ToolType.WEB_SCRAPE: 600,          # 10 min - web content changes
    ToolType.CODE_SEARCH: 3600,        # 1h - code changes infrequently
    ToolType.FILE_INDEX: 3600,         # 1h - file index
    ToolType.AGENT_THOUGHT: 120,       # 2 min - agent reasoning is contextual
    ToolType.TOOL_EXECUTION: 600,      # 10 min - tool results
    ToolType.COMMAND_RESULT: 300,      # 5 min - command results
    ToolType.SEARCH_RESULT: 600,       # 10 min - search results
    ToolType.SYNTHESIS: 120,           # 2 min - synthesis is highly contextual
}

# Max cache size per tool type (number of entries)
MAX_ENTRIES = {
    ToolType.LLM_RESPONSE: 500,
    ToolType.EMBEDDING: 10000,
    ToolType.WEB_SCRAPE: 200,
    ToolType.CODE_SEARCH: 200,
    ToolType.FILE_INDEX: 50,
    ToolType.AGENT_THOUGHT: 1000,
    ToolType.TOOL_EXECUTION: 500,
    ToolType.COMMAND_RESULT: 200,
    ToolType.SEARCH_RESULT: 200,
    ToolType.SYNTHESIS: 200,
}


class ToolCache:
    """
    Unified cache system for tool results.
    Uses diskcache for persistence with TTL per tool type.

    Features:
    - TTL configurável por tipo de ferramenta
    - Evicção LRU quando limite é atingido
    - Persistência em disco via diskcache
    - Estatísticas de hit/miss por tipo
    - Cache tagging para invalidação em lote
    """

    def __init__(self, cache_dir: str = None) -> None:
        if cache_dir is None:
            from core import config
            cache_dir = os.path.join(config.DATA_DIR, "tool_cache")

        os.makedirs(cache_dir, exist_ok=True)
        self._cache_dir = cache_dir
        self._lock = threading.Lock()
        self._in_memory: Dict[str, CacheEntry] = {}
        self._stats = {
            "total_gets": 0,
            "total_puts": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "expired": 0,
            "by_type": {},
        }
        self._ttls = dict(DEFAULT_TTLS)
        self._max_entries = dict(MAX_ENTRIES)

        # Try to load from diskcache
        self._diskcache = None
        try:
            import diskcache as dc
            self._diskcache = dc.Cache(
                cache_dir,
                size_limit=2**30,  # 1GB max
                eviction_policy='least-recently-stored',
            )
            logger.info("[ToolCache] Using diskcache at %s (1GB limit)", cache_dir)
        except ImportError:
            logger.warning("[ToolCache] diskcache not installed, using in-memory only")

    def _make_key(self, tool_type: str, *args) -> str:
        """Create a deterministic cache key."""
        raw = f"{tool_type}:{':'.join(str(a) for a in args)}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def _is_expired(self, entry: CacheEntry) -> bool:
        return (time.time() - entry.created_at) > entry.ttl_seconds

    def get(self, tool_type: str, key: str) -> Optional[Any]:
        """
        Get a cached result. Returns None if not found or expired.
        Updates access stats on hit.
        """
        with self._lock:
            self._stats["total_gets"] += 1

            # Check in-memory first
            entry = self._in_memory.get(key)
            if entry:
                if self._is_expired(entry):
                    self._stats["expired"] += 1
                    del self._in_memory[key]
                    return None
                entry.last_access = time.time()
                entry.access_count += 1
                self._stats["hits"] += 1
                self._stats["by_type"][tool_type] = {
                    "hits": self._stats["by_type"].get(tool_type, {}).get("hits", 0) + 1,
                    "misses": self._stats["by_type"].get(tool_type, {}).get("misses", 0),
                }
                return entry.value

            # Check diskcache
            if self._diskcache and key in self._diskcache:
                try:
                    entry_data = self._diskcache[key]
                    entry = CacheEntry(**entry_data)
                    if self._is_expired(entry):
                        self._stats["expired"] += 1
                        del self._diskcache[key]
                        return None
                    # Promote to in-memory
                    self._in_memory[key] = entry
                    self._stats["hits"] += 1
                    return entry.value
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

            self._stats["misses"] += 1
            by_type = self._stats["by_type"].get(tool_type, {"hits": 0, "misses": 0})
            by_type["misses"] += 1
            self._stats["by_type"][tool_type] = by_type
            return None

    def put(self, tool_type: str, key: str, value: Any,
            ttl: float = None, tags: List[str] = None,
            metadata: Dict = None):
        """
        Cache a tool result with TTL.
        Automatically evicts oldest entries when limit is reached.
        """
        ttl = ttl or self._ttls.get(tool_type, 3600)

        entry = CacheEntry(
            key=key,
            tool_type=tool_type,
            value=value,
            ttl_seconds=ttl,
            size_bytes=len(json.dumps(value, default=str)) if value else 0,
            tags=tags or [],
            metadata=metadata or {},
        )

        with self._lock:
            self._stats["total_puts"] += 1

            # Evict if too many entries of this type
            type_entries = [
                e for e in self._in_memory.values()
                if e.tool_type == tool_type
            ]
            max_for_type = self._max_entries.get(tool_type, 500)
            if len(type_entries) >= max_for_type:
                # Evict oldest accessed
                type_entries.sort(key=lambda e: e.last_access)
                oldest = type_entries[0]
                del self._in_memory[oldest.key]
                if self._diskcache and oldest.key in self._diskcache:
                    del self._diskcache[oldest.key]
                self._stats["evictions"] += 1

            # Store in memory
            self._in_memory[key] = entry

            # Persist to diskcache
            if self._diskcache:
                try:
                    self._diskcache.set(key, {
                        "key": key,
                        "tool_type": tool_type,
                        "value": value,
                        "created_at": entry.created_at,
                        "last_access": entry.last_access,
                        "access_count": entry.access_count,
                        "ttl_seconds": ttl,
                        "size_bytes": entry.size_bytes,
                        "tags": tags or [],
                        "metadata": metadata or {},
                    }, expire=ttl)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

    def get_or_compute(self, tool_type: str, key: str,
                       compute_fn, ttl: float = None,
                       tags: List[str] = None) -> Any:
        """
        Fable 5-style: get from cache or compute and cache.
        This is the main entry point for tool result caching.

        Usage:
            result = tool_cache.get_or_compute(
                ToolType.WEB_SCRAPE,
                f"scrape:{url}",
                lambda: scrape_url(url),
                ttl=600
            )
        """
        cached = self.get(tool_type, key)
        if cached is not None:
            return cached

        result = compute_fn()
        if result is not None:
            self.put(tool_type, key, result, ttl=ttl, tags=tags)
        return result

    def invalidate(self, key: str):
        """Remove a specific key from cache."""
        with self._lock:
            self._in_memory.pop(key, None)
            if self._diskcache and key in self._diskcache:
                del self._diskcache[key]

    def invalidate_by_tag(self, tag: str):
        """Remove all entries with a specific tag."""
        with self._lock:
            keys_to_remove = [
                k for k, e in self._in_memory.items()
                if tag in e.tags
            ]
            for k in keys_to_remove:
                self._in_memory.pop(k, None)
                if self._diskcache and k in self._diskcache:
                    del self._diskcache[k]

    def invalidate_by_type(self, tool_type: str):
        """Remove all entries of a specific tool type."""
        with self._lock:
            keys_to_remove = [
                k for k, e in self._in_memory.items()
                if e.tool_type == tool_type
            ]
            for k in keys_to_remove:
                self._in_memory.pop(k, None)
                if self._diskcache and k in self._diskcache:
                    del self._diskcache[k]

    def clear_all(self):
        """Clear ALL cached data."""
        with self._lock:
            self._in_memory.clear()
            if self._diskcache:
                self._diskcache.clear()

    def get_stats(self) -> Dict:
        """Get detailed cache statistics."""
        with self._lock:
            total = self._stats["total_gets"] or 1
            by_type = {}
            for ttype, data in self._stats["by_type"].items():
                t = data.get("hits", 0)
                m = data.get("misses", 0)
                tt = t + m or 1
                by_type[ttype] = {
                    "hits": t,
                    "misses": m,
                    "hit_rate": round(t / tt, 3),
                    "entries": sum(
                        1 for e in self._in_memory.values()
                        if e.tool_type == ttype
                    ),
                }

            return {
                "in_memory_entries": len(self._in_memory),
                "diskcache_available": self._diskcache is not None,
                **self._stats,
                "hit_rate": round(
                    self._stats["hits"] / total, 3
                ),
                "by_type": by_type,
                "memory_usage_mb": round(
                    sum(e.size_bytes for e in self._in_memory.values()) / 1024 / 1024,
                    2
                ),
            }


# ─── Singleton ───────────────────────────────────────────────

tool_cache = ToolCache()