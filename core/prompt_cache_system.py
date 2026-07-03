"""
╔══════════════════════════════════════════════════════════════╗
║           PROMPT CACHING - Prefix Caching System              ║
╚══════════════════════════════════════════════════════════════╝

Sistema de prompt caching inspirado nos top models:
- Prefix caching para prompts repetitivos
- LRU eviction para memória
- Cache de embeddings para buscas rápidas
- TTL para invalidação automática
- Métricas de hit rate
"""

import time
import hashlib
import threading
import logging
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import OrderedDict

logger = logging.getLogger("prompt_cache")


@dataclass
class CacheEntry:
    key: str
    value: Any
    token_count: int
    created_at: float
    last_access: float
    access_count: int = 0
    ttl: float = 3600.0
    prefix: str = ""

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at


class PromptCache:
    """LRU Cache com prefix matching para prompts."""

    def __init__(self, max_entries: int = 500, max_tokens: int = 100000) -> None:
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_entries = max_entries
        self._max_tokens = max_tokens
        self._current_tokens = 0
        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "total_requests": 0,
            "total_tokens_saved": 0,
        }

    def _hash_key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def get(self, prompt: str, model: str = "") -> Optional[Any]:
        key = self._hash_key(f"{model}:{prompt}")
        with self._lock:
            self._stats["total_requests"] += 1
            if key in self._cache:
                entry = self._cache[key]
                if entry.is_expired:
                    self._remove_entry(key)
                    self._stats["misses"] += 1
                    return None
                self._cache.move_to_end(key)
                entry.last_access = time.time()
                entry.access_count += 1
                self._stats["hits"] += 1
                self._stats["total_tokens_saved"] += entry.token_count
                return entry.value
            self._stats["misses"] += 1
            return None

    def put(self, prompt: str, value: Any, model: str = "", ttl: float = 3600.0):
        key = self._hash_key(f"{model}:{prompt}")
        tokens = self._estimate_tokens(prompt)
        with self._lock:
            if key in self._cache:
                old = self._cache[key]
                self._current_tokens -= old.token_count
                del self._cache[key]
            while (len(self._cache) >= self._max_entries or
                   self._current_tokens + tokens > self._max_tokens):
                if not self._cache:
                    break
                self._evict_oldest()
            self._cache[key] = CacheEntry(
                key=key, value=value, token_count=tokens,
                created_at=time.time(), last_access=time.time(),
                ttl=ttl, prefix=prompt[:50],
            )
            self._current_tokens += tokens

    def get_prefix_matches(self, prefix: str, limit: int = 5) -> list:
        results = []
        prefix_lower = prefix.lower()[:100]
        with self._lock:
            for key, entry in self._cache.items():
                if entry.is_expired:
                    continue
                if entry.prefix.lower().startswith(prefix_lower):
                    results.append({
                        "prefix": entry.prefix,
                        "tokens": entry.token_count,
                        "age_s": round(entry.age_seconds, 1),
                        "accesses": entry.access_count,
                    })
                if len(results) >= limit:
                    break
        return results

    def _evict_oldest(self):
        if not self._cache:
            return
        key, entry = next(iter(self._cache))
        self._remove_entry(key)
        self._stats["evictions"] += 1

    def _remove_entry(self, key: str):
        if key in self._cache:
            entry = self._cache[key]
            self._current_tokens -= entry.token_count
            del self._cache[key]

    def cleanup_expired(self) -> int:
        removed = 0
        with self._lock:
            expired_keys = [
                k for k, v in self._cache.items() if v.is_expired
            ]
            for key in expired_keys:
                self._remove_entry(key)
                removed += 1
        return removed

    def get_stats(self) -> Dict:
        with self._lock:
            total = self._stats["total_requests"]
            hits = self._stats["hits"]
            return {
                **dict(self._stats),
                "hit_rate": round(hits / total, 3) if total > 0 else 0,
                "current_entries": len(self._cache),
                "current_tokens": self._current_tokens,
                "memory_usage_pct": round(self._current_tokens / self._max_tokens * 100, 1),
            }

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._current_tokens = 0


prompt_cache = PromptCache()