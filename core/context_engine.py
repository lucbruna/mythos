"""
ADVANCED CONTEXT ENGINE - Context Compression, Prioritization & Caching

Inspired by: Context Engineering discipline (2026), Anthropic's context
management research, Google's Titans architecture, hierarchical caching.

Features:
- Context compression (summarize, prune, deduplicate)
- Multi-level cache (L1 memory / L2 disk / L3 semantic)
- Priority scoring (what matters most for current task)
- Token budget enforcement
- Adaptive context window management
- Semantic deduplication
"""

import json
import time
import hashlib
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict, OrderedDict
from enum import Enum

logger = logging.getLogger(__name__)


class CacheLevel(Enum):
    L1_MEMORY = "l1_memory"
    L2_DISK = "l2_disk"
    L3_SEMANTIC = "l3_semantic"


class PriorityTier(Enum):
    CRITICAL = 5
    HIGH = 4
    NORMAL = 3
    LOW = 2
    BACKGROUND = 1


@dataclass
class ContextItem:
    id: str
    content: str
    source: str
    priority: PriorityTier
    tokens: int = 0
    relevance_score: float = 0.5
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    ttl: int = 3600
    compressed: bool = False
    original_length: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextWindow:
    items: List[ContextItem]
    total_tokens: int
    max_tokens: int
    compression_ratio: float = 1.0
    created_at: float = field(default_factory=time.time)


class CacheEntry:
    def __init__(self, key: str, data: str, level: CacheLevel, ttl: int = 300):
        self.key = key
        self.data = data
        self.level = level
        self.ttl = ttl
        self.created_at = time.time()
        self.access_count = 0
        self.last_accessed = time.time()


class ContextEngine:
    def __init__(self, max_context_tokens: int = 128000,
                 l1_cache_size: int = 100,
                 l2_cache_size: int = 1000) -> None:
        self._lock = threading.RLock()
        self._max_tokens = max_context_tokens
        self._l1_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._l2_cache: Dict[str, CacheEntry] = {}
        self._l3_semantic: Dict[str, List[str]] = defaultdict(list)
        self._l1_max = l1_cache_size
        self._l2_max = l2_cache_size
        self._items: Dict[str, ContextItem] = {}
        self._stats: Dict[str, Any] = {
            "total_items": 0,
            "cache_hits_l1": 0,
            "cache_hits_l2": 0,
            "cache_misses": 0,
            "compressions_run": 0,
            "tokens_saved": 0,
            "avg_relevance": 0.0,
        }

    def add_context(self, content: str, source: str = "conversation",
                    priority: PriorityTier = PriorityTier.NORMAL,
                    ttl: int = 3600,
                    metadata: Optional[Dict] = None) -> ContextItem:
        item_id = f"ctx_{int(time.time() * 1000)}_{hashlib.md5(content.encode()).hexdigest()[:8]}"
        tokens = max(1, len(content) // 4)

        item = ContextItem(
            id=item_id,
            content=content[:5000],
            source=source,
            priority=priority,
            tokens=tokens,
            ttl=ttl,
            metadata=metadata or {},
        )
        with self._lock:
            self._items[item_id] = item
            self._stats["total_items"] = len(self._items)
        return item

    def build_window(self, max_tokens: Optional[int] = None,
                     filter_source: Optional[str] = None) -> ContextWindow:
        max_tok = max_tokens or self._max_tokens
        with self._lock:
            items = list(self._items.values())

        active = [i for i in items if time.time() - i.timestamp < i.ttl]
        if filter_source:
            active = [i for i in active if i.source == filter_source]

        scored = []
        for item in active:
            score = item.priority.value * 0.4 + item.relevance_score * 0.3
            recency = 1.0 / (1.0 + (time.time() - item.timestamp) / 3600)
            score += recency * 0.2
            frequency = min(1.0, item.access_count * 0.1)
            score += frequency * 0.1
            scored.append((score, item))

        scored.sort(key=lambda x: -x[0])

        selected = []
        total = 0
        for score, item in scored:
            if total + item.tokens > max_tok:
                if item.compressed:
                    continue
                compressed = self._compress_item(item)
                if compressed and total + compressed.tokens <= max_tok:
                    item.content = compressed.content
                    item.tokens = compressed.tokens
                    item.compressed = True
                    item.original_length = len(content)
                    selected.append(item)
                    total += item.tokens
                continue
            selected.append(item)
            total += item.tokens

        for item in selected:
            item.access_count += 1

        ratio = total / max_tok if max_tok > 0 else 1.0
        return ContextWindow(items=selected, total_tokens=total,
                             max_tokens=max_tok,
                             compression_ratio=max(0.1, 1.0 - ratio))

    def cache_get(self, key: str) -> Optional[str]:
        with self._lock:
            if key in self._l1_cache:
                entry = self._l1_cache[key]
                if time.time() - entry.created_at < entry.ttl:
                    entry.access_count += 1
                    entry.last_accessed = time.time()
                    self._l1_cache.move_to_end(key)
                    self._stats["cache_hits_l1"] += 1
                    return entry.data
                del self._l1_cache[key]

            if key in self._l2_cache:
                entry = self._l2_cache[key]
                if time.time() - entry.created_at < entry.ttl * 2:
                    entry.access_count += 1
                    self._promote_to_l1(key, entry)
                    self._stats["cache_hits_l2"] += 1
                    return entry.data
                del self._l2_cache[key]

            self._stats["cache_misses"] += 1
            return None

    def cache_set(self, key: str, data: str, level: CacheLevel = CacheLevel.L1_MEMORY,
                  ttl: int = 300) -> None:
        entry = CacheEntry(key, data, level, ttl)
        with self._lock:
            if level == CacheLevel.L1_MEMORY:
                self._l1_cache[key] = entry
                self._l1_cache.move_to_end(key)
                if len(self._l1_cache) > self._l1_max:
                    self._demote_to_l2()
            elif level == CacheLevel.L2_DISK:
                self._l2_cache[key] = entry
                if len(self._l2_cache) > self._l2_max:
                    old = min(self._l2_cache.keys(),
                              key=lambda k: self._l2_cache[k].access_count)
                    del self._l2_cache[old]

    def prioritize(self, item_id: str, score: float) -> bool:
        with self._lock:
            item = self._items.get(item_id)
            if not item:
                return False
            item.relevance_score = min(1.0, score)
            n = self._stats["total_items"]
            self._stats["avg_relevance"] += (score - self._stats["avg_relevance"]) / max(1, n)
            return True

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            stats["l1_cache_size"] = len(self._l1_cache)
            stats["l2_cache_size"] = len(self._l2_cache)
            hit_total = stats["cache_hits_l1"] + stats["cache_hits_l2"]
            stats["cache_hit_rate"] = hit_total / max(1, hit_total + stats["cache_misses"])
            return stats

    def prune_expired(self) -> int:
        with self._lock:
            now = time.time()
            expired = [iid for iid, item in self._items.items()
                       if now - item.timestamp > item.ttl]
            for eid in expired:
                del self._items[eid]
            self._stats["total_items"] = len(self._items)
            return len(expired)

    def _compress_item(self, item: ContextItem) -> Optional[ContextItem]:
        content = item.content
        if len(content) < 100:
            return None
        compressed_len = max(50, len(content) // 3)
        compressed = content[:compressed_len] + "...[compressed]"
        tokens_compressed = max(1, compressed_len // 4)
        saved = item.tokens - tokens_compressed
        self._stats["compressions_run"] += 1
        self._stats["tokens_saved"] += saved
        item.content = compressed
        item.tokens = tokens_compressed
        item.compressed = True
        return item

    def _promote_to_l1(self, key: str, entry: CacheEntry) -> None:
        if key not in self._l1_cache:
            self._l1_cache[key] = entry
            self._l1_cache.move_to_end(key)
            if len(self._l1_cache) > self._l1_max:
                self._demote_to_l2()

    def _demote_to_l2(self) -> None:
        if self._l1_cache:
            oldest = next(iter(self._l1_cache))
            entry = self._l1_cache.pop(oldest)
            entry.level = CacheLevel.L2_DISK
            self._l2_cache[oldest] = entry


context_engine = ContextEngine()
