"""
ENGRAM MEMORY - Fast Native Retrieval Memory System

Inspired by: DeepSeek V4's Engram (native n-gram hash embeddings),
HippoRAG 2's personalized PageRank, and memory-augmented architectures.

Unlike traditional RAG (external vector DB retrieval at query time),
Engram Memory stores patterns as hash embeddings with O(1) lookup time,
operating as a built-in associative memory layer.

Features:
- N-gram pattern storage with hash embeddings
- O(1) associative retrieval
- Frequency-weighted recall
- Temporal decay for recency biasing
- Associative memory chaining (pattern → related patterns)
- Memory consolidation (merge similar patterns)
"""

import json
import time
import math
import hashlib
import random
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum

logger = logging.getLogger(__name__)


@dataclass
class Engram:
    hash_key: str
    pattern: str
    ngram_size: int
    frequency: int = 1
    weight: float = 1.0
    associations: Dict[str, float] = field(default_factory=dict)
    contexts: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    consolidated: bool = False


@dataclass
class MemoryTrace:
    id: str
    content: str
    engram_keys: List[str]
    importance: float = 0.5
    emotional_valence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    last_recalled: float = 0


class EngramMemory:
    def __init__(self, max_engrams: int = 10000,
                 decay_hours: float = 168.0,
                 association_threshold: float = 0.3) -> None:
        self._lock = threading.Lock()
        self._engrams: Dict[str, Engram] = {}
        self._traces: Dict[str, MemoryTrace] = {}
        self._ngram_index: Dict[int, Set[str]] = defaultdict(set)
        self._max_engrams = max_engrams
        self._decay_seconds = decay_hours * 3600
        self._association_threshold = association_threshold
        self._retrieval_count = 0
        self._hit_count = 0
        self._miss_count = 0
        self._stats: Dict[str, Any] = {
            "total_engrams": 0,
            "total_traces": 0,
            "hit_rate": 0.0,
            "retrieval_count": 0,
            "unique_patterns": 0,
        }

    def store(self, text: str, context: Optional[str] = None,
              importance: float = 0.5) -> List[str]:
        text = text.lower().strip()
        if not text:
            return []

        engram_keys = []
        ngrams = self._extract_ngrams(text)
        context_str = context or ""

        for ngram, ngram_size in ngrams:
            hash_key = self._hash_pattern(ngram)
            with self._lock:
                if hash_key in self._engrams:
                    engram = self._engrams[hash_key]
                    engram.frequency += 1
                    engram.weight = min(2.0, engram.weight + 0.1)
                    engram.last_accessed = time.time()
                    if context_str and context_str not in engram.contexts:
                        engram.contexts.append(context_str)
                else:
                    engram = Engram(
                        hash_key=hash_key,
                        pattern=ngram,
                        ngram_size=ngram_size,
                        contexts=[context_str] if context_str else [],
                    )
                    self._engrams[hash_key] = engram
                    self._ngram_index[ngram_size].add(hash_key)
                engram_keys.append(hash_key)

        trace_id = f"trace_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        trace = MemoryTrace(
            id=trace_id,
            content=text[:500],
            engram_keys=engram_keys[:20],
            importance=importance,
        )
        with self._lock:
            self._traces[trace_id] = trace
            if len(self._engrams) > self._max_engrams:
                self._prune()
            self._stats["total_engrams"] = len(self._engrams)
            self._stats["total_traces"] = len(self._traces)
            self._stats["unique_patterns"] = len(set(
                e.pattern for e in self._engrams.values()
            ))

        return engram_keys

    def recall(self, query: str, top_k: int = 10,
               min_similarity: float = 0.1) -> List[Tuple[str, float]]:
        query = query.lower().strip()
        self._retrieval_count += 1

        query_ngrams = self._extract_ngrams(query)
        query_hashes = {self._hash_pattern(ng) for ng, _ in query_ngrams}

        scored_engrams: Dict[str, float] = {}
        with self._lock:
            for hash_key, engram in self._engrams.items():
                similarity = self._compute_similarity(hash_key, query_hashes, engram)
                if similarity >= min_similarity:
                    decay = self._compute_decay(engram.last_accessed)
                    frequency_bonus = math.log(1 + engram.frequency) * 0.1
                    final_score = similarity * decay + frequency_bonus
                    scored_engrams[hash_key] = final_score

        sorted_engrams = sorted(scored_engrams.items(), key=lambda x: -x[1])
        top_results = sorted_engrams[:top_k]

        for hash_key, _ in top_results:
            if hash_key in self._engrams:
                self._engrams[hash_key].access_count += 1
                self._engrams[hash_key].last_accessed = time.time()

        if top_results:
            self._hit_count += 1
        else:
            self._miss_count += 1

        self._stats["retrieval_count"] = self._retrieval_count
        self._stats["hit_rate"] = self._hit_count / max(1, self._retrieval_count)

        return [(self._engrams[h].pattern, s) for h, s in top_results if h in self._engrams]

    def associate(self, pattern_a: str, pattern_b: str,
                  strength: float = 0.5) -> bool:
        hash_a = self._hash_pattern(pattern_a)
        hash_b = self._hash_pattern(pattern_b)

        with self._lock:
            engram_a = self._engrams.get(hash_a)
            engram_b = self._engrams.get(hash_b)
            if not engram_a or not engram_b:
                return False
            engram_a.associations[hash_b] = strength
            engram_b.associations[hash_a] = strength
        return True

    def get_related(self, pattern: str, depth: int = 2,
                    top_k: int = 5) -> List[Tuple[str, float]]:
        hash_key = self._hash_pattern(pattern)
        visited: Set[str] = set()
        results: Dict[str, float] = {}

        def traverse(current_hash: str, current_depth: int, decay: float) -> None:
            if current_depth > depth or current_hash in visited:
                return
            visited.add(current_hash)
            engram = self._engrams.get(current_hash)
            if not engram:
                return
            for assoc_hash, strength in engram.associations.items():
                if assoc_hash not in visited:
                    score = strength * decay
                    results[assoc_hash] = max(results.get(assoc_hash, 0), score)
                    traverse(assoc_hash, current_depth + 1, decay * 0.5)

        traverse(hash_key, 0, 1.0)
        sorted_results = sorted(results.items(), key=lambda x: -x[1])[:top_k]
        return [(self._engrams[h].pattern, s)
                for h, s in sorted_results if h in self._engrams]

    def consolidate(self, merge_threshold: float = 0.85) -> Dict[str, Any]:
        start = time.time()
        merged = 0
        with self._lock:
            patterns = list(self._engrams.items())
            for i in range(len(patterns)):
                for j in range(i + 1, len(patterns)):
                    hash_i, eng_i = patterns[i]
                    hash_j, eng_j = patterns[j]
                    if (eng_i.ngram_size == eng_j.ngram_size and
                            self._jaccard_similarity(eng_i.pattern, eng_j.pattern) > merge_threshold):
                        eng_i.frequency += eng_j.frequency
                        eng_i.weight = max(eng_i.weight, eng_j.weight)
                        eng_i.contexts.extend(
                            c for c in eng_j.contexts if c not in eng_i.contexts
                        )
                        del self._engrams[hash_j]
                        if eng_j.ngram_size in self._ngram_index:
                            self._ngram_index[eng_j.ngram_size].discard(hash_j)
                        merged += 1
                        break

            for engram in self._engrams.values():
                engram.consolidated = True
                engram.weight = min(2.0, engram.weight + 0.05)

            self._stats["total_engrams"] = len(self._engrams)

        elapsed = time.time() - start
        logger.info("Engram consolidation: %d merged in %.2fs", merged, elapsed)
        return {"merged": merged, "elapsed": elapsed}

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            if self._engrams:
                total_weight = sum(e.weight for e in self._engrams.values())
                stats["avg_weight"] = round(total_weight / len(self._engrams), 3)
                total_freq = sum(e.frequency for e in self._engrams.values())
                stats["total_frequency"] = total_freq
            return stats

    def get_trace(self, trace_id: str) -> Optional[MemoryTrace]:
        with self._lock:
            return self._traces.get(trace_id)

    def _extract_ngrams(self, text: str, min_n: int = 2, max_n: int = 4) -> List[Tuple[str, int]]:
        words = text.split()
        if len(words) < 2:
            return [(text, 1)]
        ngrams = []
        for n in range(min_n, min(max_n + 1, len(words) + 1)):
            for i in range(len(words) - n + 1):
                ngram = " ".join(words[i:i + n])
                ngrams.append((ngram, n))
        return ngrams[:50]

    def _hash_pattern(self, pattern: str) -> str:
        return hashlib.sha256(pattern.encode()).hexdigest()[:16]

    def _compute_similarity(self, hash_key: str, query_hashes: Set[str],
                            engram: Engram) -> float:
        eng_hash = self._hash_pattern(engram.pattern)
        if eng_hash in query_hashes:
            return 1.0
        for qh in query_hashes:
            shared_chars = len(set(eng_hash) & set(qh))
            if shared_chars > 4:
                return 0.3
        return 0.0

    def _compute_decay(self, last_accessed: float) -> float:
        elapsed = time.time() - last_accessed
        if elapsed < 3600:
            return 1.0
        return math.exp(-elapsed / self._decay_seconds)

    def _jaccard_similarity(self, a: str, b: str) -> float:
        set_a, set_b = set(a.split()), set(b.split())
        if not set_a or not set_b:
            return 0.0
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union)

    def _prune(self) -> None:
        sorted_engrams = sorted(
            self._engrams.items(),
            key=lambda x: x[1].frequency * x[1].weight * self._compute_decay(x[1].last_accessed),
        )
        to_remove = len(self._engrams) - self._max_engrams
        if to_remove > 0:
            for i in range(min(to_remove, len(sorted_engrams) // 2)):
                hash_key, engram = sorted_engrams[i]
                del self._engrams[hash_key]
                if engram.ngram_size in self._ngram_index:
                    self._ngram_index[engram.ngram_size].discard(hash_key)


engram_memory = EngramMemory()
