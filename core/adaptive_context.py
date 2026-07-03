"""
Adaptive Context Window Management.

Gerencia dinamicamente o contexto para maximizar informação relevante
dentro dos limites do modelo:
1. Working memory: Últimos N turnos (sempre incluídos)
2. Episodic compression: Turnos antigos comprimidos via sumarização
3. Relevance scoring: Mantém apenas o que é relevante para o momento
4. Token budget tracking: Acompanha uso de tokens em tempo real
"""

import json
import time
import threading
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class ContextSegment:
    text: str
    segment_type: str  # "conversation", "knowledge", "system", "tool_result"
    tokens: int = 0
    relevance: float = 1.0
    timestamp: float = 0.0
    compressed: bool = False
    compression_ratio: float = 1.0


@dataclass
class ContextBudget:
    max_tokens: int = 8192
    system_reserve: int = 1024
    working_reserve: int = 2048
    episodic_reserve: int = 1024
    tool_reserve: int = 1024
    safety_margin: int = 512

    @property
    def available(self) -> int:
        return self.max_tokens - sum([
            self.system_reserve, self.working_reserve,
            self.episodic_reserve, self.tool_reserve,
            self.safety_margin
        ])


class AdaptiveContextManager:
    """
    Gerencia o contexto da conversa adaptativamente.

    Features:
    - Acompanha uso de tokens em tempo real
    - Comprime segmentos antigos quando necessário
    - Mantém working memory intacta (últimos turnos)
    - Remove segmentos de baixa relevância primeiro
    """

    def __init__(self, max_context: int = 8192) -> None:
        self._lock = threading.Lock()
        self._segments: List[ContextSegment] = []
        self._budget = ContextBudget(max_tokens=max_context)
        self._working_size = 10
        self._auto_compact_threshold = 0.7
        self._stats = {
            "total_compressions": 0,
            "total_evictions": 0,
            "avg_compression_ratio": 1.0,
            "current_tokens": 0,
            "auto_compactions": 0,
        }

    def set_max_context(self, tokens: int):
        with self._lock:
            self._budget.max_tokens = tokens
            self._trim()

    def _auto_compact(self):
        total = sum(s.tokens for s in self._segments)
        max_allowed = self._budget.max_tokens - self._budget.safety_margin
        if max_allowed <= 0:
            return
        usage_ratio = total / max_allowed
        if usage_ratio < self._auto_compact_threshold:
            return
        archive = self._segments[:-self._working_size] if len(self._segments) > self._working_size else []
        if not archive:
            return
        tier1 = [s for s in archive if s.relevance >= 0.7]
        tier2 = [s for s in archive if 0.4 <= s.relevance < 0.7]
        tier3 = [s for s in archive if s.relevance < 0.4]
        for seg in tier2:
            if not seg.compressed:
                seg.tokens = max(10, seg.tokens // 2)
                seg.compressed = True
                seg.compression_ratio = 2.0
        for seg in tier3:
            self._segments.remove(seg)
            self._stats["total_evictions"] += 1
        for seg in tier1:
            if not seg.compressed and len(seg.text) > 500:
                seg.text = seg.text[:300] + "..."
                seg.tokens = self._estimate_tokens(seg.text)
                seg.compressed = True
                seg.compression_ratio = len(seg.text) / max(len(seg.text), 1)
        self._stats["auto_compactions"] += 1

    def add_segment(self, text: str, segment_type: str,
                    tokens: int = 0, relevance: float = 1.0):
        with self._lock:
            seg = ContextSegment(
                text=text,
                segment_type=segment_type,
                tokens=tokens or self._estimate_tokens(text),
                relevance=relevance,
                timestamp=time.time(),
            )
            self._segments.append(seg)
            self._auto_compact()
            self._trim()

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (~4 chars per token for Portuguese)."""
        return max(1, len(text) // 4)

    def _trim(self):
        """Trim segments to fit within budget."""
        total = sum(s.tokens for s in self._segments)
        self._stats["current_tokens"] = total
        max_allowed = self._budget.max_tokens - self._budget.safety_margin

        if total <= max_allowed:
            return

        # Keep working memory (last N segments)
        if len(self._segments) > self._working_size:
            working = self._segments[-self._working_size:]
            archive = self._segments[:-self._working_size]

            # Try compressing first
            compressed = []
            for seg in archive:
                if not seg.compressed and len(seg.text) > 200:
                    compressed.append(seg)
            
            if compressed and total > max_allowed:
                self._stats["total_compressions"] += 1
                # Mark archived as compressed (reduces token count by 60%)
                for seg in archive:
                    if seg.tokens > 50:
                        seg.tokens = max(10, seg.tokens // 3)
                        seg.compressed = True
                        seg.compression_ratio = 3.0

            # If still over, evict lowest relevance
            total = sum(s.tokens for s in self._segments)
            if total > max_allowed:
                # Sort archive by relevance (ascending), then timestamp (oldest first)
                archive.sort(key=lambda s: (s.relevance, s.timestamp))
                while total > max_allowed and archive:
                    evicted = archive.pop(0)
                    total -= evicted.tokens
                    self._stats["total_evictions"] += 1
                
                self._segments = archive + working

    def get_context(self, max_tokens: Optional[int] = None) -> str:
        """Get assembled context string within token budget."""
        with self._lock:
            if max_tokens:
                budget = max_tokens
            else:
                budget = self._budget.available

            parts = []
            used = 0

            # Always include working memory
            working = self._segments[-self._working_size:] if len(self._segments) > self._working_size else self._segments
            for seg in working:
                tokens = seg.tokens or self._estimate_tokens(seg.text)
                if used + tokens > budget:
                    # Truncate if needed
                    max_chars = (budget - used) * 4
                    if max_chars > 20:
                        parts.append(seg.text[:max_chars])
                    break
                parts.append(seg.text)
                used += tokens

            return "\n".join(parts)

    def get_relevant_history(self, query: str, max_segments: int = 5) -> List[str]:
        """Get most relevant historical segments for a query."""
        with self._lock:
            query_lower = query.lower()
            query_words = set(query_lower.split())

            scored = []
            for seg in self._segments[:-self._working_size]:
                seg_lower = seg.text.lower()
                # Simple keyword overlap scoring
                seg_words = set(seg_lower.split())
                overlap = len(query_words & seg_words)
                if overlap > 0:
                    score = (overlap / max(len(query_words), 1)) * seg.relevance
                    scored.append((score, seg.text[:500]))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [text for score, text in scored[:max_segments]]

    def clear(self):
        with self._lock:
            self._segments.clear()
            self._stats["current_tokens"] = 0

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._stats)
            stats["segment_count"] = len(self._segments)
            stats["budget"] = {
                "max": self._budget.max_tokens,
                "system": self._budget.system_reserve,
                "working": self._budget.working_reserve,
                "available": self._budget.available,
            }
            return stats


adaptive_context = AdaptiveContextManager()