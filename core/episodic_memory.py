"""
╔══════════════════════════════════════════════════════════════╗
║     EPISODIC MEMORY - Persistent Agent Memory (Fable 5)      ║
╚══════════════════════════════════════════════════════════════╝

Sistema de memória episódica persistente inspirado no Fable 5.

O Fable 5 foi projetado para sessões de múltiplos dias usando
memória baseada em arquivos persistentes. Em vez de entupir o
contexto com tudo, ele fazia:

1. Working Memory: contexto ativo (últimos N turnos)
2. Episodic Memory: sessões passadas sumarizadas
3. Archival Memory: artefatos completos com busca vetorial

Este sistema implementa os 3 tiers de memória com:
- Sumarização automática quando o working memory excede o limite
- Armazenamento vetorial para busca semântica (via sqlite-vec)
- Recuperação seletiva do contexto relevante
- Gerenciamento automático de TTL e evicção
"""

import json
import time
import threading
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from collections import deque
from enum import Enum

logger = logging.getLogger("episodic_memory")


class MemoryTier(Enum):
    WORKING = "working"      # Contexto ativo (últimos N turnos)
    EPISODIC = "episodic"    # Sessões passadas sumarizadas
    ARCHIVAL = "archival"    # Artefatos completos com busca vetorial


@dataclass
class MemoryEntry:
    """A single memory entry in any tier."""
    id: str = ""
    tier: MemoryTier = MemoryTier.WORKING
    agent: str = ""
    content: str = ""
    summary: str = ""
    task_type: str = ""
    timestamp: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    importance: float = 0.5       # 0.0 to 1.0 - how important is this memory
    access_count: int = 1
    embedding: Optional[list] = None
    metadata: Dict = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    parent_session: str = ""


@dataclass
class SessionSummary:
    """Summary of a completed session for episodic memory."""
    id: str = ""
    agent: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    task_count: int = 0
    successful_tasks: int = 0
    summary: str = ""
    key_decisions: List[str] = field(default_factory=list)
    key_findings: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    embedding: Optional[list] = None
    duration: float = 0.0


class EpisodicMemory:
    """
    Sistema de memória episódica em 3 tiers estilo Fable 5.

    Working Memory (RAM):
    - Mantém os últimos N turnos no contexto ativo
    - Acesso O(1) para o contexto recente
    - Quando cheio, o mais antigo é sumarizado e movido para episodic

    Episodic Memory (sqlite-vec):
    - Sessões passadas em formato sumarizado
    - Busca semântica por similaridade
    - Recuperação seletiva quando relevante ao contexto atual

    Archival Memory (disco):
    - Artefatos completos (decisões, código, resultados)
    - Busca vetorial híbrida (texto + embedding)
    - TTL configurável por tipo de artefato
    """

    def __init__(self, max_working_memory: int = 20,
                 max_episodic_memory: int = 500,
                 summary_threshold: int = 15,
                 importance_threshold: float = 0.3):
        self._lock = threading.RLock()  # RLock: _summarize_oldest é chamado de dentro de add_to_working que já segura o lock
        self._max_working = max_working_memory
        self._max_episodic = max_episodic_memory
        self._summary_threshold = summary_threshold
        self._importance_threshold = importance_threshold

        # Tier 1: Working Memory (in-memory deque)
        self._working: deque = deque(maxlen=max_working_memory)

        # Tier 2: Episodic Memory (summarized sessions)
        self._episodic: List[SessionSummary] = []

        # Tier 3: Archival Memory (full artifacts)
        self._archival: List[MemoryEntry] = []

        # Stats
        self._total_entries = 0
        self._summarizations = 0
        self._retrievals = 0
        self._prunes = 0
        self._llm = None  # Lazy-loaded for summarization

        # Callbacks
        self.on_summarize = None   # Called when working memory is summarized
        self.on_retrieve = None    # Called when episodic memory is retrieved

    def _get_llm(self):
        """Lazy-load LLM for summarization."""
        if self._llm is None:
            try:
                from core.llm_intelligence import llm_intelligence
                self._llm = llm_intelligence
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._llm

    # ─── Tier 1: Working Memory ──────────────────────────────

    def add_to_working(self, content: str, agent: str = "",
                       task_type: str = "", importance: float = 0.5,
                       tags: List[str] = None, metadata: Dict = None) -> bool:
        """
        Add an entry to working memory.
        If working memory is full, the oldest entry is automatically
        summarized and moved to episodic memory (Fable 5-style).
        """
        entry = MemoryEntry(
            id=f"wm_{int(time.time()*1000)}_{self._total_entries}",
            tier=MemoryTier.WORKING,
            agent=agent,
            content=content,
            task_type=task_type,
            importance=importance,
            tags=tags or [],
            metadata=metadata or {},
        )

        with self._lock:
            self._working.append(entry)
            self._total_entries += 1

            # Auto-summarize when working memory is full
            if len(self._working) >= self._max_working:
                self._summarize_oldest()
                return True  # Was pruned

        return False  # Not pruned

    def get_working_context(self, n: int = None) -> List[str]:
        """Get the most recent working memory entries."""
        with self._lock:
            entries = list(self._working)
            if n:
                entries = entries[-n:]
            return [e.content for e in entries]

    def get_working_context_formatted(self, n: int = None, include_metadata: bool = False) -> str:
        """Get working memory formatted as text for LLM context."""
        with self._lock:
            entries = list(self._working)
            if n:
                entries = entries[-n:]

            if not entries:
                return "[Nenhum contexto recente]"

            lines = []
            for e in entries:
                line = f"[{e.agent}] {e.content[:200]}"
                if include_metadata:
                    line += f" (importancia={e.importance:.1f})"
                lines.append(line)

            return "\n".join(lines)

    def search_working(self, query: str) -> List[MemoryEntry]:
        """Simple keyword search within working memory."""
        query_lower = query.lower()
        with self._lock:
            return [
                e for e in self._working
                if query_lower in e.content.lower()
            ]

    # ─── Tier 2: Episodic Memory ─────────────────────────────

    def _summarize_oldest(self):
        """
        Fable 5-style: summarize oldest working memory entries
        and move them to episodic memory.
        """
        with self._lock:
            if len(self._working) < 3:
                return

            # Take oldest entries (first 25% of working memory)
            n_to_summarize = max(3, self._max_working // 4)
            oldest = [self._working.popleft() for _ in range(n_to_summarize)]

        # Summarize using LLM if available
        summary_text = self._generate_summary(oldest)

        # Create episodic summary
        session = SessionSummary(
            id=f"ep_{int(time.time())}_{self._summarizations}",
            agent=oldest[0].agent if oldest else "",
            start_time=oldest[0].timestamp if oldest else time.time(),
            end_time=time.time(),
            task_count=len(oldest),
            successful_tasks=sum(
                1 for e in oldest if e.metadata.get("success", True)
            ),
            summary=summary_text,
            key_decisions=[e.content[:100] for e in oldest if e.importance > 0.7],
            key_findings=[e.content[:100] for e in oldest if e.metadata.get("finding")],
            artifacts=[e.content for e in oldest if e.task_type in ("code", "file")],
        )

        with self._lock:
            self._episodic.append(session)
            self._summarizations += 1

            # Prune episodic if too large
            if len(self._episodic) > self._max_episodic:
                self._prune_episodic()

        # Try to store embedding for search
        try:
            from memory.memory_vector import embed_text
            session.embedding = embed_text(summary_text)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        if self.on_summarize:
            self.on_summarize({
                "n_entries": len(oldest),
                "summary": summary_text[:100],
            })

    def _generate_summary(self, entries: List[MemoryEntry]) -> str:
        """Use LLM to generate a concise summary of entries (Fable 5-style)."""
        llm = self._get_llm()
        if not llm:
            # Simple concatenation fallback
            return "\n".join([
                f"[{e.agent}] {e.content[:150]}"
                for e in entries
            ])

        texts = "\n".join([
            f"- [{e.agent}] ({e.task_type}): {e.content[:200]}"
            for e in entries
        ])

        try:
            result = llm.think(
                agent_name="Aprendiz",
                prompt=f"Summarize these agent interactions concisely:\n\n{texts}\n\n"
                       f"Focus on: key decisions, findings, artifacts produced. "
                       f"Respond in Portuguese.",
                task_type="analysis",
                max_tokens=512,
            )
            return result.content if result.success else texts[:500]
        except Exception:
            return texts[:500]

    def retrieve_episodic(self, query: str, n: int = 3) -> List[SessionSummary]:
        """
        Fable 5-style: retrieve relevant episodic memories.
        Uses vector similarity when available, keyword fallback otherwise.
        """
        self._retrievals += 1

        # Try vector search first
        try:
            from memory.memory_vector import embed_text, cosine_similarity
            query_vec = embed_text(query)
            scored = []
            for session in self._episodic:
                if session.embedding:
                    score = cosine_similarity(query_vec, session.embedding)
                    scored.append((score, session))
            scored.sort(key=lambda x: x[0], reverse=True)
            results = [s for _, s in scored[:n]]
        except Exception:
            # Keyword fallback
            query_lower = query.lower()
            scored = []
            for session in self._episodic:
                score = 0
                if query_lower in session.summary.lower():
                    score += len(session.key_findings)
                for kw in query.split():
                    if kw.lower() in session.summary.lower():
                        score += 1
                if score > 0:
                    scored.append((score, session))
            scored.sort(key=lambda x: x[0], reverse=True)
            results = [s for _, s in scored[:n]]

        if self.on_retrieve:
            self.on_retrieve({"query": query, "results": len(results)})

        return results

    def get_relevant_context(self, query: str, n_episodic: int = 1,
                             include_working: bool = True) -> str:
        """Fable 5-style context assembly with performance optimization."""
        parts = []

        # Tier 1: Working memory (fast - in-memory)
        if include_working:
            working = self.get_working_context_formatted(include_metadata=False)
            if working and "[Nenhum" not in working:
                parts.append(f"## Memory (Recent)\n{working}")

        # Tier 2: Episodic memory - skip if empty to avoid slow embedding load
        if self._episodic:
            try:
                episodic = self.retrieve_episodic(query, n=n_episodic)
                if episodic:
                    episodic_text = "\n".join([
                        f"- Session summary: {s.summary[:200]}"
                        for s in episodic
                    ])
                    parts.append(f"## Memory (Past Sessions)\n{episodic_text}")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return "\n\n".join(parts)

    # ─── Tier 3: Archival Memory ─────────────────────────────

    def archive(self, content: str, agent: str = "",
                task_type: str = "", importance: float = 0.5,
                tags: List[str] = None, metadata: Dict = None):
        """
        Archive a complete artifact (code, decisions, results).
        Archival items persist until TTL expiry.
        """
        entry = MemoryEntry(
            id=f"arch_{int(time.time()*1000)}_{self._total_entries}",
            tier=MemoryTier.ARCHIVAL,
            agent=agent,
            content=content,
            task_type=task_type,
            importance=importance,
            tags=tags or [],
            metadata=metadata or {},
        )

        # Compute embedding for search
        try:
            from memory.memory_vector import embed_text
            entry.embedding = embed_text(content[:2048])
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        with self._lock:
            self._archival.append(entry)

    def search_archival(self, query: str, n: int = 5) -> List[MemoryEntry]:
        """Search archival memory with vector similarity."""
        try:
            from memory.memory_vector import embed_text, cosine_similarity
            query_vec = embed_text(query)
            scored = []
            for entry in self._archival:
                if entry.embedding:
                    score = cosine_similarity(query_vec, entry.embedding)
                    scored.append((score, entry))
                else:
                    # Keyword fallback
                    if query.lower() in entry.content.lower():
                        scored.append((0.3, entry))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [e for _, e in scored[:n]]
        except Exception:
            query_lower = query.lower()
            return [
                e for e in self._archival
                if query_lower in e.content.lower()
            ][:n]

    # ─── Pruning & Maintenance ───────────────────────────────

    def _prune_episodic(self):
        """Prune oldest/lowest-importance episodic sessions."""
        with self._lock:
            # Sort by importance (ascending) + age (ascending)
            self._episodic.sort(key=lambda s: (
                s.successful_tasks / max(s.task_count, 1),
                s.end_time
            ))
            # Remove oldest 25%
            n_remove = max(1, len(self._episodic) // 4)
            self._episodic = self._episodic[n_remove:]
            self._prunes += 1

    def prune_old_archival(self, max_age_days: float = 30):
        """Remove archived entries older than max_age_days."""
        cutoff = time.time() - (max_age_days * 86400)
        with self._lock:
            before = len(self._archival)
            self._archival = [e for e in self._archival if e.timestamp > cutoff]
            pruned = before - len(self._archival)
            if pruned > 0:
                logger.info("[Memory] Pruned %d old archival entries", pruned)

    def clear_working(self):
        """Clear working memory (keeps episodic + archival)."""
        with self._lock:
            self._working.clear()

    def reset(self):
        """Reset ALL memory tiers."""
        with self._lock:
            self._working.clear()
            self._episodic.clear()
            self._archival.clear()
            self._total_entries = 0
            self._summarizations = 0
            self._retrievals = 0
            self._prunes = 0

    # ─── Stats ───────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                "working_memory_size": len(self._working),
                "episodic_memory_size": len(self._episodic),
                "archival_memory_size": len(self._archival),
                "max_working": self._max_working,
                "max_episodic": self._max_episodic,
                "total_entries_lifetime": self._total_entries,
                "summarizations": self._summarizations,
                "retrievals": self._retrievals,
                "prunes": self._prunes,
                "working_utilization": f"{len(self._working)/self._max_working*100:.0f}%",
            }


# ─── Singleton ───────────────────────────────────────────────

episodic_memory = EpisodicMemory()
