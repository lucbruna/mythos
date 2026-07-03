"""
╔══════════════════════════════════════════════════════════════╗
║     MEM0 INTEGRATION - Long-Term Memory for AI Agents        ║
╚══════════════════════════════════════════════════════════════╝

Mem0-style memory layer com:
- Memórias episódicas (interações passadas)
- Memórias semânticas (conhecimento geral)
- Memórias procedurais (padrões de comportamento)
- Busca por similaridade semântica
- Consolidação automática (HippoRAG 2 style)
- Perfil de preferências do usuário
- Esquecimento gradual (decay temporal)

Inspirado no Mem0 (popular agent memory layer 2026).
"""

import time
import json
import math
import random
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Try to import available embedding backends
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# SentenceTransformers import is lazy (inside _init_embeddings)
# to avoid loading PyTorch until embeddings are actually needed.


@dataclass
class MemoryItem:
    """A single memory item with metadata."""
    id: str
    content: str
    memory_type: str = "episodic"  # episodic, semantic, procedural
    importance: float = 0.5  # 0-1 importance score
    strength: float = 1.0  # Recall strength (decays over time)
    embedding: Optional[List[float]] = None
    tags: List[str] = field(default_factory=list)
    source: str = ""  # What created this memory
    context: Dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    consolidated: bool = False


@dataclass
class UserPreference:
    """Learned user preferences."""
    key: str
    value: Any
    confidence: float = 0.5
    source: str = ""  # How this preference was learned
    last_updated: float = field(default_factory=time.time)
    examples: List[str] = field(default_factory=list)


@dataclass
class MemoryConfig:
    """Configuration for the memory system."""
    enable_embeddings: bool = True
    embedding_model: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.6
    max_memories: int = 10000
    max_context_memories: int = 10
    consolidation_interval: int = 100  # New memories between consolidations
    decay_rate: float = 0.95  # Daily decay multiplier
    importance_decay: float = 0.1  # How much importance affects decay
    enable_hipporag: bool = True  # HippoRAG 2 style personalized PageRank


class MemoryStore:
    """
    Core memory storage with semantic search capabilities.
    Stores memories with embeddings for similarity-based retrieval.
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        self.config = config or MemoryConfig()
        self._lock = threading.RLock()
        self._memories: Dict[str, MemoryItem] = {}
        self._preferences: Dict[str, UserPreference] = {}
        self._tag_index: Dict[str, List[str]] = defaultdict(list)
        self._model = None
        self._stats = {
            "total_memories": 0,
            "episodic": 0,
            "semantic": 0,
            "procedural": 0,
            "consolidations": 0,
            "avg_recall_time_ms": 0,
            "total_recalls": 0,
        }
        self._consolidation_counter = 0

        # HippoRAG 2-style graph
        self._knowledge_graph: Dict[str, Dict[str, float]] = defaultdict(dict)

        # Initialize embedding model if available
        self._init_embeddings()

    def _init_embeddings(self):
        """Initialize the embedding model (lazy import to avoid PyTorch overhead)."""
        if not self.config.enable_embeddings:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.config.embedding_model)
            logger.info("Embedding model loaded: %s", self.config.embedding_model)
        except ImportError:
            logger.info("sentence-transformers not available, using keyword search")
            self._model = None
        except Exception as e:
            logger.warning("Failed to load embedding model: %s", e)
            self._model = None

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding vector for text."""
        if self._model is not None:
            try:
                emb = self._model.encode(text)
                if HAS_NUMPY:
                    return emb.tolist()
                return emb
            except Exception as e:
                logger.warning("Embedding failed: %s", e)
        return None

    def _compute_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if not HAS_NUMPY:
            # Manual cosine similarity
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(y * y for y in b))
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return dot / (norm_a * norm_b)
        
        a_arr = np.array(a)
        b_arr = np.array(b)
        dot = np.dot(a_arr, b_arr)
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        return float(dot / norm) if norm > 0 else 0.0

    def add(self, content: str, memory_type: str = "episodic",
            importance: float = 0.5, tags: List[str] = None,
            source: str = "", context: Dict = None) -> MemoryItem:
        """Add a new memory."""
        memory_id = hashlib.md5(
            f"{content}{time.time()}{random.random()}".encode()
        ).hexdigest()[:16]

        embedding = self._get_embedding(content) if self.config.enable_embeddings else None

        memory = MemoryItem(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            embedding=embedding,
            tags=tags or [],
            source=source,
            context=context or {},
        )

        with self._lock:
            # Evict if over limit
            if len(self._memories) >= self.config.max_memories:
                self._evict_oldest()

            self._memories[memory_id] = memory
            self._stats["total_memories"] = len(self._memories)
            self._stats[memory_type] = self._stats.get(memory_type, 0) + 1

            # Update tag index
            for tag in memory.tags:
                self._tag_index[tag].append(memory_id)

            # Update HippoRAG knowledge graph
            if self.config.enable_hipporag:
                self._update_graph(memory)

            # Trigger consolidation periodically
            self._consolidation_counter += 1
            if self._consolidation_counter >= self.config.consolidation_interval:
                self._consolidate()

        return memory

    def recall(self, query: str, k: int = 5, memory_type: str = None,
               min_importance: float = 0.0) -> List[MemoryItem]:
        """
        Recall memories similar to query.
        
        Args:
            query: Search query
            k: Number of results
            memory_type: Optional filter by type
            min_importance: Minimum importance threshold
            
        Returns:
            List of matching memories sorted by relevance
        """
        start = time.time()
        query_embedding = self._get_embedding(query) if self.config.enable_embeddings else None

        with self._lock:
            candidates = list(self._memories.values())

            # Apply filters
            if memory_type:
                candidates = [m for m in candidates if m.memory_type == memory_type]
            if min_importance > 0:
                candidates = [m for m in candidates if m.importance >= min_importance]

            if not candidates:
                return []

            # Score by similarity
            scored = []
            for memory in candidates:
                score = 0.0

                # Embedding similarity
                if query_embedding is not None and memory.embedding is not None:
                    score += self._compute_similarity(query_embedding, memory.embedding)

                # Keyword fallback / boost
                query_lower = query.lower()
                content_lower = memory.content.lower()
                keyword_matches = sum(1 for word in query_lower.split()
                                      if word in content_lower)
                score += keyword_matches * 0.05

                # Boost by importance
                score += memory.importance * 0.1

                # Boost by recency
                hours_old = (time.time() - memory.created_at) / 3600
                recency_boost = max(0, 1.0 - hours_old / 720)  # 30 days decay
                score += recency_boost * 0.1

                # Boost by access frequency
                access_boost = min(0.1, memory.access_count * 0.01)
                score += access_boost

                scored.append((score, memory))

            # Sort by score
            scored.sort(key=lambda x: x[0], reverse=True)

            # Update access stats
            result = []
            for score, memory in scored[:k]:
                memory.last_accessed = time.time()
                memory.access_count += 1
                result.append(memory)

            # Update stats
            elapsed = (time.time() - start) * 1000
            self._stats["total_recalls"] += 1
            total = self._stats["total_recalls"]
            avg = self._stats["avg_recall_time_ms"]
            self._stats["avg_recall_time_ms"] = avg + (elapsed - avg) / total

        return result

    def recall_by_tags(self, tags: List[str], k: int = 10) -> List[MemoryItem]:
        """Recall memories by tags."""
        with self._lock:
            memory_ids = set()
            for tag in tags:
                memory_ids.update(self._tag_index.get(tag, []))
            
            memories = []
            for mid in memory_ids:
                memory = self._memories.get(mid)
                if memory:
                    memory.last_accessed = time.time()
                    memory.access_count += 1
                    memories.append(memory)

            # Sort by importance and recency
            memories.sort(
                key=lambda m: (m.importance, m.created_at),
                reverse=True
            )
            return memories[:k]

    def get_context(self, query: str, k: int = 5) -> List[Dict]:
        """
        Get context memories formatted for LLM prompts.
        Returns memories formatted as a context string.
        """
        memories = self.recall(query, k=k)
        return [
            {
                "content": m.content,
                "type": m.memory_type,
                "importance": m.importance,
                "tags": m.tags,
                "age_hours": round((time.time() - m.created_at) / 3600, 1),
            }
            for m in memories
        ]

    def get_context_string(self, query: str, k: int = 5) -> str:
        """Get context as a formatted string for LLM prompts."""
        memories = self.recall(query, k=k)
        if not memories:
            return ""

        parts = ["Relevant memories from previous interactions:"]
        for m in memories:
            age = (time.time() - m.created_at) / 3600
            age_str = f"{age:.1f}h" if age < 24 else f"{age/24:.1f}d"
            parts.append(f"- [{m.memory_type}] ({age_str} ago) {m.content[:200]}")
        return "\n".join(parts)

    def learn_preference(self, key: str, value: Any, confidence: float = 0.5,
                         source: str = "") -> UserPreference:
        """Learn or update a user preference."""
        with self._lock:
            if key in self._preferences:
                pref = self._preferences[key]
                # Weighted update
                old_weight = pref.confidence / (pref.confidence + confidence)
                new_weight = confidence / (pref.confidence + confidence)
                if isinstance(pref.value, (int, float)) and isinstance(value, (int, float)):
                    pref.value = pref.value * old_weight + value * new_weight
                else:
                    pref.value = value
                pref.confidence = min(1.0, pref.confidence + confidence * 0.3)
                pref.last_updated = time.time()
                pref.examples.append(f"{key}={value}")
                pref.examples = pref.examples[-20:]
            else:
                pref = UserPreference(
                    key=key, value=value,
                    confidence=confidence,
                    source=source,
                )
                self._preferences[key] = pref

            return pref

    def get_preferences(self, min_confidence: float = 0.0) -> Dict[str, Any]:
        """Get all learned preferences with optional confidence filter."""
        return {
            p.key: p.value
            for p in self._preferences.values()
            if p.confidence >= min_confidence
        }

    def get_preference(self, key: str, default: Any = None) -> Any:
        """Get a specific preference value."""
        pref = self._preferences.get(key)
        return pref.value if pref else default

    def _evict_oldest(self):
        """Evict the oldest, least important memories."""
        oldest = min(
            self._memories.values(),
            key=lambda m: (m.importance * 0.4 + m.strength * 0.3 +
                          (1.0 - (time.time() - m.created_at) / 86400) * 0.3)
        )
        # Remove from tag index
        for tag in oldest.tags:
            if tag in self._tag_index:
                self._tag_index[tag] = [m for m in self._tag_index[tag] if m != oldest.id]
        del self._memories[oldest.id]

    def _consolidate(self):
        """
        Consolidate similar memories (HippoRAG 2 style).
        Merges highly similar episodic memories into semantic ones.
        """
        with self._lock:
            self._consolidation_counter = 0
            memories = list(self._memories.values())

            if len(memories) < 5:
                return

            # Group by similarity
            groups = []
            processed = set()

            for i, m1 in enumerate(memories):
                if m1.id in processed:
                    continue
                group = [m1]
                processed.add(m1.id)

                for j, m2 in enumerate(memories[i + 1:], i + 1):
                    if m2.id in processed:
                        continue
                    if (m1.embedding is not None and m2.embedding is not None):
                        sim = self._compute_similarity(m1.embedding, m2.embedding)
                        if sim > 0.85:  # High similarity threshold
                            group.append(m2)
                            processed.add(m2.id)

                if len(group) > 1:
                    groups.append(group)

            # Merge groups into consolidated memories
            for group in groups:
                if not group:
                    continue

                # Create consolidated memory
                combined = " ".join(m.content for m in group)
                avg_importance = sum(m.importance for m in group) / len(group)
                all_tags = list(set(t for m in group for t in m.tags))

                consolidated = self.add(
                    content=f"[CONSOLIDATED] {combined[:500]}",
                    memory_type="semantic",
                    importance=min(1.0, avg_importance + 0.1),
                    tags=all_tags,
                    source="memory_consolidation",
                    context={
                        "source_ids": [m.id for m in group],
                        "source_count": len(group),
                    },
                )
                consolidated.consolidated = True

                # Mark source memories as consolidated
                for m in group:
                    m.consolidated = True
                    m.strength *= 0.5  # Reduce strength of source memories

            self._stats["consolidations"] += 1

    def _update_graph(self, memory: MemoryItem):
        """Update HippoRAG 2-style knowledge graph connections."""
        if not memory.embedding:
            return

        # Connect to most similar memories
        similarities = []
        for mid, existing in self._memories.items():
            if mid == memory.id or existing.embedding is None:
                continue
            sim = self._compute_similarity(memory.embedding, existing.embedding)
            if sim > 0.5:
                similarities.append((mid, sim))

        # Top 5 connections
        similarities.sort(key=lambda x: x[1], reverse=True)
        for mid, sim in similarities[:5]:
            self._knowledge_graph[memory.id][mid] = sim
            self._knowledge_graph[mid][memory.id] = sim

    def decay_memories(self):
        """Apply temporal decay to all memories (daily maintenance)."""
        with self._lock:
            for memory in self._memories.values():
                days_old = (time.time() - memory.created_at) / 86400
                decay = self.config.decay_rate ** days_old
                importance_boost = memory.importance * self.config.importance_decay
                memory.strength = min(1.0, memory.strength * decay + importance_boost)

    def get_statistics(self) -> Dict:
        with self._lock:
            active = sum(1 for m in self._memories.values() if m.strength > 0.3)
            return {
                **dict(self._stats),
                "active_memories": active,
                "decayed_memories": len(self._memories) - active,
                "knowledge_graph_edges": sum(len(v) for v in self._knowledge_graph.values()),
                "preferences_learned": len(self._preferences),
                "consolidated_memories": sum(1 for m in self._memories.values() if m.consolidated),
            }


class AgentMemory:
    """
    High-level agent memory integrating episodic, semantic, and procedural memory.
    This is the main interface for AI agents to use the memory system.
    """

    def __init__(self, agent_name: str = "default", config: Optional[MemoryConfig] = None):
        self.agent_name = agent_name
        self.store = MemoryStore(config)
        self._lock = threading.RLock()
        self._session_memories: List[str] = []
        self._current_session_id = hashlib.md5(
            f"{agent_name}{time.time()}".encode()
        ).hexdigest()[:12]

    def remember(self, content: str, importance: float = 0.5,
                 tags: List[str] = None, source: str = "") -> MemoryItem:
        """Store a memory from the current session."""
        memory = self.store.add(
            content=content,
            memory_type="episodic",
            importance=importance,
            tags=tags or [],
            source=source or self.agent_name,
            context={"session_id": self._current_session_id},
        )
        with self._lock:
            self._session_memories.append(memory.id)
        return memory

    def remember_fact(self, fact: str, importance: float = 0.7,
                      tags: List[str] = None) -> MemoryItem:
        """Store a factual/semantic memory."""
        return self.store.add(
            content=fact,
            memory_type="semantic",
            importance=importance,
            tags=tags or ["fact"],
            source=self.agent_name,
        )

    def remember_pattern(self, pattern: str, context: Dict = None) -> MemoryItem:
        """Store a procedural pattern (how to do something)."""
        return self.store.add(
            content=pattern,
            memory_type="procedural",
            importance=0.8,
            tags=["pattern", "procedure"],
            source=self.agent_name,
            context=context or {},
        )

    def recall(self, query: str, k: int = 5) -> List[MemoryItem]:
        """Recall relevant memories."""
        return self.store.recall(query, k=k)

    def recall_recent(self, k: int = 5) -> List[MemoryItem]:
        """Recall most recent memories."""
        with self._lock:
            recent = [
                self.store._memories[mid]
                for mid in self._session_memories[-k:]
                if mid in self.store._memories
            ]
            return recent

    def get_context(self, query: str, k: int = 5) -> str:
        """Get context string for LLM prompt augmentation."""
        return self.store.get_context_string(query, k=k)

    def learn_user_preference(self, key: str, value: Any,
                               confidence: float = 0.5) -> UserPreference:
        """Learn a user preference."""
        return self.store.learn_preference(key, value, confidence, source=self.agent_name)

    def end_session(self):
        """End the current session and consolidate memories."""
        self.store._consolidate()
        logger.info("Session %s ended with %d memories",
                     self._current_session_id, len(self._session_memories))

    def get_statistics(self) -> Dict:
        return {
            "agent": self.agent_name,
            "session_id": self._current_session_id,
            "session_memories": len(self._session_memories),
            "store": self.store.get_statistics(),
        }


class MemoryOrchestrator:
    """
    Central orchestrator for all agent memories.
    Manages multiple AgentMemory instances and provides unified access.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._agents: Dict[str, AgentMemory] = {}
        self._default_config = MemoryConfig()

    def get_agent_memory(self, agent_name: str = "default") -> AgentMemory:
        """Get or create an AgentMemory for a specific agent."""
        with self._lock:
            if agent_name not in self._agents:
                self._agents[agent_name] = AgentMemory(agent_name, self._default_config)
            return self._agents[agent_name]

    def global_recall(self, query: str, k: int = 3) -> List[Dict]:
        """Search across all agent memories."""
        results = []
        for name, agent in self._agents.items():
            memories = agent.recall(query, k=k)
            for m in memories:
                results.append({
                    "agent": name,
                    "content": m.content,
                    "type": m.memory_type,
                    "importance": m.importance,
                    "age_hours": round((time.time() - m.created_at) / 3600, 1),
                })
        results.sort(key=lambda r: r["importance"], reverse=True)
        return results[:k]

    def run_daily_maintenance(self):
        """Run daily memory maintenance across all agents."""
        logger.info("=== DAILY MEMORY MAINTENANCE ===")
        for name, agent in self._agents.items():
            agent.store.decay_memories()
            agent.store._consolidate()
            stats = agent.get_statistics()
            logger.info("Agent %s: %d memories, %d preferences",
                        name, stats["store"]["total_memories"],
                        stats["store"]["preferences_learned"])

    def get_statistics(self) -> Dict:
        with self._lock:
            agent_stats = {}
            total_memories = 0
            total_preferences = 0
            for name, agent in self._agents.items():
                stats = agent.get_statistics()
                agent_stats[name] = stats["store"]
                total_memories += stats["store"]["total_memories"]
                total_preferences += stats["store"]["preferences_learned"]

            return {
                "active_agents": len(self._agents),
                "total_memories": total_memories,
                "total_preferences": total_preferences,
                "agents": agent_stats,
            }


def get_memory(agent_name: str = "default") -> AgentMemory:
    """Get or create an AgentMemory instance."""
    return memory_orchestrator.get_agent_memory(agent_name)


# Singleton
memory_orchestrator = MemoryOrchestrator()
