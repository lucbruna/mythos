"""
    Enhanced Long-Term Memory - HippoRAG 2 / MemGraphRAG / MemoryLLM patterns

    HippoRAG 2: Knowledge graph with LLM-extracted entities + personalized PageRank
    MemGraphRAG: Temporal knowledge graphs with memory consolidation
    MemoryLLM: Self-aware memory with automatic summarization
    Zep: Temporal knowledge graph with entity resolution
"""

import time
import json
import math
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

logger = logging.getLogger(__name__)


class MemoryType(Enum):
    EPISODIC = "episodic"       # Specific events/experiences
    SEMANTIC = "semantic"       # Facts and knowledge
    PROCEDURAL = "procedural"   # How to do things
    TEMPORAL = "temporal"       # Time-aware memories
    SOCIAL = "social"           # People/relationship memories
    EMOTIONAL = "emotional"     # Emotional associations


class MemoryConsolidation(Enum):
    FREQUENCY = "frequency"     # Consolidate by access frequency
    RECENCY = "recency"         # Consolidate by recency
    RELEVANCE = "relevance"     # Consolidate by semantic relevance
    EMOTIONAL = "emotional"     # Consolidate by emotional intensity
    HIPPOCAMPAL = "hippocampal" # HippoRAG2: personalized PageRank


@dataclass
class MemoryEntry:
    id: str = ""
    content: str = ""
    memory_type: MemoryType = MemoryType.EPISODIC
    timestamp: float = 0.0
    importance: float = 0.5
    access_count: int = 0
    last_accessed: float = 0.0
    emotional_valence: float = 0.0
    source: str = ""
    entities: List[str] = field(default_factory=list)
    relations: List[Tuple[str, str, str]] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    consolidated: bool = False

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content[:500],
            "type": self.memory_type.value,
            "importance": round(self.importance, 3),
            "access_count": self.access_count,
            "emotional_valence": round(self.emotional_valence, 3),
            "entities": self.entities[:10],
            "consolidated": self.consolidated,
        }


@dataclass
class TemporalEdge:
    source: str = ""
    target: str = ""
    relation: str = ""
    timestamp: float = 0.0
    weight: float = 1.0
    valid_from: float = 0.0
    valid_until: float = float('inf')
    confidence: float = 0.9


@dataclass
class HippoRAGConfig:
    max_memories: int = 10000
    consolidation_threshold: float = 0.6
    pagerank_damping: float = 0.85
    pagerank_iterations: int = 20
    entity_extraction_enabled: bool = True
    temporal_awareness: bool = True
    emotion_tracking: bool = True
    max_entities_per_memory: int = 10
    similarity_threshold: float = 0.7
    consolidation_method: MemoryConsolidation = MemoryConsolidation.HIPPOCAMPAL


class HippoRAG2Engine:
    """HippoRAG 2: Knowledge graph + personalized PageRank for memory retrieval."""

    def __init__(self, config: HippoRAGConfig = None):
        self.config = config or HippoRAGConfig()
        self._lock = threading.RLock()
        self._memories: Dict[str, MemoryEntry] = {}
        self._entity_index: Dict[str, Set[str]] = defaultdict(set)
        self._temporal_edges: List[TemporalEdge] = []
        self._page_rank_cache: Dict[str, float] = {}
        self._stats = {
            "total_memories": 0,
            "total_entities": 0,
            "total_edges": 0,
            "consolidations": 0,
            "retrievals": 0,
        }

    def add_memory(self, content: str, memory_type: MemoryType = MemoryType.EPISODIC,
                   importance: float = 0.5, entities: List[str] = None,
                   relations: List[Tuple[str, str, str]] = None,
                   emotional_valence: float = 0.0,
                   embedding: List[float] = None) -> MemoryEntry:
        memory_id = hashlib.md5(f"{content}{time.time()}".encode()).hexdigest()[:12]

        entry = MemoryEntry(
            id=memory_id, content=content, memory_type=memory_type,
            timestamp=time.time(), importance=importance,
            last_accessed=time.time(), emotional_valence=emotional_valence,
            entities=entities or [], relations=relations or [],
            embedding=embedding or [],
        )

        with self._lock:
            self._memories[memory_id] = entry
            self._stats["total_memories"] += 1

            for entity in entry.entities:
                self._entity_index[entity.lower()].add(memory_id)
                self._stats["total_entities"] = len(self._entity_index)

            for src, rel, tgt in entry.relations:
                edge = TemporalEdge(source=src, target=tgt, relation=rel,
                                    timestamp=entry.timestamp, weight=entry.importance)
                self._temporal_edges.append(edge)
                self._stats["total_edges"] = len(self._temporal_edges)

            if len(self._memories) > self.config.max_memories:
                self._consolidate_memories()

        return entry

    def retrieve(self, query: str, top_k: int = 5,
                 memory_types: List[MemoryType] = None) -> List[MemoryEntry]:
        with self._lock:
            candidates = list(self._memories.values())

        if memory_types:
            candidates = [m for m in candidates if m.memory_type in memory_types]

        query_words = set(query.lower().split())
        scored = []
        for m in candidates:
            score = 0.0
            content_words = set(m.content.lower().split())
            overlap = len(query_words & content_words)
            score += overlap * 0.1
            score += m.importance * 0.2
            score += m.access_count * 0.05
            time_decay = 1.0 / (1.0 + (time.time() - m.timestamp) / 86400)
            score += time_decay * 0.15
            if m.emotional_valence != 0:
                score += abs(m.emotional_valence) * 0.1
            entity_match = sum(1 for e in m.entities if e.lower() in query.lower())
            score += entity_match * 0.3

            if score > 0:
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, m in scored[:top_k]:
            m.access_count += 1
            m.last_accessed = time.time()
            results.append(m)

        self._stats["retrievals"] += 1
        return results

    def personalized_pagerank(self, seed_entities: List[str]) -> Dict[str, float]:
        if not seed_entities:
            return {}

        entity_scores = {e: 0.0 for e in self._entity_index.keys()}
        for seed in seed_entities:
            if seed.lower() in entity_scores:
                entity_scores[seed.lower()] = 1.0

        damping = self.config.pagerank_damping
        for _ in range(self.config.pagerank_iterations):
            new_scores = {}
            for entity in entity_scores:
                incoming = 0.0
                for edge in self._temporal_edges:
                    if edge.target.lower() == entity:
                        src = edge.source.lower()
                        if src in entity_scores and entity_scores[src] > 0:
                            out_degree = sum(1 for e in self._temporal_edges
                                             if e.source.lower() == src)
                            if out_degree > 0:
                                incoming += entity_scores[src] * edge.weight / out_degree

                new_scores[entity] = (1 - damping) / len(entity_scores) + damping * incoming
            entity_scores = new_scores

        return dict(sorted(entity_scores.items(), key=lambda x: -x[1])[:20])

    def get_entity_context(self, entity: str, depth: int = 2) -> Dict:
        entity_lower = entity.lower()
        memory_ids = self._entity_index.get(entity_lower, set())
        memories = [self._memories[mid] for mid in memory_ids if mid in self._memories]

        connected_entities = set()
        for edge in self._temporal_edges:
            if edge.source.lower() == entity_lower:
                connected_entities.add(edge.target.lower())
            if edge.target.lower() == entity_lower:
                connected_entities.add(edge.source.lower())

        return {
            "entity": entity,
            "memory_count": len(memories),
            "connected_entities": list(connected_entities)[:20],
            "recent_memories": [m.to_dict() for m in sorted(memories, key=lambda x: -x.timestamp)[:5]],
        }

    def _consolidate_memories(self):
        with self._lock:
            all_memories = list(self._memories.values())
            all_memories.sort(key=lambda m: (
                m.importance * 0.4 +
                m.access_count * 0.001 +
                abs(m.emotional_valence) * 0.2 +
                (1.0 / (1.0 + (time.time() - m.timestamp) / 86400)) * 0.4
            ), reverse=True)

            keep_count = int(self.config.max_memories * 0.8)
            keep_ids = {m.id for m in all_memories[:keep_count]}
            removed = 0
            for mid in list(self._memories.keys()):
                if mid not in keep_ids:
                    del self._memories[mid]
                    removed += 1

            self._stats["consolidations"] += 1
            logger.info("Consolidated memories: kept %d, removed %d", keep_count, removed)

    def get_statistics(self) -> Dict:
        with self._lock:
            type_counts = defaultdict(int)
            for m in self._memories.values():
                type_counts[m.memory_type.value] += 1
            return {
                "total_memories": self._stats["total_memories"],
                "total_entities": self._stats["total_entities"],
                "total_edges": self._stats["total_edges"],
                "consolidations": self._stats["consolidations"],
                "retrievals": self._stats["retrievals"],
                "memory_types": dict(type_counts),
                "active_entities": len(self._entity_index),
            }


@dataclass
class MemoryLLMConfig:
    max_working_memory: int = 20
    max_archival_memory: int = 10000
    auto_summarize_threshold: int = 100
    summary_window: int = 10
    self_edit_enabled: bool = True
    recall_weight: float = 0.3
    importance_weight: float = 0.4
    recency_weight: float = 0.3


class MemoryLLMEngine:
    """MemoryLLM: Self-aware memory with automatic summarization (MemGPT-style)."""

    def __init__(self, config: MemoryLLMConfig = None):
        self.config = config or MemoryLLMConfig()
        self._lock = threading.RLock()
        self._working_memory: List[MemoryEntry] = []
        self._archival_memory: List[MemoryEntry] = []
        self._summaries: List[str] = []
        self._stats = {
            "working_memory_size": 0,
            "archival_memory_size": 0,
            "total_summaries": 0,
            "self_edits": 0,
            "recalls": 0,
        }

    def insert(self, content: str, memory_type: MemoryType = MemoryType.EPISODIC,
               importance: float = 0.5) -> MemoryEntry:
        entry = MemoryEntry(
            id=hashlib.md5(f"{content}{time.time()}".encode()).hexdigest()[:12],
            content=content,
            memory_type=memory_type,
            timestamp=time.time(),
            importance=importance,
            last_accessed=time.time(),
        )

        with self._lock:
            self._working_memory.append(entry)
            self._stats["working_memory_size"] = len(self._working_memory)

            if len(self._working_memory) > self.config.max_working_memory:
                overflow = self._working_memory.pop(0)
                self._archival_memory.append(overflow)
                self._stats["archival_memory_size"] = len(self._archival_memory)

            if len(self._archival_memory) > self.config.max_archival_memory:
                self._auto_summarize()

        return entry

    def recall(self, query: str, top_k: int = 5) -> List[MemoryEntry]:
        with self._lock:
            all_memories = self._working_memory + self._archival_memory

        query_words = set(query.lower().split())
        scored = []
        for m in all_memories:
            content_words = set(m.content.lower().split())
            overlap = len(query_words & content_words)
            score = (
                overlap * self.config.recall_weight +
                m.importance * self.config.importance_weight +
                (1.0 / (1.0 + (time.time() - m.timestamp) / 86400)) * self.config.recency_weight
            )
            if score > 0:
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, m in scored[:top_k]:
            m.access_count += 1
            m.last_accessed = time.time()
            results.append(m)

        self._stats["recalls"] += 1
        return results

    def self_edit(self, memory_id: str, new_content: str) -> bool:
        if not self.config.self_edit_enabled:
            return False

        with self._lock:
            for m in self._working_memory:
                if m.id == memory_id:
                    m.content = new_content
                    m.last_accessed = time.time()
                    self._stats["self_edits"] += 1
                    return True
            for m in self._archival_memory:
                if m.id == memory_id:
                    m.content = new_content
                    m.last_accessed = time.time()
                    self._stats["self_edits"] += 1
                    return True
        return False

    def _auto_summarize(self):
        if len(self._archival_memory) < self.config.auto_summarize_threshold:
            return

        batch = self._archival_memory[:self.config.summary_window]
        summary_parts = [m.content[:200] for m in batch]
        summary = " | ".join(summary_parts)
        self._summaries.append(summary)

        self._archival_memory = self._archival_memory[self.config.summary_window:]
        self._stats["total_summaries"] = len(self._summaries)
        self._stats["archival_memory_size"] = len(self._archival_memory)

    def get_context_window(self) -> str:
        with self._lock:
            recent = self._working_memory[-5:]
            context_parts = [m.content[:200] for m in recent]
            if self._summaries:
                context_parts.append(f"[{len(self._summaries)} summaries available]")
            return "\n".join(context_parts)

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "working_memory_size": len(self._working_memory),
                "archival_memory_size": len(self._archival_memory),
            }


@dataclass
class ZepConfig:
    max_entities: int = 1000
    max_relations: int = 5000
    entity_resolution_threshold: float = 0.85
    temporal_decay_rate: float = 0.01
    fact_extraction_enabled: bool = True
    user_memory_enabled: bool = True


class ZepEngine:
    """Zep: Temporal knowledge graph with entity resolution and fact extraction."""

    def __init__(self, config: ZepConfig = None):
        self.config = config or ZepConfig()
        self._lock = threading.RLock()
        self._entities: Dict[str, Dict] = {}
        self._facts: List[Dict] = []
        self._temporal_edges: List[TemporalEdge] = []
        self._stats = {
            "total_entities": 0,
            "total_facts": 0,
            "total_edges": 0,
            "entity_merges": 0,
        }

    def add_entity(self, name: str, entity_type: str = "unknown",
                   properties: Dict = None) -> str:
        name_lower = name.lower()
        with self._lock:
            for eid, ent in self._entities.items():
                if self._entity_similarity(name_lower, ent["name"]) > self.config.entity_resolution_threshold:
                    ent["mention_count"] = ent.get("mention_count", 0) + 1
                    self._stats["entity_merges"] += 1
                    return eid

            eid = hashlib.md5(name_lower.encode()).hexdigest()[:10]
            self._entities[eid] = {
                "id": eid,
                "name": name,
                "type": entity_type,
                "properties": properties or {},
                "created_at": time.time(),
                "mention_count": 1,
            }
            self._stats["total_entities"] = len(self._entities)
            return eid

    def add_fact(self, subject: str, predicate: str, obj: str,
                 confidence: float = 0.9) -> None:
        with self._lock:
            self._facts.append({
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "confidence": confidence,
                "timestamp": time.time(),
            })
            self._stats["total_facts"] = len(self._facts)

            src_id = self.add_entity(subject)
            tgt_id = self.add_entity(obj)
            edge = TemporalEdge(
                source=src_id, target=tgt_id, relation=predicate,
                timestamp=time.time(), confidence=confidence,
            )
            self._temporal_edges.append(edge)
            self._stats["total_edges"] = len(self._temporal_edges)

    def search_facts(self, query: str, top_k: int = 10) -> List[Dict]:
        query_lower = query.lower()
        scored = []
        for fact in self._facts:
            score = 0.0
            if query_lower in fact["subject"].lower():
                score += 0.4
            if query_lower in fact["predicate"].lower():
                score += 0.3
            if query_lower in fact["object"].lower():
                score += 0.4
            time_decay = 1.0 / (1.0 + self.config.temporal_decay_rate * (time.time() - fact["timestamp"]))
            score *= time_decay
            if score > 0:
                scored.append((score, fact))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:top_k]]

    def get_entity_context(self, entity_name: str) -> Dict:
        entity_lower = entity_name.lower()
        with self._lock:
            for eid, ent in self._entities.items():
                if ent["name"].lower() == entity_lower:
                    related_facts = [
                        f for f in self._facts
                        if entity_lower in f["subject"].lower() or entity_lower in f["object"].lower()
                    ]
                    return {
                        "entity": ent,
                        "facts": related_facts[:20],
                        "fact_count": len(related_facts),
                    }
        return {"entity": None, "facts": [], "fact_count": 0}

    @staticmethod
    def _entity_similarity(a: str, b: str) -> float:
        if a == b:
            return 1.0
        a_words = set(a.split())
        b_words = set(b.split())
        if not a_words or not b_words:
            return 0.0
        intersection = len(a_words & b_words)
        union = len(a_words | b_words)
        return intersection / union if union > 0 else 0.0

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "active_entities": len(self._entities),
            }


memory_llm = MemoryLLMEngine()
hippo_rag = HippoRAG2Engine()
zep_engine = ZepEngine()
