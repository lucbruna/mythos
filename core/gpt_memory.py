"""
╔══════════════════════════════════════════════════════════════╗
║          GPT MEMORY - Persistent Cross-Session Memory       ║
╚══════════════════════════════════════════════════════════════╝

Persistent memory that stores user preferences, facts, project details,
and task state across sessions. Inspired by ChatGPT Memory.
"""

import json
import os
import time
import re
import hashlib
import logging
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from pathlib import Path

import core.config as config

logger = logging.getLogger("gpt_memory")

MEMORY_TYPES = {"preference", "fact", "project", "task", "user_info", "skill", "context"}


@dataclass
class MemoryItem:
    memory_id: str
    key: str
    value: str
    type: str = "fact"
    timestamp: float = 0.0
    updated_at: float = 0.0
    access_count: int = 0
    importance: float = 0.5
    tags: List[str] = field(default_factory=list)
    session_id: str = ""
    source: str = "auto"

    def to_dict(self) -> Dict:
        return {
            "memory_id": self.memory_id,
            "key": self.key,
            "value": self.value[:200],
            "type": self.type,
            "timestamp": self.timestamp,
            "updated_at": self.updated_at,
            "access_count": self.access_count,
            "importance": self.importance,
            "tags": self.tags,
            "source": self.source,
        }


class GPTMemory:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._memories: Dict[str, MemoryItem] = {}
        self._enabled = True
        self._max_items = 500
        self._base_dir = Path(config.DATA_DIR) / "gpt_memory"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._extraction_rules = [
            (re.compile(r"(?:meu nome e|sou|chamo)\s+(\w+)", re.IGNORECASE), "user_name"),
            (re.compile(r"(?:gosto de|prefiro|preferencia)\s+(\w+)", re.IGNORECASE), "preference"),
            (re.compile(r"(?:trabalho com|sou|profissao)\s+(\w+)", re.IGNORECASE), "profession"),
            (re.compile(r"(?:moro em|resido em| cidade)\s+(\w+)", re.IGNORECASE), "location"),
        ]
        self._stats = {
            "total_memories": 0,
            "auto_extracted": 0,
            "recalled": 0,
        }
        self._load_all()

    def _make_id(self, key: str) -> str:
        return f"mem_{hashlib.md5(key.encode()).hexdigest()[:12]}"

    def remember(self, key: str, value: str, mem_type: str = "fact", source: str = "auto", tags: List[str] = None) -> MemoryItem:
        if not self._enabled:
            return None
        if mem_type not in MEMORY_TYPES:
            mem_type = "fact"

        now = time.time()
        mem_id = self._make_id(key)
        existing = self._memories.get(mem_id)

        if existing:
            existing.value = value
            existing.updated_at = now
            existing.access_count += 1
            existing.type = mem_type
            existing.source = source
            if tags:
                existing.tags = list(set(existing.tags + tags))
            result = existing
        else:
            result = MemoryItem(
                memory_id=mem_id,
                key=key,
                value=value,
                type=mem_type,
                timestamp=now,
                updated_at=now,
                tags=tags or [],
                source=source,
            )
            self._memories[mem_id] = result
            self._stats["total_memories"] += 1

        self._prune()
        self._persist()
        logger.debug("Memoria salva: %s = %s", key, value[:50])
        return result

    def recall(self, key: str) -> Optional[str]:
        mem_id = self._make_id(key)
        item = self._memories.get(mem_id)
        if item:
            item.access_count += 1
            self._stats["recalled"] += 1
            return item.value
        return None

    def recall_similar(self, query: str, limit: int = 5) -> List[Dict]:
        q = query.lower()
        scored = []
        for item in self._memories.values():
            score = 0.0
            if q in item.key.lower():
                score += 1.0
            if q in item.value.lower():
                score += 0.5
            if q in " ".join(item.tags).lower():
                score += 0.3
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item.to_dict() for _, item in scored[:limit]]

    def recall_type(self, mem_type: str) -> List[Dict]:
        return [
            item.to_dict()
            for item in self._memories.values()
            if item.type == mem_type
        ]

    def recall_all(self) -> List[Dict]:
        return [item.to_dict() for item in self._memories.values()]

    def forget(self, key: str) -> bool:
        mem_id = self._make_id(key)
        item = self._memories.pop(mem_id, None)
        if item:
            self._persist()
            return True
        return False

    def forget_type(self, mem_type: str) -> int:
        count = 0
        to_remove = [mid for mid, item in self._memories.items() if item.type == mem_type]
        for mid in to_remove:
            self._memories.pop(mid, None)
            count += 1
        if count:
            self._persist()
        return count

    def clear(self):
        self._memories.clear()
        self._persist()
        self._stats["total_memories"] = 0
        logger.info("Todas as memorias foram limpas")

    def extract_from_text(self, text: str, session_id: str = "") -> int:
        extracted = 0
        for pattern, key_template in self._extraction_rules:
            matches = pattern.findall(text)
            for match in matches:
                if len(match) > 2 and len(match) < 50:
                    self.remember(
                        key=f"{key_template}:{match.lower()}",
                        value=match,
                        mem_type="user_info" if key_template != "preference" else "preference",
                        source="auto_extract",
                        tags=[key_template],
                    )
                    extracted += 1
                    self._stats["auto_extracted"] += 1
        return extracted

    def add_custom_rule(self, pattern: str, key_prefix: str):
        self._extraction_rules.append((re.compile(pattern, re.IGNORECASE), key_prefix))

    def get_context_blob(self, max_items: int = 10) -> str:
        items = sorted(
            self._memories.values(),
            key=lambda x: (x.importance, x.access_count, x.updated_at),
            reverse=True,
        )[:max_items]
        if not items:
            return ""
        parts = ["[Memorias persistentes do usuario]"]
        for item in items:
            parts.append(f"- {item.key}: {item.value}")
        return "\n".join(parts)

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def _prune(self):
        if len(self._memories) > self._max_items:
            sorted_items = sorted(
                self._memories.values(),
                key=lambda x: (x.importance, x.access_count, x.updated_at),
                reverse=True,
            )
            for item in sorted_items[self._max_items:]:
                self._memories.pop(item.memory_id, None)

    def _persist(self):
        data = [
            {
                "memory_id": item.memory_id,
                "key": item.key,
                "value": item.value,
                "type": item.type,
                "timestamp": item.timestamp,
                "updated_at": item.updated_at,
                "access_count": item.access_count,
                "importance": item.importance,
                "tags": item.tags,
                "session_id": item.session_id,
                "source": item.source,
            }
            for item in self._memories.values()
        ]
        path = self._base_dir / "memories.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_all(self):
        path = self._base_dir / "memories.json"
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item_data in data:
                    item = MemoryItem(**item_data)
                    self._memories[item.memory_id] = item
                self._stats["total_memories"] = len(self._memories)
                logger.info("Memorias carregadas: %d", len(self._memories))
            except Exception as e:
                logger.warning("Erro ao carregar memorias: %s", e)

    def get_stats(self) -> Dict:
        return dict(self._stats)


gpt_memory = GPTMemory()