"""
╔══════════════════════════════════════════════════════════════╗
║   CODEX CONTEXT - Context Compaction & Caching (Clone)      ║
╚══════════════════════════════════════════════════════════════╝

Clone do sistema de gerenciamento de contexto do OpenAI Codex:
- Compaction automatico quando limite excedido (auto_compact_limit)
- Prompt caching (cached input tokens a ~10% do custo)
- Two-phase memory: extracao IA + consolidacao
- Perfil de modelo para diferentes tarefas
"""

import time
import json
import logging
import hashlib
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import OrderedDict

logger = logging.getLogger("codex_context")


@dataclass
class CompactedEntry:
    """Entrada de contexto compactado."""
    summary: str
    original_length: int
    compressed_length: int
    turn_count: int
    created_at: float = field(default_factory=time.time)
    encrypted_content: str = ""  # Simula o encrypted_content do /responses/compact


class ContextCompactor:
    """
    Compactor de contexto automatico (clone do auto_compact_limit do Codex).
    Quando o numero de turns excede o limite, compacta historico antigo.
    """

    def __init__(self, auto_compact_limit: int = 10, target_ratio: float = 0.3):
        self.auto_compact_limit = auto_compact_limit
        self.target_ratio = target_ratio
        self._compacted: List[CompactedEntry] = []

    def should_compact(self, turn_count: int, token_count: int) -> bool:
        return turn_count > self.auto_compact_limit or token_count > 8000

    def compact(self, turns: List[Dict]) -> Tuple[List[Dict], List[CompactedEntry]]:
        """Compacta turns antigas em sumarios."""
        if not self.should_compact(len(turns), sum(t.get("tokens", 0) for t in turns)):
            return turns, []

        keep_count = max(3, int(len(turns) * self.target_ratio))
        compact_candidates = turns[:-keep_count]
        keep = turns[-keep_count:]

        entries = []
        for t in compact_candidates:
            content = t.get("content", "")
            entry = CompactedEntry(
                summary=self._summarize(content),
                original_length=len(content),
                compressed_length=len(self._summarize(content)),
                turn_count=1,
                encrypted_content=self._encrypt(content),
            )
            entries.append(entry)
            self._compacted.append(entry)

        logger.info(f"Compacted {len(compact_candidates)} turns into summaries")
        return keep, entries

    def _summarize(self, text: str, max_chars: int = 200) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."

    def _encrypt(self, content: str) -> str:
        """Simula o encrypted_content do Responses API compact endpoint."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_compaction_stats(self) -> Dict:
        return {
            "total_compacted": len(self._compacted),
            "last_compacted_at": self._compacted[-1].created_at if self._compacted else None,
            "auto_compact_limit": self.auto_compact_limit,
        }


class PromptCache:
    """
    Cache de prompts para reuso (clone do prompt caching do Codex).
    Prompts cacheados sao cobrados a ~10% do custo normal.
    """

    def __init__(self, max_size: int = 50, ttl: int = 3600):
        self._cache: OrderedDict[str, Tuple[str, float]] = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl
        self._hits = 0
        self._misses = 0

    def _make_key(self, system_prompt: str, messages: List[Dict]) -> str:
        raw = system_prompt + "|" + json.dumps(messages[-3:], sort_keys=True)
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, system_prompt: str, messages: List[Dict]) -> Optional[str]:
        key = self._make_key(system_prompt, messages)
        if key not in self._cache:
            self._misses += 1
            return None
        content, timestamp = self._cache[key]
        if time.time() - timestamp > self.ttl:
            del self._cache[key]
            self._misses += 1
            return None
        self._hits += 1
        self._cache.move_to_end(key)
        return content

    def set(self, system_prompt: str, messages: List[Dict], content: str):
        key = self._make_key(system_prompt, messages)
        self._cache[key] = (content, time.time())
        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def invalidate(self, system_prompt: str = None, messages: List[Dict] = None):
        if system_prompt and messages:
            key = self._make_key(system_prompt, messages)
            self._cache.pop(key, None)
        else:
            self._cache.clear()

    def stats(self) -> Dict:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total > 0 else 0,
        }


class ProfileRouter:
    """
    Roteamento por perfil de modelo (clone do profile-based model selection do Codex).
    Diferentes modelos para diferentes tarefas:
    - spark: iteracao rapida (gpt-5.3-codex-spark)
    - standard: tarefas normais (gpt-5.4-mini)
    - deep: raciocinio profundo (gpt-5.5)
    """

    PROFILES = {
        "spark": {
            "description": "Iteracao rapida, respostas instantaneas",
            "models": ["qwen3-1.7b", "deepseek-coder-1.3b"],
            "max_tokens": 512,
            "temperature": 0.3,
            "reasoning_effort": "low",
            "cost_multiplier": 0.3,
        },
        "standard": {
            "description": "Tarefas normais de codigo",
            "models": ["qwen3-4b", "mistral-7b"],
            "max_tokens": 2048,
            "temperature": 0.2,
            "reasoning_effort": "medium",
            "cost_multiplier": 1.0,
        },
        "deep": {
            "description": "Raciocinio profundo e tarefas complexas",
            "models": ["qwen3-8b", "mixtral-8x7b"],
            "max_tokens": 4096,
            "temperature": 0.1,
            "reasoning_effort": "high",
            "cost_multiplier": 3.0,
        },
    }

    def __init__(self) -> None:
        self._current_profile = "standard"

    def set_profile(self, profile: str):
        if profile in self.PROFILES:
            self._current_profile = profile

    def get_profile(self) -> str:
        return self._current_profile

    def get_config(self, profile: str = None) -> Dict:
        p = profile or self._current_profile
        return self.PROFILES.get(p, self.PROFILES["standard"])

    def auto_select(self, task_type: str, input_length: int) -> str:
        if task_type in ("greeting", "simple"):
            return "spark"
        elif task_type in ("debug", "refactor", "technical"):
            return "deep"
        elif input_length > 2000:
            return "deep"
        return "standard"


context_compactor = ContextCompactor()
prompt_cache = PromptCache()
profile_router = ProfileRouter()