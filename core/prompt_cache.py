"""
╔══════════════════════════════════════════════════════════════╗
║            PROMPT CACHE - Fable 5 Style KV Cache             ║
╚══════════════════════════════════════════════════════════════╝

Prompt caching acelera múltiplas interações consecutivas:
1. Cache de system prompt (não re-processa se não mudou)
2. Cache de respostas semanticamente similares
3. Otimização de contexto: só envia mensagens novas

Nota: O KV cache nativo do llama.cpp não está exportado no
Python 0.3.x, então implementamos caching em nível de aplicação.
"""

import hashlib
import json
import time
import threading
from typing import Optional
from dataclasses import dataclass, field

from core import config
from core.semantic_cache import semantic_cache


@dataclass
class CachedContext:
    system_prompt_hash: str = ""
    system_prompt: str = ""
    last_messages_hash: str = ""
    cached_messages: list = field(default_factory=list)
    timestamp: float = 0
    hit_count: int = 0


class PromptCache:
    """Gerencia cache de prompts estilo Fable 5.

    Recursos:
    - Detecta se system prompt mudou desde a última chamada
    - Evita re-enviar mensagens já processadas
    - Cache semântico para respostas similares
    - Estatísticas de hit/miss
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._context: Optional[CachedContext] = None
        self._stats = {
            "system_prompt_hits": 0,
            "system_prompt_misses": 0,
            "semantic_hits": 0,
            "semantic_misses": 0,
            "context_reuse": 0,
            "total_interactions": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
        }
        self._prefix_cache: Dict[str, str] = {}
        self._prefix_history: List[str] = []
        self._max_prefixes = 100

    # ─── System Prompt Cache ──────────────────────────────────

    def check_system_prompt(self, system_prompt: str) -> bool:
        """Verifica se o system prompt é o mesmo da última chamada.

        Returns:
            True se for o mesmo (cache hit), False se mudou (miss).
        """
        h = self._hash(system_prompt)
        with self._lock:
            if self._context and self._context.system_prompt_hash == h:
                self._stats["system_prompt_hits"] += 1
                return True
            self._stats["system_prompt_misses"] += 1
            if not self._context:
                self._context = CachedContext()
            self._context.system_prompt_hash = h
            self._context.system_prompt = system_prompt
            return False

    def get_cached_system_prompt(self) -> Optional[str]:
        """Retorna system prompt em cache."""
        with self._lock:
            if self._context:
                return self._context.system_prompt
            return None

    # ─── Messages Cache ───────────────────────────────────────

    def check_messages(self, messages: list) -> bool:
        """Verifica se as messages são iguais às da última chamada.

        Compara mensagens não-system para detectar mudanças.
        """
        non_system = [m for m in messages if m.get("role") != "system"]
        if not non_system:
            return True
        h = self._hash(json.dumps(non_system, ensure_ascii=False, sort_keys=True))
        with self._lock:
            if self._context and self._context.last_messages_hash == h:
                self._stats["context_reuse"] += 1
                return True
            if self._context:
                self._context.last_messages_hash = h
                self._context.cached_messages = messages
                self._context.timestamp = time.time()
            return False

    def reset(self):
        """Reseta o cache (conversa limpa)."""
        with self._lock:
            self._context = None

    # ─── Semantic Cache ───────────────────────────────────────

    def get_semantic(self, query: str) -> Optional[str]:
        """Busca resposta semanticamente similar em cache com dupla verificacao."""
        result = semantic_cache.get(query)
        if result:
            # Segunda verificacao: similaridade Jaccard pra evitar falso positivo
            cached_tokens = set(semantic_cache._tokenize(query))
            # Busca a query original armazenada pra comparacao
            original_query = None
            with semantic_cache._lock:
                for e in semantic_cache._entries:
                    if e.get("response") == result:
                        original_query = e.get("query", "")
                        break
            if original_query:
                orig_tokens = set(semantic_cache._tokenize(original_query))
                overlap = len(cached_tokens & orig_tokens)
                union = len(cached_tokens | orig_tokens)
                jaccard = overlap / union if union > 0 else 0
                if jaccard < 0.25:
                    result = None  # Falso positivo
            if result:
                with self._lock:
                    self._stats["semantic_hits"] += 1
            else:
                with self._lock:
                    self._stats["semantic_misses"] += 1
        else:
            with self._lock:
                self._stats["semantic_misses"] += 1
        return result

    def put_semantic(self, query: str, response: str):
        """Armazena resposta no cache semântico."""
        semantic_cache.put(query, response)

    def get_semantic_stats(self) -> dict:
        return semantic_cache.stats()

    # ─── Prefix Cache (Fable 5 prefix caching) ───────────────

    def check_prefix(self, user_input: str) -> Optional[str]:
        longest_match = ""
        longest_prefix = ""
        with self._lock:
            for prefix, cached_response in self._prefix_cache.items():
                if user_input.startswith(prefix) and len(prefix) > len(longest_prefix):
                    longest_match = cached_response
                    longest_prefix = prefix
        if longest_match:
            with self._lock:
                self._stats["prefix_hits"] += 1
            return longest_match
        with self._lock:
            self._stats["prefix_misses"] += 1
        return None

    def learn_prefix(self, user_input: str, response: str):
        if len(user_input) < 10:
            return
        prefix = user_input[:min(len(user_input), 80)]
        with self._lock:
            self._prefix_cache[prefix] = response
            self._prefix_history.append(prefix)
            if len(self._prefix_cache) > self._max_prefixes:
                oldest = self._prefix_history.pop(0)
                self._prefix_cache.pop(oldest, None)

    # ─── Utilities ────────────────────────────────────────────

    def optimize_messages(self, messages: list) -> list:
        """Otimiza lista de mensagens: remove system prompt repetido.

        Se o system prompt já foi enviado antes, só envia user/assistant
        messages, assumindo que o backend manteve o contexto.
        """
        if not self._context:
            return messages

        # Se o system prompt não mudou, podemos encurtar
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if system_msgs and self.check_system_prompt(system_msgs[0].get("content", "")):
            # System prompt é o mesmo - só envia non-system
            return non_system

        return messages

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    # ─── Stats ────────────────────────────────────────────────

    def record_interaction(self):
        with self._lock:
            self._stats["total_interactions"] += 1

    def get_stats(self) -> dict:
        with self._lock:
            s = dict(self._stats)
            s["context_active"] = self._context is not None
            s["prefix_cache_size"] = len(self._prefix_cache)
            if self._context:
                s["context_age_seconds"] = time.time() - self._context.timestamp
                s["context_hits"] = self._context.hit_count
            return s

    def clear(self):
        self.reset()
        with self._lock:
            for k in self._stats:
                self._stats[k] = 0


# ─── Global Singleton ─────────────────────────────────────────
prompt_cache = PromptCache()