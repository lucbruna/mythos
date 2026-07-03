"""
╔══════════════════════════════════════════════════════════════╗
║    CODEX CONTEXT FRAGMENTS - Structured Context Composition ║
╚══════════════════════════════════════════════════════════════╝

Clone do Context Fragments do Codex CLI:
- Fragmentos de contexto estruturados que podem ser buscados e compostos
- Cada fragmento tem tipo, fonte, relevancia e TTL
- Composicao automatica baseada na tarefa atual
- Cache de fragmentos com expiracao
- Mais sofisticado que arrays de mensagens simples
"""

import time
import json
import hashlib
import logging
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field

logger = logging.getLogger("codex_context_fragments")


@dataclass
class ContextFragment:
    id: str = ""
    type: str = "instruction"  # instruction | code | file | knowledge | history | tool_schema | memory
    source: str = ""           # system | user | file | tool | memory
    content: str = ""
    relevance: float = 1.0     # 0.0 - 1.0
    token_count: int = 0
    created_at: float = field(default_factory=time.time)
    ttl: float = 300.0         # seconds
    metadata: Dict = field(default_factory=dict)
    priority: int = 0          # higher = included first

    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


class FragmentComposer:
    """
    Compositor de fragmentos de contexto (clone Context Fragments do Codex).
    Seleciona e ordena fragmentos baseado na tarefa.
    """

    def __init__(self, max_tokens: int = 4096) -> None:
        self.max_tokens = max_tokens
        self._fragments: Dict[str, ContextFragment] = {}
        self._providers: Dict[str, Callable] = {}

    def add_fragment(self, fragment: ContextFragment) -> str:
        if not fragment.id:
            fragment.id = hashlib.md5(
                (fragment.type + fragment.source + str(time.time())).encode()
            ).hexdigest()[:12]
        fragment.token_count = len(fragment.content) // 4
        self._fragments[fragment.id] = fragment
        return fragment.id

    def remove_fragment(self, fragment_id: str):
        self._fragments.pop(fragment_id, None)

    def register_provider(self, name: str, provider_fn: Callable):
        """Registra provedor de fragmentos sob demanda."""
        self._providers[name] = provider_fn

    def compose(self, task_type: str = "", query: str = "",
                needed_types: List[str] = None) -> List[Dict]:
        raw = list(self._fragments.values())

        if needed_types:
            raw = [f for f in raw if f.type in needed_types]

        raw = [f for f in raw if not f.is_expired()]

        # Fetch on-demand from providers
        for name, fn in self._providers.items():
            try:
                result = fn(task_type, query)
                if isinstance(result, list):
                    for item in result:
                        if isinstance(item, ContextFragment):
                            self.add_fragment(item)
            except Exception as e:
                logger.error(f"Provider '{name}' error: {e}")

        raw = list(self._fragments.values())
        if needed_types:
            raw = [f for f in raw if f.type in needed_types]
        raw = [f for f in raw if not f.is_expired()]

        if query:
            query_lower = query.lower()
            for f in raw:
                score = 0.0
                if query_lower in f.content.lower():
                    score += 0.5
                if query_lower in f.source.lower():
                    score += 0.3
                if f.type in query_lower:
                    score += 0.2
                f.relevance = min(f.relevance + score, 1.0)

        raw.sort(key=lambda f: (-f.priority, -f.relevance))

        # Budget tokens
        composed = []
        tokens = 0
        for f in raw:
            if tokens + f.token_count > self.max_tokens:
                break
            composed.append({
                "role": self._fragment_role(f.type),
                "type": f.type,
                "content": f.content,
                "source": f.source,
            })
            tokens += f.token_count

        return composed

    def compose_prompt(self, task_type: str = "", query: str = "",
                       needed_types: List[str] = None) -> str:
        fragments = self.compose(task_type, query, needed_types)
        lines = []
        for f in fragments:
            header = f"--- [{f['type']}] {f['source']} ---"
            lines.append(header)
            lines.append(f["content"])
            lines.append("")
        return "\n".join(lines)

    def _fragment_role(self, ftype: str) -> str:
        return {
            "instruction": "system",
            "code": "assistant",
            "file": "user",
            "knowledge": "system",
            "history": "user",
            "tool_schema": "system",
            "memory": "system",
        }.get(ftype, "system")

    def get_stats(self) -> Dict:
        types = {}
        for f in self._fragments.values():
            types[f.type] = types.get(f.type, 0) + 1
        return {
            "total_fragments": len(self._fragments),
            "by_type": types,
            "max_tokens": self.max_tokens,
            "providers": list(self._providers.keys()),
        }


fragment_composer = FragmentComposer()