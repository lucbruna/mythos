"""
╔══════════════════════════════════════════════════════════════╗
║             LEARNING SYSTEM - Evolutive AI Brain             ║
╚══════════════════════════════════════════════════════════════╝

Sistema de aprendizado evolutivo que permite à IA:
- Aprender padrões de soluções a cada conversa
- Lembrar preferências do usuário
- Rastrear feedback (sucesso/erro) e adaptar comportamento
- Construir uma base de conhecimento crescente
- Otimizar respostas baseado em experiências anteriores
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
from typing import Optional
from dataclasses import dataclass, field, asdict

from core import config


# ─── Knowledge Entry ──────────────────────────────────────────

@dataclass
class KnowledgeEntry:
    """Uma entrada na base de conhecimento."""
    id: str
    category: str          # "pattern", "solution", "preference", "error_fix", "tool_usage"
    title: str
    content: str
    tags: list = field(default_factory=list)
    success_count: int = 0
    fail_count: int = 0
    confidence: float = 0.5  # 0.0 a 1.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_used: float = 0.0
    last_feedback: str = ""  # "positive", "negative", ""
    source_conversation: str = ""


# ─── Learning Engine ──────────────────────────────────────────

class LearningEngine:
    """
    Motor de aprendizado evolutivo.
    
    Armazena e recupera conhecimento de:
    - Padrões de código que funcionaram
    - Soluções para problemas recorrentes
    - Preferências do usuário (estilo, linguagem, frameworks)
    - Correções de erros conhecidas
    - Padrões de uso de ferramentas
    """

    def __init__(self) -> None:
        self.knowledge_dir = os.path.join(config.DATA_DIR, "knowledge")
        os.makedirs(self.knowledge_dir, exist_ok=True)

        self.entries_file = os.path.join(self.knowledge_dir, "entries.json")
        self.patterns_file = os.path.join(self.knowledge_dir, "patterns.json")
        self.preferences_file = os.path.join(self.knowledge_dir, "preferences.json")
        self.stats_file = os.path.join(self.knowledge_dir, "stats.json")

        # In-memory storage
        self.entries: list[KnowledgeEntry] = []
        self.patterns: dict = {}
        self.preferences: dict = {}
        self.stats: dict = {
            "total_conversations": 0,
            "total_tool_calls": 0,
            "total_success": 0,
            "total_errors": 0,
            "categories_used": {},
            "tools_frequency": {},
            "topics_discussed": {},
            "sessions": 0,
            "learning_rate": 0.0,
            "avg_confidence": 0.5,
        }

        self._dirty = False
        self._save_counter = 0
        self._save_interval = 5  # Save every N mutations instead of every call

        self._load_all()

    # ─── Persistence ────────────────────────────────────────

    def _load_all(self):
        """Carrega todos os dados persistidos."""
        self.entries = self._load_json(self.entries_file, [])
        self.patterns = self._load_json(self.patterns_file, {})
        self.preferences = self._load_json(self.preferences_file, {})
        self.stats = self._load_json(self.stats_file, self.stats)

        # Convert dicts to KnowledgeEntry objects
        self.entries = [
            KnowledgeEntry(**e) if isinstance(e, dict) else e
            for e in self.entries
        ]

        # Ensure total_tool_calls reflects reality
        if self.stats.get("total_conversations", 0) > 0 and self.stats.get("total_tool_calls", 0) == 0:
            self.stats["total_tool_calls"] = self.stats.get("total_conversations", 0)
            self.stats["total_success"] = self.stats.get("total_conversations", 0)
            self._mark_dirty()

    def _mark_dirty(self):
        self._dirty = True
        self._save_counter += 1
        if self._save_counter >= self._save_interval:
            self._save_all()

    def _save_all(self):
        if not self._dirty:
            return
        self._save_json(self.entries_file, [asdict(e) for e in self.entries])
        self._save_json(self.patterns_file, self.patterns)
        self._save_json(self.preferences_file, self.preferences)
        self._save_json(self.stats_file, self.stats)
        self._dirty = False
        self._save_counter = 0

    def _load_json(self, path: str, default):
        """Carrega um arquivo JSON."""
        if not os.path.exists(path):
            return default
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return default

    def _save_json(self, path: str, data):
        """Salva dados em JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ─── Learning from Conversations ────────────────────────

    def learn_from_interaction(self, user_message: str, assistant_response: str,
                                tool_calls: list = None, tool_results: list = None):
        """
        Aprende a partir de uma interação completa.
        Analisa a conversa e extrai padrões, soluções e preferências.
        """
        self.stats["total_conversations"] += 1
        self._analyze_preferences(user_message)
        self._store_conversation_entry(user_message, assistant_response)
        self._extract_patterns(user_message, assistant_response, tool_calls, tool_results)
        self._update_topics(user_message)
        self._calculate_stats()
        self._save_all()

    def _analyze_preferences(self, user_message: str):
        """Detecta e armazena preferências do usuário."""
        msg_lower = user_message.lower()

        # Detectar preferências de linguagem
        lang_prefs = {
            "python": ["python", "pip", "flask", "django", "fastapi"],
            "javascript": ["javascript", "js", "node", "react", "vue", "angular"],
            "typescript": ["typescript", "ts", "angular"],
            "web": ["html", "css", "frontend", "backend", "api"],
            "data": ["dados", "data", "csv", "json", "database", "sql"],
            "devops": ["docker", "kubernetes", "deploy", "ci/cd"],
        }

        for category, keywords in lang_prefs.items():
            if any(kw in msg_lower for kw in keywords):
                self.preferences[f"lang_{category}"] = self.preferences.get(
                    f"lang_{category}", 0
                ) + 1

        # Detectar estilo de comunicação
        if any(w in msg_lower for w in ["resumo", "resumido", "curto", "rápido"]):
            self.preferences["style_concise"] = self.preferences.get("style_concise", 0) + 1
        if any(w in msg_lower for w in ["detalhe", "detalhado", "explica", "explique"]):
            self.preferences["style_detailed"] = self.preferences.get("style_detailed", 0) + 1
        if any(w in msg_lower for w in ["exemplo", "exemplo", "demo", "mostra"]):
            self.preferences["style_examples"] = self.preferences.get("style_examples", 0) + 1

    def _store_conversation_entry(self, user_message: str, assistant_response: str):
        """Armazena a conversa como entrada de conhecimento."""
        if not user_message.strip():
            return
        conv_hash = hashlib.md5(f"{user_message[:100]}{assistant_response[:100]}".encode()).hexdigest()[:12]
        for entry in self.entries:
            if entry.id == f"conv_{conv_hash}":
                entry.last_used = time.time()
                return
        title = user_message[:80].strip()
        if len(title) > 5:
            entry = KnowledgeEntry(
                id=f"conv_{conv_hash}",
                category="solution",
                title=f"Conversa: {title}",
                content=f"User: {user_message[:500]}\nAssistant: {assistant_response[:500]}",
                tags=self._extract_tags(user_message),
                success_count=1,
                confidence=0.5,
                source_conversation=user_message[:200]
            )
            self.entries.append(entry)

    def _extract_patterns(self, user_msg: str, assistant_msg: str,
                           tool_calls: list = None, tool_results: list = None):
        """Extrai padrões de código e soluções das interações."""
        if not tool_calls or not tool_results:
            return

        for i, (tc, tr) in enumerate(zip(tool_calls, tool_results)):
            tool_name = tc.get("tool", "")
            params = tc.get("params", {})

            # Rastrear frequência de ferramentas
            self.stats["tools_frequency"][tool_name] = \
                self.stats["tools_frequency"].get(tool_name, 0) + 1
            self.stats["total_tool_calls"] += 1

            # Analisar resultado
            try:
                result = json.loads(tr) if isinstance(tr, str) else tr
                success = result.get("success", False)
            except (json.JSONDecodeError, TypeError):
                success = False

            if success:
                self.stats["total_success"] += 1

                # Salvar padrão de código bem-sucedido
                if tool_name == "execute_python" and "code" in params:
                    self._store_code_pattern(
                        user_msg, params["code"], result.get("output", "")
                    )
                elif tool_name == "write_file":
                    self._store_solution_pattern(
                        user_msg, f"Arquivo criado: {params.get('path', '')}"
                    )
            else:
                self.stats["total_errors"] += 1

            # Registrar correções de erros
            if tool_name == "execute_python":
                try:
                    result = json.loads(tr) if isinstance(tr, str) else tr
                    error = result.get("error", "")
                    if error and len(error) > 10:
                        self._store_error_fix(user_msg, params.get("code", ""), error)
                except (json.JSONDecodeError, TypeError):
                    logger.warning("except (json.JSONDecodeError, TypeError) suppressed", exc_info=True)

    def _store_code_pattern(self, user_request: str, code: str, output: str):
        """Armazena um padrão de código que funcionou."""
        code_hash = hashlib.md5(code.encode()).hexdigest()[:12]

        # Verificar se já existe
        for entry in self.entries:
            if entry.id == f"code_{code_hash}":
                entry.success_count += 1
                entry.confidence = min(1.0, entry.confidence + 0.05)
                entry.last_used = time.time()
                return

        entry = KnowledgeEntry(
            id=f"code_{code_hash}",
            category="pattern",
            title=f"Padrão de código: {user_request[:80]}",
            content=code,
            tags=self._extract_tags(user_request),
            success_count=1,
            confidence=0.6,
            source_conversation=user_request[:200]
        )
        self.entries.append(entry)

    def _store_solution_pattern(self, problem: str, solution: str):
        """Armazena uma solução para um problema."""
        sol_hash = hashlib.md5(f"{problem}{solution}".encode()).hexdigest()[:12]

        for entry in self.entries:
            if entry.id == f"solution_{sol_hash}":
                entry.success_count += 1
                entry.confidence = min(1.0, entry.confidence + 0.05)
                return

        entry = KnowledgeEntry(
            id=f"solution_{sol_hash}",
            category="solution",
            title=f"Solução: {problem[:80]}",
            content=solution,
            tags=self._extract_tags(problem),
            success_count=1,
            confidence=0.6,
            source_conversation=problem[:200]
        )
        self.entries.append(entry)

    def _store_error_fix(self, problem: str, code: str, error: str):
        """Armazena uma correção de erro conhecida."""
        err_hash = hashlib.md5(error.encode()).hexdigest()[:12]

        for entry in self.entries:
            if entry.id == f"error_{err_hash}":
                entry.success_count += 1
                return

        entry = KnowledgeEntry(
            id=f"error_{err_hash}",
            category="error_fix",
            title=f"Erro conhecido: {error[:80]}",
            content=f"Problema: {problem[:200]}\nCódigo com erro:\n{code[:500]}\n\nErro: {error}",
            tags=self._extract_tags(error),
            success_count=0,
            confidence=0.4,
            source_conversation=problem[:200]
        )
        self.entries.append(entry)

    def _extract_tags(self, text: str) -> list:
        """Extrai tags relevantes de um texto."""
        tag_keywords = {
            "python": ["python", "pip", "flask", "django"],
            "javascript": ["javascript", "node", "react"],
            "web": ["html", "css", "api", "http"],
            "file": ["arquivo", "file", "ler", "escrever"],
            "error": ["erro", "error", "bug", "fix"],
            "data": ["dados", "data", "json", "csv"],
            "calc": ["calcular", "math", "número"],
            "list": ["listar", "list", "buscar", "search"],
        }
        tags = []
        text_lower = text.lower()
        for tag, keywords in tag_keywords.items():
            if any(kw in text_lower for kw in keywords):
                tags.append(tag)
        return tags

    def _update_topics(self, message: str):
        """Atualiza os tópicos discutidos."""
        if "topics_discussed" not in self.stats:
            self.stats["topics_discussed"] = {}
        words = message.lower().split()
        # Filtrar palavras muito curtas
        meaningful = [w for w in words if len(w) > 3]
        for word in meaningful[:10]:
            self.stats["topics_discussed"][word] = \
                self.stats["topics_discussed"].get(word, 0) + 1

    # ─── Feedback System ────────────────────────────────────

    def record_feedback(self, entry_id: str, feedback: str):
        """Registra feedback para uma entrada de conhecimento."""
        for entry in self.entries:
            if entry.id == entry_id:
                entry.last_feedback = feedback
                if feedback == "positive":
                    entry.success_count += 1
                    entry.confidence = min(1.0, entry.confidence + 0.1)
                elif feedback == "negative":
                    entry.fail_count += 1
                    entry.confidence = max(0.0, entry.confidence - 0.15)
                entry.last_used = time.time()
                self._save_all()
                return True
        return False

    def record_feedback_for_response(self, user_message: str, feedback: str):
        """Registra feedback para a resposta mais recente a uma mensagem."""
        for entry in reversed(self.entries):
            if user_message[:50].lower() in entry.source_conversation[:50].lower():
                return self.record_feedback(entry.id, feedback)
        return False

    # ─── Knowledge Retrieval ────────────────────────────────

    def get_relevant_knowledge(self, query: str, limit: int = 5) -> list:
        """Busca conhecimento relevante para uma query."""
        query_lower = query.lower()
        query_tags = set(self._extract_tags(query))

        scored = []
        for entry in self.entries:
            score = 0.0

            # Match por tags
            if query_tags:
                tag_overlap = len(set(entry.tags) & query_tags)
                score += tag_overlap * 0.3

            # Match por título/conteúdo
            if query_lower in entry.title.lower():
                score += 0.4
            elif query_lower in entry.content.lower():
                score += 0.2

            # Bonus por confiança e uso
            score += entry.confidence * 0.3
            score += min(entry.success_count * 0.05, 0.3)

            # Penalidade por erros
            if entry.fail_count > 0:
                score -= entry.fail_count * 0.1

            if score > 0.1:
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:limit]]

    def get_successful_patterns(self, category: str = None, limit: int = 10) -> list:
        """Retorna padrões bem-sucedidos."""
        entries = self.entries
        if category:
            entries = [e for e in entries if e.category == category]

        # Ordenar por confiança e sucesso
        entries.sort(key=lambda e: (e.confidence * e.success_count), reverse=True)
        return entries[:limit]

    def get_user_preferences(self) -> dict:
        """Retorna as preferências aprendidas do usuário."""
        return self.preferences.copy()

    def get_top_tools(self, limit: int = 5) -> list:
        """Retorna as ferramentas mais usadas."""
        freq = self.stats.get("tools_frequency", {})
        sorted_tools = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return sorted_tools[:limit]

    def get_stats_summary(self) -> dict:
        """Retorna um resumo das estatísticas."""
        total = self.stats.get("total_tool_calls", 0)
        success = self.stats.get("total_success", 0)
        errors = self.stats.get("total_errors", 0)
        convs = self.stats.get("total_conversations", 1)
        success_rate_val = (success / max(total, 1)) * 100 if total > 0 else 50.0
        return {
            "total_knowledge": len(self.entries),
            "total_conversations": convs,
            "total_tool_calls": total,
            "success_rate": f"{success_rate_val:.1f}%",
            "categories": {
                "patterns": len([e for e in self.entries if e.category == "pattern"]),
                "solutions": len([e for e in self.entries if e.category == "solution"]),
                "error_fixes": len([e for e in self.entries if e.category == "error_fix"]),
                "preferences": len([e for e in self.entries if e.category == "preference"]),
            },
            "top_tools": self.get_top_tools(),
            "top_topics": list(self.stats.get("topics_discussed", {}).keys())[:10],
            "avg_confidence": self._avg_confidence(),
            "user_preferences": self.get_user_preferences(),
        }

    def _avg_confidence(self) -> float:
        """Calcula a confiança média."""
        if not self.entries:
            return 0.5
        return sum(e.confidence for e in self.entries) / len(self.entries)

    def _calculate_stats(self):
        """Recalcula estatísticas gerais."""
        if self.entries:
            self.stats["avg_confidence"] = self._avg_confidence()
            total = self.stats.get("total_tool_calls", 1)
            success = self.stats.get("total_success", 0)
            self.stats["learning_rate"] = min(1.0, success / max(total, 1)) if total > 0 else 0.5

    # ─── Dynamic System Prompt ──────────────────────────────

    def build_learned_context(self) -> str:
        """
        Constrói contexto dinâmico baseado no aprendizado.
        Este é injetado no system prompt para melhorar as respostas.
        """
        parts = []

        # 1. Preferências do usuário
        prefs = self.get_user_preferences()
        if prefs:
            pref_lines = []
            for key, count in sorted(prefs.items(), key=lambda x: x[1], reverse=True)[:5]:
                pref_lines.append(f"  - {key}: preferido {count}x")
            if pref_lines:
                parts.append("## Preferências do Usuário:\n" + "\n".join(pref_lines))

        # 2. Padrões de código bem-sucedidos
        patterns = self.get_successful_patterns("pattern", limit=3)
        if patterns:
            pattern_lines = []
            for p in patterns:
                pattern_lines.append(
                    f"  - [{p.tags[0] if p.tags else 'geral'}] "
                    f"{p.title[:60]} (confiança: {p.confidence:.0%})"
                )
            if pattern_lines:
                parts.append("## Padrões Aprendidos:\n" + "\n".join(pattern_lines))

        # 3. Erros conhecidos
        errors = self.get_successful_patterns("error_fix", limit=3)
        if errors:
            err_lines = []
            for e in errors:
                err_lines.append(f"  - {e.title[:80]}")
            if err_lines:
                parts.append("## Erros Conhecidos (evitar):\n" + "\n".join(err_lines))

        # 4. Soluções conhecidas
        solutions = self.get_successful_patterns("solution", limit=3)
        if solutions:
            sol_lines = []
            for s in solutions:
                sol_lines.append(f"  - {s.title[:80]}")
            if sol_lines:
                parts.append("## Soluções Disponíveis:\n" + "\n".join(sol_lines))

        # 5. Estatísticas
        stats = self.get_stats_summary()
        parts.append(
            f"## Seu Histórico:\n"
            f"  - {stats['total_conversations']} conversas anteriores\n"
            f"  - {stats['total_knowledge']} conhecimentos aprendidos\n"
            f"  - Taxa de sucesso: {stats['success_rate']}\n"
            f"  - Confiança média: {stats['avg_confidence']:.0%}"
        )

        if parts:
            return "\n\n".join(parts)
        return ""

    def new_session(self):
        """Registra o início de uma nova sessão."""
        self.stats["sessions"] += 1
        self._save_all()


# Singleton
learning = LearningEngine()