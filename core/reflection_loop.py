"""
Reflection Loop - Aprendizado Rápido com Auto-Crítica Pós-Tarefa.

Implementa o ciclo: Executar → Refletir → Aprender → Adaptar
Inspirado no framework Reflexion (Shinn et al.) e Self-Critique.
"""

import json
import logging
logger = logging.getLogger(__name__)
import os
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable

from core import config


@dataclass
class ReflectionEntry:
    task_id: str
    user_input: str
    response: str
    tool_calls: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    timestamp: float = 0.0
    reflection: str = ""
    improvement: str = ""
    category: str = "general"

    def to_dict(self) -> dict:
        result = asdict(self)
        return result


class ReflectionLoop:
    def __init__(self, max_history: int = 200) -> None:
        self.history: list[ReflectionEntry] = []
        self.max_history = max_history
        self._lock = threading.RLock()
        self._load()

    def record(self, user_input: str, response: str, tool_calls: list = None,
               tool_results: list = None, success: bool = True, error: str = None,
               reflection: str = "", improvement: str = "") -> ReflectionEntry:
        entry = ReflectionEntry(
            task_id=f"ref_{int(time.time())}_{hash(user_input[:50]) % 10000}",
            user_input=user_input[:500],
            response=response[:1000] if response else "",
            tool_calls=tool_calls or [],
            tool_results=tool_results or [],
            success=success,
            error=error,
            timestamp=time.time(),
            reflection=reflection,
            improvement=improvement,
            category=self._categorize(user_input),
        )
        with self._lock:
            self.history.append(entry)
            if len(self.history) > self.max_history:
                self.history = self.history[-self.max_history:]
            self._save()
        return entry

    def reflect_on_failure(self, entry: ReflectionEntry) -> dict:
        if entry.success:
            return {"reflection": "", "improvement": "", "lesson": ""}
        reflection_parts = []
        if entry.error:
            reflection_parts.append(f"Erro detectado: {entry.error}")
        if entry.tool_calls:
            for tc in entry.tool_calls:
                tool_name = tc.get("tool", tc.get("name", "desconhecido"))
                reflection_parts.append(f"Ferramenta usada: {tool_name}")
        if entry.tool_results:
            for tr in entry.tool_results[:2]:
                if isinstance(tr, str) and "error" in tr[:100].lower():
                    reflection_parts.append(f"Resultado com erro: {tr[:200]}")

        patterns = self._detect_patterns(entry.user_input, entry.response)
        lesson = ""
        if "não entendi" in entry.user_input.lower() or "nao entendi" in entry.user_input.lower():
            lesson = "Explicar de forma mais simples e com exemplos."
        elif "erro" in str(entry.error).lower():
            lesson = "Verificar validação de entrada antes de processar."
        elif not entry.success:
            lesson = "Dividir tarefas complexas em etapas menores."

        if patterns:
            reflection_parts.append(f"Padrões detectados: {', '.join(patterns)}")

        return {
            "reflection": "; ".join(reflection_parts) if reflection_parts else "Sem detalhes específicos.",
            "improvement": lesson or "Continuar monitorando para identificar padrões.",
            "lesson": lesson,
        }

    def get_failure_lessons(self, limit: int = 5) -> list[str]:
        with self._lock:
            failures = [e for e in self.history if not e.success]
            lessons = {}
            for f in failures:
                if f.improvement:
                    key = f.improvement
                    lessons[key] = lessons.get(key, 0) + 1
            sorted_lessons = sorted(lessons.items(), key=lambda x: -x[1])
            return [f"{lesson} (ocorreu {count}x)" for lesson, count in sorted_lessons[:limit]]

    def get_reflection_context(self) -> str:
        with self._lock:
            failures = [e for e in self.history if not e.success][-5:]
            if not failures:
                return ""
            parts = ["[Lições aprendidas de interações anteriores]:"]
            for f in failures:
                if f.improvement:
                    parts.append(f"- {f.improvement}")
            return "\n".join(parts)

    def get_stats(self) -> dict:
        with self._lock:
            total = len(self.history)
            successes = sum(1 for e in self.history if e.success)
            failures = total - successes
            return {
                "total_reflections": total,
                "success_rate": round(successes / max(1, total), 3) * 100,
                "total_failures": failures,
                "lessons_learned": len([e for e in self.history if e.improvement]),
                "categories": self._category_stats(),
            }

    def _category_stats(self) -> dict:
        with self._lock:
            cats = {}
            for e in self.history:
                cats[e.category] = cats.get(e.category, 0) + 1
            return cats

    def _categorize(self, text: str) -> str:
        t = text.lower()
        if any(x in t for x in ["código", "code", "python", "javascript", "programar", "bug", "debug"]):
            return "technical"
        if any(x in t for x in ["desenho", "arte", "imagem", "figura", "colorido", "criar"]):
            return "creative"
        if any(x in t for x in ["prova", "escola", "aula", "matéria", "matemática", "professor"]):
            return "education"
        if any(x in t for x in ["clone", "clonar", "baixar", "download", "copiar"]):
            return "cloning"
        if any(x in t for x in ["pesquisar", "buscar", "pesquisa", "internet", "google"]):
            return "research"
        if any(x in t for x in ["configure", "configurar", "instalar", "setup"]):
            return "setup"
        return "general"

    def _detect_patterns(self, user_input: str, response: str) -> list[str]:
        patterns = []
        if len(user_input) > 200:
            patterns.append("entrada_longa")
        if "?" not in user_input and len(user_input) < 10:
            patterns.append("entrada_curta")
        if any(x in response.lower() for x in ["não entendi", "nao entendi", "não sei", "nao sei"]):
            patterns.append("falta_conhecimento")
        return patterns

    def _save(self):
        try:
            path = os.path.join(config.DATA_DIR, "reflections.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump([e.to_dict() for e in self.history[-100:]], f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception as e:
            logger.warning("Falha ao persistir reflexoes: %s", e)

    def _load(self):
        try:
            path = os.path.join(config.DATA_DIR, "reflections.json")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.history = [ReflectionEntry(**d) for d in data]
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            corrupted = path + ".corrupted"
            try:
                os.replace(path, corrupted)
            except OSError:
                pass
            logger.warning("Reflexoes corrompidas em %s: %s. Renomeado para %s.", path, e, corrupted)
        except Exception as e:
            logger.warning("Falha ao carregar reflexoes: %s", e)


reflection_loop = ReflectionLoop()