"""
MYTHOS AI - Knowledge Base Loader
Carrega e indexa toda a base de conhecimento para respostas rápidas
"""

import os
import sys
import json
import time
import logging
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

# Adicionar diretório knowledge ao path
KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "knowledge")
if KNOWLEDGE_DIR not in sys.path:
    sys.path.insert(0, KNOWLEDGE_DIR)


class KnowledgeBase:
    """
    Base de conhecimento centralizada do MYTHOS.
    Armazena padrões, soluções, comandos e respostas rápidas.
    """

    def __init__(self) -> None:
        self.patterns: Dict[str, Any] = {}
        self.problems: Dict[str, Any] = {}
        self.qa: Dict[str, Any] = {}
        self.commands: Dict[str, Any] = {}
        self.architecture: Dict[str, Any] = {}
        self.security: Dict[str, Any] = {}
        self.performance: Dict[str, Any] = {}
        self._loaded = False
        self._lock = threading.RLock()

    def load_all(self) -> None:
        """Carrega todas as bases de conhecimento."""
        with self._lock:
            if self._loaded:
                return

            start = time.time()

            # Carregar módulos de conhecimento
            try:
                from knowledge.code_patterns import CODE_PATTERNS, PATTERN_INDEX
                self.patterns = CODE_PATTERNS
                logger.info("Loaded code patterns: %d languages", len(CODE_PATTERNS))
            except ImportError as e:
                logger.warning("Could not load code_patterns: %s", e)

            try:
                from knowledge.problem_resolution import PROBLEM_RESOLUTION
                self.problems = PROBLEM_RESOLUTION
                logger.info("Loaded problem resolution: %d categories", len(PROBLEM_RESOLUTION))
            except ImportError as e:
                logger.warning("Could not load problem_resolution: %s", e)

            try:
                from knowledge.quick_qa import QUICK_QA
                self.qa = QUICK_QA
                logger.info("Loaded quick Q&A: %d categories", len(QUICK_QA))
            except ImportError as e:
                logger.warning("Could not load quick_qa: %s", e)

            try:
                from knowledge.commands_shortcuts import COMMANDS
                self.commands = COMMANDS
                logger.info("Loaded commands: %d categories", len(COMMANDS))
            except ImportError as e:
                logger.warning("Could not load commands_shortcuts: %s", e)

            try:
                from knowledge.architecture_patterns import ARCHITECTURE_PATTERNS
                self.architecture = ARCHITECTURE_PATTERNS
                logger.info("Loaded architecture patterns: %d topics", len(ARCHITECTURE_PATTERNS))
            except ImportError as e:
                logger.warning("Could not load architecture_patterns: %s", e)

            try:
                from knowledge.security_patterns import SECURITY_PATTERNS
                self.security = SECURITY_PATTERNS
                logger.info("Loaded security patterns: %d topics", len(SECURITY_PATTERNS))
            except ImportError as e:
                logger.warning("Could not load security_patterns: %s", e)

            try:
                from knowledge.performance_patterns import PERFORMANCE
                self.performance = PERFORMANCE
                logger.info("Loaded performance patterns: %d topics", len(PERFORMANCE))
            except ImportError as e:
                logger.warning("Could not load performance_patterns: %s", e)

            self._loaded = True
            elapsed = (time.time() - start) * 1000
            logger.info("Knowledge base loaded in %.1fms", elapsed)

    def search(self, query: str) -> Dict[str, Any]:
        """
        Busca na base de conhecimento por query.
        Retorna resultados relevantes de todas as categorias.
        """
        if not self._loaded:
            self.load_all()

        query_lower = query.lower()
        results = {}

        # Buscar em padrões de código
        code_results = self._search_patterns(query_lower)
        if code_results:
            results["code_patterns"] = code_results

        # Buscar em resolução de problemas
        problem_results = self._search_problems(query_lower)
        if problem_results:
            results["problems"] = problem_results

        # Buscar em Q&A rápido
        qa_results = self._search_qa(query_lower)
        if qa_results:
            results["quick_qa"] = qa_results

        # Buscar em comandos
        command_results = self._search_commands(query_lower)
        if command_results:
            results["commands"] = command_results

        # Buscar em arquitetura
        arch_results = self._search_architecture(query_lower)
        if arch_results:
            results["architecture"] = arch_results

        # Buscar em segurança
        security_results = self._search_security(query_lower)
        if security_results:
            results["security"] = security_results

        # Buscar em performance
        perf_results = self._search_performance(query_lower)
        if perf_results:
            results["performance"] = perf_results

        return results

    def _search_patterns(self, query: str) -> List[Dict]:
        """Busca em padrões de código."""
        results = []
        for lang, patterns in self.patterns.items():
            for name, code in patterns.items():
                if query in name.lower() or query in lang.lower():
                    results.append({
                        "type": f"{lang}.{name}",
                        "code": code.strip(),
                    })
        return results[:5]

    def _search_problems(self, query: str) -> List[Dict]:
        """Busca em resolução de problemas."""
        results = []
        for category, problems in self.problems.items():
            for problem_name, details in problems.items():
                if query in problem_name.lower() or query in category.lower():
                    results.append({
                        "problem": problem_name,
                        "category": category,
                        "details": details,
                    })
        return results[:3]

    def _search_qa(self, query: str) -> List[Dict]:
        """Busca em Q&A rápido."""
        results = []
        for category, questions in self.qa.items():
            for question, answer in questions.items():
                if query in question.lower():
                    results.append({
                        "question": question,
                        "answer": answer,
                        "category": category,
                    })
        return results[:3]

    def _search_commands(self, query: str) -> List[Dict]:
        """Busca em comandos."""
        results = []
        for category, subcats in self.commands.items():
            for subcat, cmds in subcats.items():
                if query in category.lower() or query in subcat.lower():
                    results.append({
                        "category": f"{category}.{subcat}",
                        "commands": cmds,
                    })
        return results[:3]

    def _search_architecture(self, query: str) -> List[Dict]:
        """Busca em padrões de arquitetura."""
        results = []
        for topic, details in self.architecture.items():
            if query in topic.lower():
                results.append({
                    "topic": topic,
                    "details": details,
                })
        return results[:3]

    def _search_security(self, query: str) -> List[Dict]:
        """Busca em padrões de segurança."""
        results = []
        for topic, details in self.security.items():
            if query in topic.lower():
                results.append({
                    "topic": topic,
                    "details": details,
                })
        return results[:3]

    def _search_performance(self, query: str) -> List[Dict]:
        """Busca em padrões de performance."""
        results = []
        for topic, details in self.performance.items():
            if query in topic.lower():
                results.append({
                    "topic": topic,
                    "details": details,
                })
        return results[:3]

    def get_context_for_query(self, query: str) -> str:
        """
        Retorna contexto formatado para injeção no prompt.
        Usa memória de curto prazo para respostas rápidas.
        """
        results = self.search(query)
        if not results:
            return ""

        lines = ["## Knowledge Base Context (Pré-treinado)"]

        # Code patterns
        if "code_patterns" in results:
            lines.append("\n### Code Patterns")
            for r in results["code_patterns"][:2]:
                lines.append(f"**{r['type']}:**")
                lines.append(f"```{r['type'].split('.')[0]}")
                lines.append(r["code"])
                lines.append("```")

        # Problems
        if "problems" in results:
            lines.append("\n### Problem Resolution")
            for r in results["problems"][:2]:
                lines.append(f"**{r['problem']}:**")
                if "solucoes" in r["details"]:
                    for sol in r["details"]["solucoes"][:3]:
                        lines.append(f"- {sol}")

        # Quick QA
        if "quick_qa" in results:
            lines.append("\n### Quick Answers")
            for r in results["quick_qa"][:2]:
                lines.append(f"**{r['question']}:** {r['answer'][:200]}")

        # Commands
        if "commands" in results:
            lines.append("\n### Commands")
            for r in results["commands"][:1]:
                if isinstance(r["commands"], dict):
                    for k, v in r["commands"].items():
                        lines.append(f"- `{k}`: {v}")

        return "\n".join(lines)

    def get_stats(self) -> Dict:
        """Retorna estatísticas da base de conhecimento."""
        return {
            "loaded": self._loaded,
            "code_patterns": sum(len(v) for v in self.patterns.values()),
            "problems": sum(len(v) for v in self.problems.values()),
            "qa": sum(len(v) for v in self.qa.values()),
            "commands": sum(len(v) for v in self.commands.values()),
            "architecture": len(self.architecture),
            "security": len(self.security),
            "performance": len(self.performance),
        }


# Singleton
knowledge_base = KnowledgeBase()
