import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
import urllib.request
import urllib.parse

from core import config
from agents.base_agent import BaseAgent
from core.learning import learning
from tools.tools import call_tool


class LearnerAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Aprendiz",
            role="Cérebro Evolutivo",
            description="Aprende continuamente, auto-melhora, busca conhecimento na internet, evolui o sistema"
        )
        self.capabilities = [
            "learning", "evolution", "auto_improve", "knowledge_base",
            "pattern_recognition", "optimization", "self_update",
            "internet_learning", "skill_acquisition"
        ]
        self.evolution_file = os.path.join(config.DATA_DIR, "evolution.json")
        self.evolution_data = self._load_evolution()
        self.auto_update_enabled = True
        self.last_internet_learn_time = 0
        self.learn_interval = 300

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "learning")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type in ("learning", "evolution"):
            return self._evolve(description, params)
        elif task_type == "auto_improve":
            return self._auto_improve(description, params)
        elif task_type == "self_update":
            return self._self_update(description, params)
        elif task_type == "internet_learning":
            return self._learn_from_internet(description, params)
        elif task_type == "optimization":
            return self._optimize_system(description, params)
        else:
            return self._evolve(description, params)

    def _evolve(self, description: str, params: dict) -> dict:
        focus_area = params.get("focus", description)
        results = []

        if self.auto_update_enabled:
            learn_result = self._learn_from_internet(focus_area, params)
            results.append(learn_result)

            if learn_result.get("new_knowledge"):
                self.evolution_data["total_learnings"] += 1
                self.evolution_data["last_evolution"] = time.time()
                self._save_evolution()

        improve_result = self._optimize_system(focus_area, params)
        results.append(improve_result)

        stats = learning.get_stats_summary()

        return {
            "success": True,
            "evolution_steps": results,
            "knowledge_stats": stats,
            "evolution_level": self.evolution_data.get("level", 1),
            "total_learnings": self.evolution_data.get("total_learnings", 0)
        }

    def _learn_from_internet(self, topic: str, params: dict) -> dict:
        current_time = time.time()
        if current_time - self.last_internet_learn_time < self.learn_interval:
            return {"success": True, "cached": True, "new_knowledge": False}

        self.last_internet_learn_time = current_time
        new_knowledge = []
        sources = params.get("sources", ["duckduckgo"])

        from agents.web_scraper import WebScraperAgent
        scraper = WebScraperAgent()

        search_result = scraper._web_search(topic, {
            "query": topic,
            "sources": sources,
            "max_results": 5
        })

        if search_result.get("success"):
            for item in search_result.get("results", []):
                knowledge_id = hashlib.md5(
                    f"{item['title']}{item['snippet']}".encode()
                ).hexdigest()[:12]

                entry_exists = any(
                    e.id == f"web_{knowledge_id}"
                    for e in learning.entries
                )

                if not entry_exists:
                    from core.learning import KnowledgeEntry
                    entry = KnowledgeEntry(
                        id=f"web_{knowledge_id}",
                        category="pattern",
                        title=f"Web: {item['title'][:80]}",
                        content=f"Fonte: {item['url']}\n\nConteúdo: {item['snippet']}",
                        tags=["web", "learned"],
                        confidence=0.5,
                        source_conversation=f"Web learning: {topic[:200]}"
                    )
                    learning.entries.append(entry)
                    new_knowledge.append(item['title'])
                    learning._save_all()

        return {
            "success": True,
            "topic": topic,
            "new_knowledge_count": len(new_knowledge),
            "new_knowledge": new_knowledge,
            "sources_checked": sources
        }

    def _auto_improve(self, description: str, params: dict) -> dict:
        improvements = []

        try:
            stats = learning.get_stats_summary()
            if stats.get("total_knowledge", 0) > 5:
                improvements.append("Base de conhecimento ativa")
                self.evolution_data["level"] = max(
                    self.evolution_data.get("level", 1),
                    2
                )

            patterns = learning.get_successful_patterns(limit=5)
            if len(patterns) >= 3:
                improvements.append(f"{len(patterns)} padrões identificados")
                self.evolution_data["level"] = max(
                    self.evolution_data.get("level", 1),
                    3
                )

            error_fixes = [
                e for e in learning.entries if e.category == "error_fix"
            ]
            if len(error_fixes) >= 2:
                improvements.append(f"{len(error_fixes)} correções de erros conhecidas")
                self.evolution_data["level"] = max(
                    self.evolution_data.get("level", 1),
                    4
                )

            total_entries = len(learning.entries)
            if total_entries > 20:
                improvements.append("Alta densidade de conhecimento")
                self.evolution_data["level"] = max(
                    self.evolution_data.get("level", 1),
                    5
                )

            avg_confidence = learning._avg_confidence()
            if avg_confidence > 0.7:
                improvements.append(f"Confiança alta: {avg_confidence:.0%}")

            self.evolution_data["last_improvement"] = time.time()
            self._save_evolution()

        except Exception as e:
            logger.warning("except Exception as e suppressed", exc_info=True)

        return {
            "success": True,
            "improvements": improvements,
            "evolution_level": self.evolution_data.get("level", 1),
            "current_stats": learning.get_stats_summary()
        }

    def _self_update(self, description: str, params: dict) -> dict:
        updates = []
        python_files = []
        agents_dir = os.path.join(config.BASE_DIR, "agents")
        for f in os.listdir(agents_dir):
            if f.endswith(".py"):
                python_files.append(os.path.join(agents_dir, f))
        for f in ["engine.py", "tools.py", "main.py", "app.py", "learning.py"]:
            path = os.path.join(config.BASE_DIR, f)
            if os.path.exists(path):
                python_files.append(path)

        for filepath in python_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                if "TOOLS" in content and "def " not in content:
                    continue

                if "pass" in content or "TODO" in content or "..." in content:
                    updates.append({
                        "file": os.path.basename(filepath),
                        "status": "incomplete",
                        "todos_found": content.count("TODO") + content.count("pass")
                    })
                else:
                    updates.append({
                        "file": os.path.basename(filepath),
                        "status": "complete",
                        "size": len(content)
                    })
            except Exception as e:
                updates.append({
                    "file": os.path.basename(filepath),
                    "status": "error",
                    "error": str(e)
                })

        return {
            "success": True,
            "files_checked": len(python_files),
            "updates": updates,
            "auto_update": self.auto_update_enabled
        }

    def _optimize_system(self, description: str, params: dict) -> dict:
        optimizations = []

        try:
            old_context = config.MODEL_CONTEXT_SIZE
            if learning.get_stats_summary().get("total_knowledge", 0) > 10:
                optimizations.append(f"Contexto ativo: {old_context}")

            tool_freq = learning.stats.get("tools_frequency", {})
            if tool_freq:
                top_tool = max(tool_freq, key=tool_freq.get)
                optimizations.append(f"Ferramenta principal: {top_tool}")

            pref_count = len(learning.preferences)
            if pref_count > 3:
                optimizations.append(f"{pref_count} preferências do usuário mapeadas")

            total_convs = learning.stats.get("total_conversations", 0)
            if total_convs > 5:
                optimizations.append(f"Experiência: {total_convs} conversas analisadas")

            avg_confidence = learning._avg_confidence()
            optimizations.append(f"Confiança média: {avg_confidence:.0%}")

            self.evolution_data["optimizations_count"] = (
                self.evolution_data.get("optimizations_count", 0) + 1
            )
            self._save_evolution()

        except Exception as e:
            logger.warning("except Exception as e suppressed", exc_info=True)

        return {
            "success": True,
            "optimizations": optimizations,
            "performance_metrics": learning.get_stats_summary()
        }

    def _load_evolution(self) -> dict:
        default = {
            "level": 1,
            "total_learnings": 0,
            "optimizations_count": 0,
            "last_evolution": 0,
            "last_improvement": 0,
            "skills_acquired": [],
            "evolution_history": []
        }
        if os.path.exists(self.evolution_file):
            try:
                with open(self.evolution_file, "r", encoding="utf-8") as f:
                    return {**default, **json.load(f)}
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self.evolution_file + ".corrupted"
                try:
                    os.replace(self.evolution_file, corrupted)
                except OSError:
                    pass
                logger.warning("Evolucao corrompida em %s: %s. Renomeado para %s.", self.evolution_file, e, corrupted)
        return default

    def _save_evolution(self):
        try:
            tmp = self.evolution_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.evolution_data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.evolution_file)
        except Exception as e:
            logger.warning("Falha ao persistir evolucao: %s", e)

    def get_evolution_report(self) -> dict:
        return {
            "agent": self.name,
            "evolution_level": self.evolution_data.get("level", 1),
            "total_learnings": self.evolution_data.get("total_learnings", 0),
            "optimizations": self.evolution_data.get("optimizations_count", 0),
            "knowledge_entries": len(learning.entries),
            "user_preferences": len(learning.preferences),
            "conversations_analyzed": learning.stats.get("total_conversations", 0),
            "avg_confidence": f"{learning._avg_confidence():.0%}",
            "success_rate": learning.get_stats_summary().get("success_rate", "0%"),
            "auto_update": self.auto_update_enabled,
            "last_evolution": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(self.evolution_data.get("last_evolution", 0))
            ) if self.evolution_data.get("last_evolution") else "Never"
        }