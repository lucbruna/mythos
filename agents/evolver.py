import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import uuid
import hashlib
import threading
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool


@dataclass
class EvolutionStep:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)
    trigger: str = ""
    action: str = ""
    file: str = ""
    before: Dict = field(default_factory=dict)
    after: Dict = field(default_factory=dict)
    success: bool = False
    metrics: Dict = field(default_factory=dict)
    rollback_data: Dict = field(default_factory=dict)


class EvolverAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Evolutor",
            role="Motor de Auto-Evolução",
            description="Evolui o sistema autonomamente: auto-melhora código, busca conhecimento, otimiza, aprende"
        )
        self.capabilities = [
            "auto_improve", "code_evolution", "knowledge_acquisition",
            "system_optimization", "self_update", "skill_learning",
            "pattern_mining", "performance_tuning", "architecture_evolution"
        ]
        self.evolution_file = os.path.join(config.DATA_DIR, "evolution_history.json")
        self.knowledge_file = os.path.join(config.DATA_DIR, "acquired_knowledge.json")
        self.evolution_history: List[EvolutionStep] = []
        self.acquired_knowledge: Dict = {}
        self.auto_evolve_enabled = True
        self.evolution_interval = 300
        self.last_evolution = 0
        self._load_state()

    def _load_state(self):
        if os.path.exists(self.evolution_file):
            try:
                with open(self.evolution_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        raw = data
                        self.last_evolution = 0
                    else:
                        raw = data.get("history", [])
                        self.last_evolution = data.get("last_evolution", 0)
                    step_fields = {"id", "timestamp", "trigger", "action", "file", "before", "after", "success", "metrics", "rollback_data"}
                    self.evolution_history = [EvolutionStep(**{k: v for k, v in e.items() if k in step_fields}) for e in raw]
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self.evolution_file + ".corrupted"
                try:
                    os.replace(self.evolution_file, corrupted)
                except OSError:
                    pass
                logger.warning("Historico de evolucao corrompido em %s: %s. Renomeado para %s.", self.evolution_file, e, corrupted)
        if os.path.exists(self.knowledge_file):
            try:
                with open(self.knowledge_file, 'r', encoding='utf-8') as f:
                    self.acquired_knowledge = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self.knowledge_file + ".corrupted"
                try:
                    os.replace(self.knowledge_file, corrupted)
                except OSError:
                    pass
                logger.warning("Conhecimento adquirido corrompido em %s: %s. Renomeado para %s.", self.knowledge_file, e, corrupted)

    def _save_state(self):
        try:
            data = {
                "history": [asdict(e) for e in self.evolution_history[-100:]],
                "last_evolution": self.last_evolution,
                "total_evolutions": len(self.evolution_history)
            }
            tmp = self.evolution_file + ".tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.evolution_file)
        except Exception as e:
            logger.warning("Falha ao persistir historico de evolucao: %s", e)

        try:
            tmp = self.knowledge_file + ".tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self.acquired_knowledge, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.knowledge_file)
        except Exception as e:
            logger.warning("Falha ao persistir conhecimento adquirido: %s", e)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "auto_improve")
        description = task.get("description", "")
        params = task.get("params", {})

        # Use LLM to reason about evolution opportunities
        if task_type in ("auto_improve", "evolution_report"):
            insight = self.think(
                f"Analyze the current system state and identify the top 3 evolution opportunities.\n"
                f"Task: {description}\nType: {task_type}\n"
                f"Current knowledge base: {len(self.acquired_knowledge)} entries, "
                f"{len(self.evolution_history)} past evolutions.",
                context="Focus on actionable improvements to code quality, performance, and agent capabilities."
            )
            if insight:
                params["llm_insights"] = insight

        if task_type == "auto_improve":
            return self._auto_improve(description, params)
        elif task_type == "code_evolution":
            return self._evolve_code(description, params)
        elif task_type == "knowledge_acquisition":
            return self._acquire_knowledge(description, params)
        elif task_type == "system_optimization":
            return self._optimize_system(description, params)
        elif task_type == "self_update":
            return self._self_update(description, params)
        elif task_type == "learn_skill":
            return self._learn_skill(description, params)
        elif task_type == "evolution_report":
            return self._evolution_report()
        elif task_type == "continuous_evolve":
            return self._continuous_evolve(params)
        else:
            return self._auto_improve(description, params)

    def _auto_improve(self, description: str, params: dict) -> dict:
        results = []

        targets = params.get("targets", ["agents", "tools", "engine", "app"])
        for target in targets:
            if target == "agents":
                results.append(self._improve_agents())
            elif target == "tools":
                results.append(self._improve_tools())
            elif target == "engine":
                results.append(self._improve_engine())
            elif target == "app":
                results.append(self._improve_app())

        knowledge_result = self._acquire_knowledge("auto_improve", {"topics": ["ai agents", "python patterns", "optimization"]})
        results.append(knowledge_result)

        optimization_result = self._optimize_system("auto", {})
        results.append(optimization_result)

        self.last_evolution = time.time()
        self._save_state()

        successful = sum(1 for r in results if r.get("success"))
        return {
            "success": successful > 0,
            "evolutions": results,
            "total_attempts": len(results),
            "successful": successful,
            "message": f"Auto-evolução concluída: {successful}/{len(results)} melhorias aplicadas"
        }

    def _improve_agents(self) -> dict:
        """Analyze all agent source files for code quality issues."""
        try:
            from core.self_modifier import self_modifier
            reports = self_modifier.scan_all_files()
            # Filter only agent files by path
            agent_reports = [
                r for r in reports
                if "agents" in r.get("file", "").replace("\\", "/")
            ]
            issues_found = []
            for r in agent_reports:
                for issue in r.get("issues", []):
                    issues_found.append({
                        "file": issue.get("file", r.get("file", "")),
                        "line": issue.get("line", 0),
                        "severity": issue.get("severity", "info"),
                        "category": issue.get("type", "style"),
                        "message": issue.get("message", ""),
                        "suggestion": issue.get("suggestion", ""),
                    })
            return {
                "success": True,
                "target": "agents",
                "files_analyzed": len(agent_reports),
                "issues_found": len(issues_found),
                "issues": issues_found[:30],
                "message": f"Analisados {len(agent_reports)} arquivos, encontrados {len(issues_found)} problemas"
            }
        except Exception as e:
            return {"success": False, "target": "agents", "error": str(e)}

    def _improve_tools(self) -> dict:
        """Analyze all tool definitions and suggest improvements."""
        try:
            from tools.tools import TOOLS
            improvements = []
            for name, tool in TOOLS.items():
                fn = tool.get("function")
                params = tool.get("params", [])
                if not params and name not in ("get_system_info", "get_python_packages",
                    "check_internet_connection", "get_cache_stats", "get_knowledge_stats",
                    "get_my_profile", "preload_cache", "edit_photo_status"):
                    improvements.append(f"{name}: sem parâmetros - verificar se precisa")
            return {
                "success": True,
                "target": "tools",
                "total_tools": len(TOOLS),
                "improvements_suggested": improvements,
                "message": f"Analisadas {len(TOOLS)} ferramentas, {len(improvements)} sugestões"
            }
        except Exception as e:
            return {"success": False, "target": "tools", "error": str(e)}

    def _improve_engine(self) -> dict:
        """Analyze engine configuration and suggest optimizations."""
        try:
            from core import config
            suggestions = []
            if config.MODEL_THREADS < 2:
                suggestions.append("Aumentar MODEL_THREADS para usar mais núcleos CPU")
            if config.PARALLEL_MAX_WORKERS < 2:
                suggestions.append("Aumentar PARALLEL_MAX_WORKERS para mais paralelismo")
            if config.MODEL_CONTEXT_SIZE < 2048:
                suggestions.append("Aumentar MODEL_CONTEXT_SIZE para melhor contexto")

            # Log current engine stats
            try:
                from core.cache_manager import cache
                cache_stats = cache.get_full_stats()
                cache_hits = cache_stats.get("hits", 0)
                cache_misses = cache_stats.get("misses", 1)
                hit_rate = cache_hits / max(cache_hits + cache_misses, 1)
                if hit_rate < 0.3:
                    suggestions.append(f"Hit rate do cache baixo ({hit_rate:.0%}) - revisar padrões")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

            return {
                "success": True,
                "target": "engine",
                "suggestions": suggestions,
                "config_snapshot": {
                    "threads": config.MODEL_THREADS,
                    "context_size": config.MODEL_CONTEXT_SIZE,
                    "parallel_workers": config.PARALLEL_MAX_WORKERS,
                    "gpu_enabled": config.GPU_ENABLED,
                },
                "message": f"Engine analisado: {len(suggestions)} sugestões de melhoria"
            }
        except Exception as e:
            return {"success": False, "target": "engine", "error": str(e)}

    def _improve_app(self) -> dict:
        """Analyze web application and dashboard config."""
        try:
            from core import config
            improvements = []

            # Check debug mode
            if config.DEBUG:
                improvements.append("DEBUG ativado - desabilitar em produção")

            # Check gpu layers
            if config.MODEL_GPU_LAYERS < 0:
                improvements.append("MODEL_GPU_LAYERS=-1 (todas as camadas na GPU) - monitorar VRAM")

            # Check GPU memory
            if config.GPU_MEMORY_FRACTION < 0.5:
                improvements.append(f"GPU_MEMORY_FRACTION baixo ({config.GPU_MEMORY_FRACTION})")
            elif config.GPU_MEMORY_FRACTION > 0.95:
                improvements.append(f"GPU_MEMORY_FRACTION alto ({config.GPU_MEMORY_FRACTION}) - risco de OOM")

            # Suggest Fable 5 optimizations
            if not config.PROMPT_CACHE_ENABLED:
                improvements.append("Ativar PROMPT_CACHE_ENABLED para melhor performance")
            if not config.ASYNC_PIPELINE_ENABLED:
                improvements.append("Ativar ASYNC_PIPELINE_ENABLED para processamento paralelo")

            return {
                "success": True,
                "target": "app",
                "improvements": improvements,
                "message": f"App analisado: {len(improvements)} melhorias identificadas"
            }
        except Exception as e:
            return {"success": False, "target": "app", "error": str(e)}

    def _evolve_code(self, description: str, params: dict) -> dict:
        target_file = params.get("file", "")

        if not target_file or not os.path.exists(target_file):
            return {"success": False, "error": f"Arquivo não encontrado: {target_file}"}

        try:
            from core.self_modifier import self_modifier

            # Phase 1: Static analysis
            report = self_modifier.analyze_file(target_file)
            if report.has_syntax_errors:
                return {"success": False, "error": f"Erros de sintaxe em {target_file}", "report": report}

            # Phase 2: LLM-powered suggestions
            suggestions = self_modifier.suggest_improvements(target_file)

            step = EvolutionStep(
                trigger="code_evolution",
                action=f"Analyzed {target_file}",
                before={"file": target_file, "complexity": report.complexity_score},
                after={"suggestions_count": len(suggestions.get("llm_suggestions", []))},
                success=True,
            )
            self.evolution_history.append(step)
            self._save_state()

            return {
                "success": True,
                "file": target_file,
                "analysis": {
                    "lines": report.lines,
                    "functions": report.functions,
                    "classes": report.classes,
                    "complexity": round(report.complexity_score, 2),
                    "issues": len(report.issues),
                    "maintainability": round(report.maintainability_score, 2),
                },
                "issues": [
                    {"line": i.line, "severity": i.severity, "message": i.message, "suggestion": i.suggestion}
                    for i in report.issues
                ],
                "llm_suggestions": suggestions.get("llm_suggestions", []),
                "message": (
                    f"Análise concluída: {report.lines} linhas, {report.functions} funções, "
                    f"{len(report.issues)} issues encontradas"
                ),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _acquire_knowledge(self, description: str, params: dict) -> dict:
        topics = params.get("topics", [])
        if not topics:
            topics = self._extract_topics_from_description(description)

        sources = params.get("sources", ["duckduckgo", "wikipedia", "github"])
        max_per_topic = params.get("max_per_topic", 3)

        acquired = []
        from agents.web_scraper import WebScraperAgent
        scraper = WebScraperAgent()

        for topic in topics[:5]:
            try:
                result = scraper._web_search(topic, {"query": topic, "sources": sources, "max_results": max_per_topic})
                if result.get("success"):
                    for item in result.get("results", []):
                        knowledge_id = hashlib.md5(f"{topic}{item['url']}".encode()).hexdigest()[:12]
                        if knowledge_id not in self.acquired_knowledge:
                            self.acquired_knowledge[knowledge_id] = {
                                "topic": topic,
                                "title": item.get("title", ""),
                                "url": item.get("url", ""),
                                "snippet": item.get("snippet", ""),
                                "source": item.get("source", ""),
                                "acquired_at": time.time(),
                                "confidence": 0.6,
                                "tags": [topic.lower().replace(" ", "_")]
                            }
                            acquired.append(item.get("title", "")[:80])
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if acquired:
            self._save_state()

        return {
            "success": len(acquired) > 0,
            "topics_researched": topics,
            "knowledge_acquired": len(acquired),
            "items": acquired[:10],
            "total_knowledge_base": len(self.acquired_knowledge)
        }

    def _extract_topics_from_description(self, description: str) -> List[str]:
        import re
        words = re.findall(r'\b[a-zA-Z]{4,}\b', description.lower())
        stop_words = {'para', 'com', 'uma', 'mais', 'muito', 'sobre', 'como', 'fazer', 'criar', 'usar'}
        topics = [w for w in words if w not in stop_words]
        return list(set(topics))[:5]

    def _optimize_system(self, description: str, params: dict) -> dict:
        optimizations = []

        cache_result = call_tool("preload_cache")
        if cache_result.get("success"):
            optimizations.append("Cache pré-carregado")

        from core.cache_manager import cache
        cache.optimize()
        optimizations.append("Cache otimizado")

        from core.learning import learning
        learning._calculate_stats()
        optimizations.append("Estatísticas de aprendizado recalculadas")

        try:
            from core.database import db
            db.vacuum()
            optimizations.append("Banco de dados otimizado (VACUUM)")
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return {
            "success": True,
            "optimizations": optimizations,
            "message": f"{len(optimizations)} otimizações aplicadas"
        }

    def _self_update(self, description: str, params: dict) -> dict:
        updates = []
        component = params.get("component", "all")

        if component in ("all", "models"):
            try:
                from llm.model_manager import manager as model_manager
                model_manager.check_updates()
                updates.append("Índice de modelos atualizado")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if component in ("all", "plugins"):
            try:
                from core.plugin_loader import plugin_loader
                plugin_loader.discover_plugins()
                updates.append("Plugins recarregados")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if component in ("all", "knowledge"):
            try:
                from core.online_manager import online
                online.update_status()
                updates.append("Status online verificado")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return {
            "success": True,
            "component": component,
            "updates": updates,
            "message": f"Auto-atualização: {', '.join(updates) if updates else 'nenhuma'}"
        }

    def _learn_skill(self, description: str, params: dict) -> dict:
        skill_name = params.get("skill", description)
        skill_code = params.get("code", "")
        category = params.get("category", "general")

        if not skill_code:
            return {"success": False, "error": "Código da skill não fornecido"}

        skills_dir = os.path.join(config.PLUGINS_DIR, "skills")
        os.makedirs(skills_dir, exist_ok=True)

        skill_file = os.path.join(skills_dir, f"{skill_name.lower().replace(' ', '_')}.py")
        with open(skill_file, 'w', encoding='utf-8') as f:
            f.write(skill_code)

        return {
            "success": True,
            "skill": skill_name,
            "file": skill_file,
            "category": category,
            "message": f"Skill '{skill_name}' aprendida e salva"
        }

    def _evolution_report(self) -> dict:
        return {
            "success": True,
            "total_evolutions": len(self.evolution_history),
            "last_evolution": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.last_evolution)) if self.last_evolution else "Nunca",
            "auto_evolve_enabled": self.auto_evolve_enabled,
            "knowledge_base_size": len(self.acquired_knowledge),
            "recent_evolutions": [asdict(e) for e in self.evolution_history[-10:]],
            "capabilities": self.capabilities
        }

    def _continuous_evolve(self, params: dict) -> dict:
        interval = params.get("interval", 300)
        max_cycles = params.get("max_cycles", 0)

        def _loop():
            cycles = 0
            while self.auto_evolve_enabled and (max_cycles == 0 or cycles < max_cycles):
                if time.time() - self.last_evolution >= interval:
                    self._auto_improve("continuous", {})
                time.sleep(60)
                cycles += 1

        thread = threading.Thread(target=_loop, daemon=True)
        thread.start()
        return {"success": True, "message": "Evolução contínua iniciada em thread separada"}

    def get_status(self) -> dict:
        base = super().get_status()
        base.update({
            "auto_evolve_enabled": self.auto_evolve_enabled,
            "evolution_interval": self.evolution_interval,
            "total_evolutions": len(self.evolution_history),
            "knowledge_base_size": len(self.acquired_knowledge),
            "last_evolution": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.last_evolution)) if self.last_evolution else "Nunca"
        })
        return base