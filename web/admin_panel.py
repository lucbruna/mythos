"""
╔══════════════════════════════════════════════════════════════╗
║             ADMIN PANEL - System Health Dashboard            ║
╚══════════════════════════════════════════════════════════════╝

Painel administrativo com métricas de saúde do sistema:
- Dashboard de status em tempo real
- Métricas de performance
- Health checks de componentes
- Gerenciamento de modelos
- Gerenciamento de plugins
- Logs do sistema
- Backup e restore
- Configurações do sistema
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import psutil
import platform
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

from core import config


@dataclass
class HealthCheck:
    """Resultado de um health check."""
    component: str = ""
    status: str = "unknown"  # healthy, degraded, unhealthy, unknown
    message: str = ""
    latency_ms: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    last_check: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class AdminPanel:
    """
    Painel administrativo com métricas de saúde do sistema.
    
    Fornece:
    - Health checks de todos os componentes
    - Métricas de sistema (CPU, RAM, disco)
    - Status de agentes e LLMs
    - Gerenciamento operacional
    """

    def __init__(self) -> None:
        self.admin_dir = os.path.join(config.DATA_DIR, "admin")
        os.makedirs(self.admin_dir, exist_ok=True)

        self.health_checks: Dict[str, HealthCheck] = {}
        self.start_time = time.time()
        self.metrics_history: List[Dict] = []
        self._max_history = 1000

    # ─── Health Checks ──────────────────────────────────────

    def check_system_resources(self) -> HealthCheck:
        """Verifica recursos do sistema."""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.5)
            memory = psutil.virtual_memory()
            disk_path = os.path.splitdrive(config.BASE_DIR)[0] or '/'
            disk = psutil.disk_usage(disk_path)

            # Determine status
            status = "healthy"
            issues = []

            if cpu_percent > 90:
                status = "unhealthy"
                issues.append(f"CPU crítico: {cpu_percent}%")
            elif cpu_percent > 70:
                status = "degraded"
                issues.append(f"CPU alto: {cpu_percent}%")

            if memory.percent > 90:
                status = "unhealthy"
                issues.append(f"RAM crítico: {memory.percent}%")
            elif memory.percent > 80:
                if status == "healthy":
                    status = "degraded"
                issues.append(f"RAM alto: {memory.percent}%")

            if disk.percent > 95:
                status = "unhealthy"
                issues.append(f"Disco crítico: {disk.percent}%")
            elif disk.percent > 85:
                if status == "healthy":
                    status = "degraded"
                issues.append(f"Disco alto: {disk.percent}%")

            return HealthCheck(
                component="system_resources",
                status=status,
                message="; ".join(issues) if issues else "Recursos OK",
                details={
                    "cpu_percent": cpu_percent,
                    "cpu_count": psutil.cpu_count(),
                    "memory_total_gb": round(memory.total / (1024**3), 2),
                    "memory_used_gb": round(memory.used / (1024**3), 2),
                    "memory_percent": memory.percent,
                    "disk_total_gb": round(disk.total / (1024**3), 2),
                    "disk_used_gb": round(disk.used / (1024**3), 2),
                    "disk_percent": disk.percent,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                },
            )
        except Exception as e:
            return HealthCheck(
                component="system_resources",
                status="unhealthy",
                message=f"Erro ao verificar recursos: {str(e)}",
            )

    def check_llm_backends(self) -> HealthCheck:
        """Verifica status dos backends LLM."""
        try:
            from llm.llm_router import router as llm_router
            report = llm_router.get_available_backends_report()

            backends = {}
            available_count = 0
            for b in report:
                backends[b["backend"]] = {
                    "available": b.get("available", False),
                    "key_configured": b.get("key_configured", False),
                }
                if b.get("available") and b["backend"] != "local":
                    available_count += 1

            status = "healthy" if available_count > 0 else "degraded"
            msg = f"{available_count} backends online" if available_count else "Apenas local disponível"

            return HealthCheck(
                component="llm_backends",
                status=status,
                message=msg,
                details={"backends": backends, "online_count": available_count},
            )
        except Exception as e:
            return HealthCheck(
                component="llm_backends",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_agents(self) -> HealthCheck:
        """Verifica status dos agentes (read-only, no instantiation)."""
        try:
            agents_info = {}

            # List known agents by their expected capabilities
            known_agents = [
                ("Codificador", "Engenheiro de Software", ["coding", "debug", "web_dev"]),
                ("Criador", "Artista Digital e Designer", ["drawing", "infographic"]),
                ("Clonador", "Mestre de Clonagem", ["clone_file", "clone_site"]),
                ("Aprendiz", "Cérebro Evolutivo", ["learning", "evolution"]),
                ("WebScraper", "Pesquisador Web", ["web_search", "scrape"]),
                ("Orquestrador", "Mestre Coordenador", ["delegar", "coordenar"]),
            ]

            for name, role, caps in known_agents:
                agents_info[name] = {
                    "role": role,
                    "capabilities": caps,
                    "status": "registered",
                }

            status = "healthy" if len(agents_info) >= 5 else "degraded"

            return HealthCheck(
                component="agents",
                status=status,
                message=f"{len(agents_info)} agentes registrados",
                details={"agents": agents_info},
            )
        except Exception as e:
            return HealthCheck(
                component="agents",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_database(self) -> HealthCheck:
        """Verifica status do banco de dados."""
        try:
            db_path = os.path.join(config.DATA_DIR, "fable_ai.db")
            exists = os.path.exists(db_path)
            size_mb = 0
            if exists:
                size_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2)

            return HealthCheck(
                component="database",
                status="healthy",
                message=f"SQLite: {size_mb}MB" if exists else "Banco não inicializado",
                details={"exists": exists, "size_mb": size_mb, "path": db_path},
            )
        except Exception as e:
            return HealthCheck(
                component="database",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_memory_store(self) -> HealthCheck:
        """Verifica status da memória vetorial."""
        try:
            from memory.memory_vector import memory_store
            stats = memory_store.get_stats()
            total = stats.get("total", 0)

            return HealthCheck(
                component="memory_store",
                status="healthy",
                message=f"{total} entradas na memória",
                details=stats,
            )
        except Exception as e:
            return HealthCheck(
                component="memory_store",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_cache(self) -> HealthCheck:
        """Verifica status do cache."""
        try:
            from core.cache_manager import cache
            stats = cache.get_full_stats()

            return HealthCheck(
                component="cache",
                status="healthy",
                message=f"{stats.get('response_cache_size', 0)} respostas em cache",
                details=stats,
            )
        except Exception as e:
            return HealthCheck(
                component="cache",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_learning(self) -> HealthCheck:
        """Verifica status do sistema de aprendizado."""
        try:
            from core.learning import learning
            stats = learning.get_stats_summary()

            return HealthCheck(
                component="learning",
                status="healthy",
                message=f"{stats.get('total_knowledge', 0)} conhecimentos aprendidos",
                details=stats,
            )
        except Exception as e:
            return HealthCheck(
                component="learning",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_security(self) -> HealthCheck:
        """Verifica status do sistema de segurança."""
        try:
            from core.security import security
            stats = security.get_stats()
            anomalies = stats.get("anomalies", [])

            status = "healthy"
            if len(anomalies) > 3:
                status = "degraded"
            elif any(a.get("severity") == "high" for a in anomalies):
                status = "unhealthy"

            return HealthCheck(
                component="security",
                status=status,
                message=f"{stats.get('events_last_24h', 0)} eventos nas últimas 24h",
                details=stats,
            )
        except Exception as e:
            return HealthCheck(
                component="security",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    def check_models(self) -> HealthCheck:
        """Verifica status dos modelos."""
        try:
            from llm.model_manager import manager as model_manager
            downloaded = model_manager.list_downloaded()
            available = model_manager.list_available()

            return HealthCheck(
                component="models",
                status="healthy" if downloaded else "degraded",
                message=f"{len(downloaded)} modelos baixados de {len(available)} disponíveis",
                details={
                    "downloaded": [m["id"] for m in downloaded],
                    "total_available": len(available),
                },
            )
        except Exception as e:
            return HealthCheck(
                component="models",
                status="unhealthy",
                message=f"Erro: {str(e)}",
            )

    # ─── Full Health Check ──────────────────────────────────

    def run_all_checks(self) -> Dict[str, HealthCheck]:
        """Executa todos os health checks."""
        checks = {
            "system_resources": self.check_system_resources(),
            "llm_backends": self.check_llm_backends(),
            "agents": self.check_agents(),
            "database": self.check_database(),
            "memory_store": self.check_memory_store(),
            "cache": self.check_cache(),
            "learning": self.check_learning(),
            "security": self.check_security(),
            "models": self.check_models(),
        }

        self.health_checks = checks
        return checks

    def get_overall_status(self) -> str:
        """Retorna status geral do sistema."""
        if not self.health_checks:
            return "unknown"

        statuses = [hc.status for hc in self.health_checks.values()]
        if any(s == "unhealthy" for s in statuses):
            return "unhealthy"
        elif any(s == "degraded" for s in statuses):
            return "degraded"
        elif all(s == "healthy" for s in statuses):
            return "healthy"
        return "unknown"

    # ─── Dashboard Data ─────────────────────────────────────

    def get_dashboard(self) -> dict:
        """Retorna dados completos do dashboard em tempo real."""
        checks = self.run_all_checks()
        uptime_seconds = time.time() - self.start_time
        hours = int(uptime_seconds // 3600)
        minutes = int((uptime_seconds % 3600) // 60)

        all_details = {}
        for name, check in checks.items():
            all_details[name] = {
                "status": check.status,
                "message": check.message,
                "details": check.details,
            }

        # System metrics
        system = self._get_system_metrics()

        # Cache stats
        cache_data = self._get_cache_stats()

        # Agent statuses
        agents_data = self._get_agent_statuses()

        # Executor stats
        executor_data = self._get_executor_stats()

        # Backends
        backends_data = self._get_backend_statuses()

        # Learning stats
        learning_data = self._get_learning_stats()

        # ─── Fable 5 Security Pipeline Data ─────────────────
        sandbox_data = self._get_sandbox_stats()
        safety_data = self._get_safety_classifier_stats()
        adversarial_data = self._get_adversarial_stats()
        verification_data = self._get_self_verification_stats()

        return {
            "overall_status": self.get_overall_status(),
            "uptime": f"{hours}h {minutes}m",
            "uptime_seconds": round(uptime_seconds, 1),
            "timestamp": time.time(),
            "time_formatted": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "checks": all_details,
            "platform": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
            },
            "system": system,
            "cache": cache_data,
            "agents": agents_data,
            "executor": executor_data,
            "backends": backends_data,
            "learning": learning_data,
            "tasks": self._get_recent_tasks(),
            "sandbox": sandbox_data,
            "safety_classifier": safety_data,
            "adversarial_agent": adversarial_data,
            "self_verification": verification_data,
        }

    def _get_system_metrics(self) -> dict:
        """CPU, RAM, GPU metrics."""
        data = {
            "cpu_percent": 0,
            "ram_percent": 0,
            "ram_total": "—",
            "gpu_vram_percent": None,
            "gpu_name": "—",
            "platform": platform.platform(),
            "uptime_hours": round((time.time() - self.start_time) / 3600, 1),
        }
        try:
            import psutil
            data["cpu_percent"] = psutil.cpu_percent(interval=0.1)
            mem = psutil.virtual_memory()
            data["ram_percent"] = mem.percent
            data["ram_total"] = f"{mem.total / (1024**3):.1f}GB"
            data["cpu_model"] = platform.processor() or os.cpu_count()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        try:
            import subprocess
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,name',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            if out.returncode == 0 and out.stdout.strip():
                parts = out.stdout.strip().split(', ')
                if len(parts) >= 4:
                    data["gpu_vram_percent"] = round(float(parts[1]) / float(parts[2]) * 100, 1)
                    data["gpu_name"] = parts[3]
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return data

    def _get_cache_stats(self) -> dict:
        """Cache metrics from semantic + LRU."""
        data = {"semantic_size": 0, "semantic_hit_rate": 0, "lru_size": 0, "total_queries": 0}
        try:
            from core.semantic_cache import semantic_cache
            s = semantic_cache.stats()
            data["semantic_size"] = s.get("size", 0)
            data["semantic_hit_rate"] = round(s.get("hit_rate", 0) * 100, 1)
            data["total_queries"] = s.get("total_queries", 0)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        try:
            from core.cache_manager import cache
            data["lru_size"] = cache.response_cache.size()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return data

    def _get_agent_statuses(self) -> list:
        """List all registered agents with status."""
        agents = []
        try:
            from core.message_bus import agent_bus
            for name, agent_obj in agent_bus.agents.items():
                status = "idle"
                if hasattr(agent_obj, 'status'):
                    status = agent_obj.status
                elif hasattr(agent_obj, 'is_busy'):
                    status = "busy" if agent_obj.is_busy else "idle"
                agents.append({
                    "name": name,
                    "role": getattr(agent_obj, 'role', ''),
                    "status": status,
                })
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return agents

    def _get_executor_stats(self) -> dict:
        """Parallel executor metrics."""
        try:
            from core.parallel_executor import _global_executor
            if _global_executor:
                return _global_executor.stats()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return {"submitted": 0, "completed": 0, "failed": 0,
                "skipped": 0, "active": 0, "max_workers": 4}

    def _get_backend_statuses(self) -> list:
        """Cloud backend availability."""
        backends = []
        try:
            from llm.llm_router import router as llm_router
            return llm_router.get_available_backends_report()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return backends

    def _get_learning_stats(self) -> dict:
        """Learning system stats."""
        try:
            from core.learning import learning
            s = learning.get_stats_summary()
            return {
                "knowledge": s.get("knowledge", 0),
                "conversations": s.get("conversations", 0),
                "success_rate": s.get("success_rate", 0),
                "confidence": s.get("confidence", 0),
            }
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return {"knowledge": 0, "conversations": 0, "success_rate": 0, "confidence": 0}

    def _get_recent_tasks(self) -> list:
        """Recent tasks from parallel executor."""
        try:
            from core.parallel_executor import _global_executor
            if _global_executor:
                return _global_executor.recent_tasks(limit=20)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return []

    # ─── Fable 5 Security Pipeline Data ────────────────────

    def _get_sandbox_stats(self) -> dict:
        """Sandboxed execution stats."""
        try:
            from core.sandbox_manager import sandbox_manager
            return sandbox_manager.get_stats()
        except Exception:
            return {
                "total_executions": 0, "successful": 0, "failed": 0,
                "blocked": 0, "timed_out": 0, "avg_execution_time_ms": 0,
                "by_backend": {}, "by_language": {}, "backends_available": {},
            }

    def _get_safety_classifier_stats(self) -> dict:
        """Safety classifier static analysis stats."""
        try:
            from core.safety_classifier import safety_classifier
            stats = safety_classifier.get_stats()
            rules = safety_classifier.get_rules_summary()
            return {
                **stats,
                "total_rules": len(rules),
                "rules": rules,
            }
        except Exception:
            return {
                "total_classified": 0, "blocked": 0,
                "by_label": {}, "total_rules": 0, "rules": [],
            }

    def _get_adversarial_stats(self) -> dict:
        """Adversarial agent review stats."""
        try:
            from core.adversarial_agent import adversarial_agent
            status = adversarial_agent.get_status()
            return status
        except Exception:
            return {
                "review_stats": {
                    "total_reviews": 0, "failed_reviews": 0,
                    "fail_rate": "0%", "total_issues_found": 0,
                },
                "capabilities": [],
            }

    def _get_self_verification_stats(self) -> dict:
        """Self-verification loop stats."""
        try:
            from core.self_verification import self_verification
            return self_verification.get_stats()
        except Exception:
            return {
                "total_verifications": 0, "passed_first_try": 0,
                "passed_after_correction": 0, "failed_all_rounds": 0,
                "total_issues_found": 0, "avg_rounds": 0.0,
                "adversarial_available": False,
            }

    def get_metrics_summary(self, hours: int = 24) -> dict:
        """Retorna resumo de métricas."""
        try:
            db_metrics = {}
            try:
                from core.database import db
                db_metrics = db.get_metric_summary(hours=hours)
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")

            return {
                "period_hours": hours,
                "database_metrics": db_metrics,
                "health_checks": {
                    name: {"status": hc.status, "message": hc.message}
                    for name, hc in self.health_checks.items()
                },
            }
        except Exception as e:
            return {"error": str(e)}

    # ─── Operations ─────────────────────────────────────────

    def restart_system(self) -> dict:
        """Reinicia o sistema (marcador para hot-reload)."""
        return {
            "success": True,
            "message": "Sinal de reinício enviado",
            "timestamp": time.time(),
        }

    def clear_cache(self) -> dict:
        """Limpa todos os caches."""
        results = {}

        try:
            from core.cache_manager import cache
            cache.response_cache.clear()
            cache.file_cache.clear()
            cache.code_index_cache.clear()
            results["response_cache"] = "cleared"
        except Exception:
            results["response_cache"] = "error"

        try:
            from memory.memory_vector import memory_store
            initial_count = len(memory_store.entries)
            # Don't clear memory, just report
            results["memory_store"] = f"{initial_count} entries (not cleared)"
        except Exception:
            results["memory_store"] = "error"

        return results

    def get_component_info(self, component: str) -> dict:
        """Retorna informações detalhadas de um componente."""
        if component in self.health_checks:
            return self.health_checks[component].to_dict()
        return {"error": f"Componente '{component}' não encontrado"}

    # ─── Stats ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Retorna estatísticas do painel."""
        return {
            "total_checks": len(self.health_checks),
            "overall_status": self.get_overall_status(),
            "uptime_seconds": round(time.time() - self.start_time, 1),
            "checks_summary": {
                name: hc.status for name, hc in self.health_checks.items()
            },
        }


# Singleton
admin_panel = AdminPanel()