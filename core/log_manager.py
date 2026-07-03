"""
╔══════════════════════════════════════════════════════════════╗
║             LOG MANAGER - Structured Logging System          ║
╚══════════════════════════════════════════════════════════════╝

Sistema de logging estruturado:
- Logs por componente (agentes, engine, API, segurança)
- Rotação de arquivos automáticas
- Níveis de severidade (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Logs em formato JSON para análise
- Filtragem por componente e severidade
- Armazenamento em disco e memória
"""

import os
import json
import time
import logging
import logging.handlers
import traceback
import threading
from typing import Optional, Dict, List, Any
from datetime import datetime
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict

from core import config


# ─── Log Levels ──────────────────────────────────────────────
LEVELS = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}


@dataclass
class LogEntry:
    """Uma entrada de log estruturada."""
    id: str = ""
    timestamp: float = field(default_factory=time.time)
    level: str = "INFO"
    component: str = "system"
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    source_file: str = ""
    source_line: int = 0
    exception: str = ""
    duration_ms: float = 0.0
    user_id: str = ""
    session_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class LogManager:
    """
    Gerencia logging estruturado para todo o sistema.
    
    Componentes suportados:
    - engine: Motor de inferência LLM
    - orchestrator: Orquestrador de agentes
    - agents: Agentes especializados
    - api: Rotas Flask/SocketIO
    - security: Segurança e sandbox
    - cache: Sistema de cache
    - memory: Memória vetorial
    - learning: Sistema de aprendizado
    - plugin: Carregador de plugins
    - model: Gerenciamento de modelos
    - backup: Sistema de backup
    - updater: Sistema de atualização
    """

    def __init__(self) -> None:
        self.log_dir = os.path.join(config.BASE_DIR, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        # In-memory log buffer (ring buffer)
        self._buffer: deque = deque(maxlen=2000)
        self._lock = threading.Lock()

        # Statistics
        self._stats = defaultdict(lambda: {"count": 0, "errors": 0, "last": 0})
        self._session_start = time.time()
        self._session_id = f"session_{int(self._session_start)}"

        # Component filters
        self._enabled_components = set()  # Empty = all enabled
        self._disabled_components = set()
        self._min_level = "DEBUG"

        # Setup file handlers
        self._setup_handlers()

    def _setup_handlers(self):
        """Configura handlers de arquivo com rotação."""
        # Main log file
        self.main_handler = logging.handlers.RotatingFileHandler(
            os.path.join(self.log_dir, "system.log"),
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        self.main_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )

        # Error-only log file
        self.error_handler = logging.handlers.RotatingFileHandler(
            os.path.join(self.log_dir, "errors.log"),
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=3,
            encoding="utf-8"
        )
        self.error_handler.setLevel(logging.ERROR)
        self.error_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )

        # Component-specific log file
        self.component_handler = logging.handlers.RotatingFileHandler(
            os.path.join(self.log_dir, "components.log"),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8"
        )
        self.component_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(message)s")
        )

        # JSON structured log path (written directly, not via handler)
        self.json_log_path = os.path.join(self.log_dir, "structured.jsonl")

    def _should_log(self, level: str, component: str) -> bool:
        """Verifica se deve registrar este log."""
        if component in self._disabled_components:
            return False
        if self._enabled_components and component not in self._enabled_components:
            return False
        if LEVELS.get(level, 0) < LEVELS.get(self._min_level, 0):
            return False
        return True

    def _record(self, level: str, component: str, message: str,
                details: dict = None, tags: list = None,
                exception: str = "", duration_ms: float = 0.0,
                source_file: str = "", source_line: int = 0):
        """Registra uma entrada de log."""
        if not self._should_log(level, component):
            return

        import hashlib
        entry_id = hashlib.md5(
            f"{time.time()}{component}{message}".encode()
        ).hexdigest()[:12]

        entry = LogEntry(
            id=entry_id,
            timestamp=time.time(),
            level=level,
            component=component,
            message=message,
            details=details or {},
            tags=tags or [],
            source_file=source_file,
            source_line=source_line,
            exception=exception,
            duration_ms=duration_ms,
            session_id=self._session_id,
        )

        with self._lock:
            self._buffer.append(entry)
            self._stats[component]["count"] += 1
            if level in ("ERROR", "CRITICAL"):
                self._stats[component]["errors"] += 1
            self._stats[component]["last"] = time.time()

        # Write to structured JSON log
        try:
            json_path = os.path.join(self.log_dir, "structured.jsonl")
            with open(json_path, "a", encoding="utf-8") as f:
                f.write(entry.to_json() + "\n")
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # Write to standard log files
        std_level = getattr(logging, level, logging.INFO)
        log_line = f"[{component}] {message}"
        if details:
            log_line += f" | {json.dumps(details, ensure_ascii=False)}"
        if exception:
            log_line += f" | EXCEPTION: {exception}"

        record = logging.LogRecord(
            name=component, level=std_level, pathname="",
            lineno=0, msg=log_line, args=(), exc_info=None
        )

        try:
            self.main_handler.emit(record)
            if std_level >= logging.ERROR:
                self.error_handler.emit(record)
            self.component_handler.emit(record)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # Audit to database
        try:
            from core.database import db
            if level in ("WARNING", "ERROR", "CRITICAL"):
                db.audit(component, message, details=details)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Public API ──────────────────────────────────────────

    def debug(self, component: str, message: str, **kwargs):
        """Registra log de debug."""
        self._record("DEBUG", component, message, **kwargs)

    def info(self, component: str, message: str, **kwargs):
        """Registra log informativo."""
        self._record("INFO", component, message, **kwargs)

    def warning(self, component: str, message: str, **kwargs):
        """Registra log de aviso."""
        self._record("WARNING", component, message, **kwargs)

    def error(self, component: str, message: str, exception: str = "", **kwargs):
        """Registra log de erro."""
        if not exception:
            exception = traceback.format_exc()
        self._record("ERROR", component, message, exception=exception, **kwargs)

    def critical(self, component: str, message: str, exception: str = "", **kwargs):
        """Registra log crítico."""
        if not exception:
            exception = traceback.format_exc()
        self._record("CRITICAL", component, message, exception=exception, **kwargs)

    def log_agent_task(self, agent_name: str, task_type: str, success: bool,
                       duration_ms: float = 0, details: dict = None):
        """Registra execução de tarefa de agente."""
        level = "INFO" if success else "WARNING"
        self._record(
            level, "agents",
            f"Agente '{agent_name}' executou tarefa '{task_type}' - {'✅ Sucesso' if success else '❌ Falha'}",
            details=details or {},
            tags=["agent_task", agent_name, task_type],
            duration_ms=duration_ms,
        )

    def log_api_request(self, method: str, path: str, status_code: int,
                        duration_ms: float = 0, user: str = ""):
        """Registra requisição de API."""
        level = "INFO" if status_code < 400 else "WARNING" if status_code < 500 else "ERROR"
        self._record(
            level, "api",
            f"{method} {path} → {status_code}",
            details={"method": method, "path": path, "status": status_code, "user": user},
            tags=["http"],
            duration_ms=duration_ms,
        )

    def log_security_event(self, event_type: str, message: str,
                           details: dict = None, severity: str = "WARNING"):
        """Registra evento de segurança."""
        self._record(
            severity, "security",
            f"[{event_type}] {message}",
            details=details or {},
            tags=["security", event_type],
        )

    def log_model_event(self, event: str, model_name: str = "",
                        details: dict = None):
        """Registra evento de modelo."""
        self._record(
            "INFO", "model",
            f"[{event}] {model_name}",
            details=details or {},
            tags=["model", event],
        )

    def log_plugin_event(self, plugin_name: str, event: str, success: bool = True):
        """Registra evento de plugin."""
        level = "INFO" if success else "WARNING"
        self._record(
            level, "plugin",
            f"Plugin '{plugin_name}': {event}",
            tags=["plugin", plugin_name],
        )

    # ─── Queries ─────────────────────────────────────────────

    def get_recent(self, limit: int = 50, component: str = None,
                   level: str = None) -> list:
        """Retorna logs recentes filtrados."""
        with self._lock:
            entries = list(self._buffer)

        if component:
            entries = [e for e in entries if e.component == component]
        if level:
            entries = [e for e in entries if e.level == level]

        return [e.to_dict() for e in entries[-limit:]]

    def search(self, query: str, limit: int = 50) -> list:
        """Busca nos logs por texto."""
        query_lower = query.lower()
        with self._lock:
            entries = list(self._buffer)

        results = [e for e in entries if query_lower in e.message.lower()
                   or query_lower in e.component.lower()]

        return [e.to_dict() for e in results[-limit:]]

    def get_stats(self) -> dict:
        """Retorna estatísticas de logging."""
        with self._lock:
            total = sum(s["count"] for s in self._stats.values())
            errors = sum(s["errors"] for s in self._stats.values())

        return {
            "total_logs": total,
            "total_errors": errors,
            "buffer_size": len(self._buffer),
            "buffer_max": self._buffer.maxlen,
            "session_id": self._session_id,
            "session_duration_s": round(time.time() - self._session_start, 1),
            "components": dict(self._stats),
            "log_dir": self.log_dir,
            "log_files": [f for f in os.listdir(self.log_dir) if f.endswith(('.log', '.jsonl'))],
        }

    def get_component_stats(self, component: str) -> dict:
        """Retorna estatísticas de um componente específico."""
        with self._lock:
            comp_stats = dict(self._stats.get(component, {}))
            recent = [e.to_dict() for e in self._buffer
                      if e.component == component][-20:]

        return {
            "component": component,
            "stats": comp_stats,
            "recent_logs": recent,
        }

    def clear_buffer(self):
        """Limpa o buffer de logs em memória."""
        with self._lock:
            self._buffer.clear()

    def export_logs(self, format: str = "json", limit: int = 100) -> str:
        """Exporta logs em formato específico."""
        with self._lock:
            entries = list(self._buffer)[-limit:]

        if format == "json":
            return json.dumps([e.to_dict() for e in entries], ensure_ascii=False, indent=2)

        elif format == "text":
            lines = []
            for e in entries:
                ts = datetime.fromtimestamp(e.timestamp).strftime("%Y-%m-%d %H:%M:%S")
                lines.append(f"[{ts}] [{e.level:8s}] [{e.component:12s}] {e.message}")
            return "\n".join(lines)

        return ""


# ─── Singleton ───────────────────────────────────────────────
log_manager = LogManager()