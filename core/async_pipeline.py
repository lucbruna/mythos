"""
╔══════════════════════════════════════════════════════════════╗
║         ASYNC PIPELINE - Fable 5 Style Async Tasks           ║
╚══════════════════════════════════════════════════════════════╝

Implementa o padrão Fable 5 de "envie um briefing completo,
volte depois para revisar". Tarefas longas rodam em background
com status trackeado e notificação de conclusão.

Diferenças do ParallelExecutor existente:
- Foco em tarefas LONGAS (minutos/horas), não paralelismo rápido
- Briefing único no início (one-shot framing)
- Callback de progresso e conclusão
- Persistência de status entre sessões
"""

import json
import logging
logger = logging.getLogger(__name__)
import os
import time
import uuid
import threading
from typing import Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

from core import config
from tools.tools import call_tool


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PipelineTask:
    """Uma tarefa assíncrona no pipeline Fable 5."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    briefing: str = ""
    agent_name: str = ""
    status: TaskStatus = TaskStatus.PENDING
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[str] = None
    error: Optional[str] = None
    progress: float = 0.0
    progress_message: str = ""
    metadata: dict = field(default_factory=dict)


class AsyncPipeline:
    """Gerencia tarefas assíncronas estilo Fable 5.

    Uso:
        1. Submeta um briefing completo (one-shot framing)
        2. Acompanhe o progresso via callbacks
        3. Receba notificação quando concluído
        4. Revise o resultado

    O modelo executa em background: planeja, executa ferramentas,
    repara própria saída e entrega resultado final.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, PipelineTask] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._callbacks: dict[str, list[Callable]] = {}
        self._stats = {
            "total_submitted": 0,
            "total_completed": 0,
            "total_failed": 0,
            "active_tasks": 0,
        }
        self._storage_path = os.path.join(config.DATA_DIR, "async_pipeline.json")

    # ─── Task Management ──────────────────────────────────────

    def submit(
        self,
        briefing: str,
        agent_name: str = "auto",
        metadata: dict = None,
        on_progress: Callable = None,
        on_complete: Callable = None,
    ) -> PipelineTask:
        """Submete uma tarefa assíncrona com briefing completo.

        Args:
            briefing: Descrição completa da tarefa (one-shot framing)
            agent_name: Agente responsável ou "auto" para delegar
            metadata: Metadados adicionais
            on_progress: Callback(status, progresso, mensagem)
            on_complete: Callback(tarefa)

        Returns:
            PipelineTask com ID para acompanhamento
        """
        task = PipelineTask(
            briefing=briefing,
            agent_name=agent_name,
            metadata=metadata or {},
        )

        with self._lock:
            self._tasks[task.id] = task
            self._stats["total_submitted"] += 1
            self._stats["active_tasks"] += 1
            if on_progress:
                self._callbacks.setdefault(task.id, []).append(
                    ("progress", on_progress)
                )
            if on_complete:
                self._callbacks.setdefault(task.id, []).append(
                    ("complete", on_complete)
                )

        # Start worker thread
        worker = threading.Thread(
            target=self._execute_task,
            args=(task.id,),
            daemon=True,
            name=f"async-pipeline-{task.id}",
        )
        self._workers[task.id] = worker
        worker.start()

        return task

    def _execute_task(self, task_id: str):
        """Executa a tarefa em background."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.status = TaskStatus.RUNNING
            task.started_at = time.time()

        self._notify(task_id, "progress", task)

        try:
            # Fase 1: Planejamento
            self._update_progress(task_id, 0.1, "Planejando execução...")

            # Fase 2: Execução via agentes
            from llm.engine import AIAgent
            agent = AIAgent()

            # Carrega modelo se disponível
            from llm.model_manager import manager
            default = manager.get_default_model()
            if default:
                agent.load_model(default)

            self._update_progress(task_id, 0.3, "Processando briefing...")

            # Processa a tarefa
            result = agent.process_message(
                f"[TAREFA ASSÍNCRONA - Briefing recebido]\n\n{task.briefing}\n\n"
                f"Execute esta tarefa completa. Quando terminar, "
                f"apresente o resultado final de forma organizada."
            )

            self._update_progress(task_id, 0.9, "Finalizando...")

            # Finaliza
            with self._lock:
                task.status = TaskStatus.COMPLETED
                task.completed_at = time.time()
                task.result = result
                task.progress = 1.0
                self._stats["total_completed"] += 1
                self._stats["active_tasks"] -= 1

            self._notify(task_id, "complete", task)
            self._persist()

        except Exception as e:
            with self._lock:
                task.status = TaskStatus.FAILED
                task.completed_at = time.time()
                task.error = str(e)
                self._stats["total_failed"] += 1
                self._stats["active_tasks"] -= 1

            self._notify(task_id, "complete", task)
            self._persist()

    def _update_progress(self, task_id: str, progress: float, message: str = ""):
        """Atualiza progresso e notifica."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.progress = progress
            task.progress_message = message

        self._notify(task_id, "progress", self._tasks.get(task_id))

    def _notify(self, task_id: str, event_type: str, task):
        """Notifica callbacks registrados."""
        callbacks = list(self._callbacks.get(task_id, []))
        for cb_type, cb in callbacks:
            if cb_type == event_type or event_type == "progress":
                try:
                    if event_type == "progress":
                        cb(task.status, task.progress, task.progress_message)
                    else:
                        cb(task)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

    # ─── Query ────────────────────────────────────────────────

    def get_task(self, task_id: str) -> Optional[PipelineTask]:
        """Retorna tarefa pelo ID."""
        with self._lock:
            t = self._tasks.get(task_id)
            if t:
                return t
            return None

    def get_all_tasks(self, status: TaskStatus = None) -> list:
        """Retorna todas as tarefas, opcionalmente filtradas."""
        with self._lock:
            tasks = list(self._tasks.values())
            if status:
                tasks = [t for t in tasks if t.status == status]
            return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    def cancel_task(self, task_id: str) -> bool:
        """Cancela uma tarefa pendente ou em execução."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status in (TaskStatus.COMPLETED, TaskStatus.CANCELLED):
                return False
            if task.status == TaskStatus.PENDING:
                task.status = TaskStatus.CANCELLED
                self._stats["active_tasks"] -= 1
                return True
            # Can't cancel running tasks easily (thread already executing)
            task.status = TaskStatus.CANCELLED
            self._stats["active_tasks"] -= 1
            return True

    # ─── Persistence ──────────────────────────────────────────

    def _persist(self):
        """Salva tarefas em disco para recuperação."""
        try:
            data = {
                "tasks": [
                    {
                        "id": t.id,
                        "briefing": t.briefing[:500],
                        "agent_name": t.agent_name,
                        "status": t.status.value,
                        "created_at": t.created_at,
                        "completed_at": t.completed_at,
                        "result": (t.result[:2000] if t.result else None),
                        "error": t.error,
                        "progress": t.progress,
                    }
                    for t in self._tasks.values()
                ],
                "stats": self._stats,
            }
            os.makedirs(os.path.dirname(self._storage_path), exist_ok=True)
            with open(self._storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def load_persisted(self):
        """Carrega tarefas do disco."""
        if not os.path.exists(self._storage_path):
            return
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for td in data.get("tasks", []):
                task = PipelineTask(
                    id=td["id"],
                    briefing=td.get("briefing", ""),
                    agent_name=td.get("agent_name", ""),
                    status=TaskStatus(td.get("status", "pending")),
                    created_at=td.get("created_at", 0),
                    completed_at=td.get("completed_at"),
                    result=td.get("result"),
                    error=td.get("error"),
                    progress=td.get("progress", 0),
                )
                with self._lock:
                    self._tasks[task.id] = task
            with self._lock:
                self._stats.update(data.get("stats", {}))
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Stats ────────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._lock:
            s = dict(self._stats)
            s["tasks_in_memory"] = len(self._tasks)
            s["active_workers"] = len(self._workers)
            return s


# ─── Global Singleton ─────────────────────────────────────────
async_pipeline = AsyncPipeline()