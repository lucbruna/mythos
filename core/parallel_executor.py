"""
ParallelExecutor - Run multiple agent tasks concurrently using ThreadPoolExecutor.
"""

import os
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, Future, TimeoutError
from typing import Callable, Optional, Any
from dataclasses import dataclass, field

from core import config


@dataclass
class ParallelTask:
    task_id: str
    agent_name: str
    description: str
    params: dict
    dependencies: list[str] = field(default_factory=list)
    priority: int = 5
    status: str = "pending"
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None


class ParallelExecutor:
    def __init__(self, max_workers: int = 4) -> None:
        self._max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._history: list[dict] = []
        self._stats = {
            "total_submitted": 0,
            "total_completed": 0,
            "total_failed": 0,
            "total_skipped": 0,
            "total_retries": 0,
        }

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def submit(self, agent_fn: Callable, task: ParallelTask) -> Future:
        task.status = "running"
        task.started_at = time.time()
        with self._lock:
            self._stats["total_submitted"] += 1
            self._history.append({
                "agent": task.agent_name,
                "description": task.description,
                "status": "running",
                "created_at": task.created_at,
                "started_at": task.started_at,
            })

        def _run():
            try:
                result = agent_fn(task.params)
                task.status = "completed"
                task.result = result
                task.completed_at = time.time()
                with self._lock:
                    self._stats["total_completed"] += 1
                    for h in reversed(self._history):
                        if h["status"] == "running" and h["agent"] == task.agent_name:
                            h["status"] = "completed"
                            h["completed_at"] = task.completed_at
                            break
                return result
            except Exception as e:
                task.status = "failed"
                task.error = str(e)
                task.completed_at = time.time()
                with self._lock:
                    self._stats["total_failed"] += 1
                    for h in reversed(self._history):
                        if h["status"] == "running" and h["agent"] == task.agent_name:
                            h["status"] = "failed"
                            h["error"] = str(e)
                            h["completed_at"] = task.completed_at
                            break
                raise e

        return self._executor.submit(_run)

    def map(self, agent_fn_map: dict[str, Callable], tasks: list[ParallelTask]) -> list[Any]:
        results = [None] * len(tasks)
        levels = self._build_levels(tasks)
        task_by_id = {t.task_id: t for t in tasks}

        for level in levels:
            futures = {}
            for task_id in level:
                task = task_by_id[task_id]
                agent_fn = agent_fn_map.get(task.agent_name)
                if agent_fn is None:
                    task.status = "skipped"
                    task.completed_at = time.time()
                    with self._lock:
                        self._stats["total_skipped"] += 1
                    continue
                futures[self.submit(agent_fn, task)] = task

            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    for i, t in enumerate(tasks):
                        if t.task_id == task.task_id:
                            results[i] = result
                            break
                except Exception as e:
                    task.status = "failed"
                    task.error = str(e)
                    task.completed_at = time.time()
                    with self._lock:
                        self._stats["total_failed"] += 1

        return results

    def execute_plan(self, tasks: list[ParallelTask],
                     agent_registry: dict[str, Callable],
                     progress_callback: Optional[Callable] = None) -> list[Any]:
        results = [None] * len(tasks)
        levels = self._build_levels(tasks)
        task_by_id = {t.task_id: t for t in tasks}

        for level in levels:
            pending = {}
            for task_id in level:
                task = task_by_id[task_id]
                agent_fn = agent_registry.get(task.agent_name)
                if agent_fn is None:
                    task.status = "skipped"
                    task.completed_at = time.time()
                    with self._lock:
                        self._stats["total_skipped"] += 1
                    if progress_callback:
                        progress_callback(task.task_id, "skipped", None)
                    continue
                future = self.submit(agent_fn, task)
                pending[future] = (task, agent_fn, 0)

            while pending:
                for future in as_completed(pending):
                    task, agent_fn, retries = pending.pop(future)
                    try:
                        result = future.result(timeout=config.PARALLEL_TASK_TIMEOUT)
                        task.status = "completed"
                        task.result = result
                        task.completed_at = time.time()
                        if progress_callback:
                            progress_callback(task.task_id, "completed", result)
                        for i, t in enumerate(tasks):
                            if t.task_id == task.task_id:
                                results[i] = result
                                break
                    except Exception as e:
                        task.error = str(e)
                        if retries < 2:
                            with self._lock:
                                self._stats["total_retries"] += 1
                            task.status = "running"
                            task.error = None
                            task.started_at = time.time()
                            if progress_callback:
                                progress_callback(task.task_id, "retrying", {"attempt": retries + 1})

                            def _retry(fn=agent_fn, p=task.params):
                                return fn(p)

                            new_future = self._executor.submit(_retry)
                            pending[new_future] = (task, agent_fn, retries + 1)
                        else:
                            task.status = "failed"
                            task.completed_at = time.time()
                            if progress_callback:
                                progress_callback(task.task_id, "failed", {"error": task.error})
                            with self._lock:
                                self._stats["total_failed"] += 1
                    break

        return results

    def _build_levels(self, tasks: list[ParallelTask]) -> list[list[str]]:
        task_ids = {t.task_id for t in tasks}
        graph = {t.task_id: set(t.dependencies) & task_ids for t in tasks}
        levels = []
        visited = set()

        while len(visited) < len(tasks):
            level = []
            for task_id in graph:
                if task_id not in visited and graph[task_id].issubset(visited):
                    level.append(task_id)
            if not level:
                remaining = [t.task_id for t in tasks if t.task_id not in visited]
                level = remaining
            visited.update(level)
            levels.append(level)

        return levels

    def shutdown(self, wait=True):
        self._executor.shutdown(wait=wait)

    def stats(self) -> dict:
        with self._lock:
            elapsed = time.time() - self._started_at
            submitted = self._stats["total_submitted"]
            completed = self._stats["total_completed"]
            failed = self._stats["total_failed"]
            skipped = self._stats["total_skipped"]
            return {
                "submitted": submitted,
                "completed": completed,
                "failed": failed,
                "skipped": skipped,
                "retries": self._stats["total_retries"],
                "active": submitted - completed - failed - skipped,
                "elapsed_seconds": round(elapsed, 2),
                "max_workers": self._max_workers,
            }

    def recent_tasks(self, limit: int = 20) -> list:
        with self._lock:
            return list(self._history)[-limit:]


# ─── Global Singleton ─────────────────────────────────────────
_global_executor = ParallelExecutor(max_workers=config.PARALLEL_MAX_WORKERS)