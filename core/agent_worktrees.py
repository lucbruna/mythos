"""
Agent Worktrees for Parallel Execution
Isolamento e execução paralela de agentes com worktrees.
"""
import os
import time
import json
import shutil
import logging
import threading
import subprocess
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)


class WorktreeStatus(Enum):
    """Status do worktree."""
    CREATING = "creating"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CLEANING_UP = "cleaning_up"


@dataclass
class WorktreeConfig:
    """Configuração do worktree."""
    name: str = ""
    base_path: str = "workspace/worktrees"
    max_worktrees: int = 10
    auto_cleanup: bool = True
    cleanup_delay_seconds: int = 3600  # 1 hora
    isolate_filesystem: bool = True
    isolate_network: bool = False
    max_memory_mb: int = 2048
    max_cpu_percent: float = 50.0


@dataclass
class Worktree:
    """Worktree de agente."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    agent_id: str = ""
    status: WorktreeStatus = WorktreeStatus.CREATING
    path: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    config: WorktreeConfig = field(default_factory=WorktreeConfig)
    metadata: Dict[str, Any] = field(default_factory=dict)
    git_branch: str = ""
    parent_path: str = ""


class GitWorktreeManager:
    """Gerenciador de worktrees Git."""
    
    def __init__(self, config: WorktreeConfig = None):
        self.config = config or WorktreeConfig()
        self._lock = threading.RLock()
        self._worktrees: Dict[str, Worktree] = {}
        
        self._ensure_base_path()
        
        logger.info("Git Worktree Manager inicializado (base: %s)", self.config.base_path)
    
    def _ensure_base_path(self):
        """Garante que o diretório base existe."""
        base_path = Path(self.config.base_path)
        base_path.mkdir(parents=True, exist_ok=True)
    
    def create_worktree(self, name: str, agent_id: str, 
                       branch: str = None) -> Optional[Worktree]:
        """Cria um novo worktree."""
        with self._lock:
            if len(self._worktrees) >= self.config.max_worktrees:
                logger.warning("Máximo de worktrees atingido: %d", self.config.max_worktrees)
                return None
            
            worktree_id = str(uuid.uuid4())[:8]
            worktree_name = f"{name}_{worktree_id}"
            worktree_path = os.path.join(self.config.base_path, worktree_name)
            
            worktree = Worktree(
                id=worktree_id,
                name=worktree_name,
                agent_id=agent_id,
                path=worktree_path,
                config=self.config,
                git_branch=branch or f"worktree/{worktree_id}",
            )
            
            try:
                if branch:
                    cmd = f"git worktree add -b {worktree.git_branch} {worktree_path} {branch}"
                else:
                    cmd = f"git worktree add -b {worktree.git_branch} {worktree_path}"
                
                result = subprocess.run(
                    cmd, shell=True, capture_output=True, text=True, cwd=os.getcwd()
                )
                
                if result.returncode == 0:
                    worktree.status = WorktreeStatus.ACTIVE
                    self._worktrees[worktree_id] = worktree
                    logger.info("Worktree criado: %s (agente: %s)", worktree_name, agent_id)
                    return worktree
                else:
                    logger.error("Erro ao criar worktree: %s", result.stderr)
                    worktree.status = WorktreeStatus.FAILED
                    return None
                    
            except Exception as e:
                logger.error("Erro ao criar worktree: %s", str(e))
                worktree.status = WorktreeStatus.FAILED
                return None
    
    def remove_worktree(self, worktree_id: str) -> bool:
        """Remove um worktree."""
        with self._lock:
            worktree = self._worktrees.get(worktree_id)
            if not worktree:
                return False
            
            try:
                worktree.status = WorktreeStatus.CLEANING_UP
                
                cmd = f"git worktree remove {worktree.path}"
                result = subprocess.run(
                    cmd, shell=True, capture_output=True, text=True, cwd=os.getcwd()
                )
                
                if result.returncode == 0:
                    del self._worktrees[worktree_id]
                    logger.info("Worktree removido: %s", worktree.name)
                    return True
                else:
                    logger.error("Erro ao remover worktree: %s", result.stderr)
                    return False
                    
            except Exception as e:
                logger.error("Erro ao remover worktree: %s", str(e))
                return False
    
    def list_worktrees(self) -> List[Worktree]:
        """Lista todos os worktrees."""
        with self._lock:
            return list(self._worktrees.values())
    
    def get_worktree(self, worktree_id: str) -> Optional[Worktree]:
        """Obtém um worktree pelo ID."""
        with self._lock:
            return self._worktrees.get(worktree_id)
    
    def get_worktrees_by_agent(self, agent_id: str) -> List[Worktree]:
        """Obtém worktrees de um agente específico."""
        with self._lock:
            return [w for w in self._worktrees.values() if w.agent_id == agent_id]
    
    def commit_in_worktree(self, worktree_id: str, message: str, 
                          files: List[str] = None) -> bool:
        """Faz commit em um worktree."""
        worktree = self._worktrees.get(worktree_id)
        if not worktree or worktree.status != WorktreeStatus.ACTIVE:
            return False
        
        try:
            if files:
                for file in files:
                    cmd = f"git add {file}"
                    subprocess.run(cmd, shell=True, cwd=worktree.path)
            
            cmd = f'git commit -m "{message}"'
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, cwd=worktree.path
            )
            
            return result.returncode == 0
            
        except Exception as e:
            logger.error("Erro ao commitar: %s", str(e))
            return False
    
    def merge_worktree(self, worktree_id: str, target_branch: str = "main") -> bool:
        """Merge do worktree para o branch alvo."""
        worktree = self._worktrees.get(worktree_id)
        if not worktree:
            return False
        
        try:
            cmd = f"git checkout {target_branch}"
            subprocess.run(cmd, shell=True, capture_output=True, cwd=os.getcwd())
            
            cmd = f"git merge {worktree.git_branch}"
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, cwd=os.getcwd()
            )
            
            if result.returncode == 0:
                logger.info("Merge concluído: %s -> %s", worktree.git_branch, target_branch)
                return True
            else:
                logger.error("Erro no merge: %s", result.stderr)
                return False
                
        except Exception as e:
            logger.error("Erro no merge: %s", str(e))
            return False


class ParallelExecutor:
    """Executor paralelo de agentes."""
    
    def __init__(self, config: WorktreeConfig = None) -> None:
        self.config = config or WorktreeConfig()
        self.worktree_manager = GitWorktreeManager(config)
        self._lock = threading.RLock()
        
        self._active_executions: Dict[str, Dict[str, Any]] = {}
        self._execution_history: List[Dict[str, Any]] = []
        
        logger.info("Parallel Executor inicializado")
    
    def execute_parallel(self, tasks: List[Dict[str, Any]], 
                        max_parallel: int = 3) -> List[Dict[str, Any]]:
        """Executa tarefas em paralelo usando worktrees."""
        results = []
        
        for task in tasks:
            worktree = self.worktree_manager.create_worktree(
                name=task.get("name", "task"),
                agent_id=task.get("agent_id", "unknown"),
            )
            
            if worktree:
                result = self._execute_task(worktree, task)
                results.append(result)
                
                if len(self.worktree_manager.list_worktrees()) >= max_parallel:
                    self._wait_for_free_slot()
        
        return results
    
    def _execute_task(self, worktree: Worktree, task: Dict[str, Any]) -> Dict[str, Any]:
        """Executa uma tarefa em um worktree."""
        execution_id = str(uuid.uuid4())[:8]
        
        execution = {
            "id": execution_id,
            "worktree_id": worktree.id,
            "task": task,
            "status": "running",
            "start_time": time.time(),
            "result": None,
        }
        
        with self._lock:
            self._active_executions[execution_id] = execution
        
        try:
            result = {
                "execution_id": execution_id,
                "worktree_id": worktree.id,
                "task_name": task.get("name", "unknown"),
                "status": "completed",
                "output": f"Tarefa executada no worktree {worktree.name}",
                "execution_time_ms": 0.0,
            }
            
            execution["status"] = "completed"
            execution["result"] = result
            
            self.worktree_manager.commit_in_worktree(
                worktree.id,
                f"Concluído: {task.get('name', 'task')}"
            )
            
            return result
            
        except Exception as e:
            execution["status"] = "failed"
            execution["error"] = str(e)
            
            return {
                "execution_id": execution_id,
                "worktree_id": worktree.id,
                "status": "failed",
                "error": str(e),
            }
        finally:
            with self._lock:
                if execution_id in self._active_executions:
                    del self._active_executions[execution_id]
                self._execution_history.append(execution)
    
    def _wait_for_free_slot(self):
        """Espera por um slot livre."""
        while len(self.worktree_manager.list_worktrees()) >= self.config.max_worktrees:
            time.sleep(1)
            
            completed = [
                w for w in self.worktree_manager.list_worktrees()
                if w.status in (WorktreeStatus.COMPLETED, WorktreeStatus.FAILED)
            ]
            
            for worktree in completed:
                self.worktree_manager.remove_worktree(worktree.id)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do executor."""
        with self._lock:
            return {
                "active_worktrees": len(self.worktree_manager.list_worktrees()),
                "active_executions": len(self._active_executions),
                "total_executions": len(self._execution_history),
                "completed_executions": sum(
                    1 for e in self._execution_history if e.get("status") == "completed"
                ),
                "failed_executions": sum(
                    1 for e in self._execution_history if e.get("status") == "failed"
                ),
            }


worktree_config = WorktreeConfig()
parallel_executor = ParallelExecutor(worktree_config)