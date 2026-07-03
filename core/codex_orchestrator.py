"""
╔══════════════════════════════════════════════════════════════╗
║    CODEX ORCHESTRATOR - Multi-Agent with Depth Limits       ║
╚══════════════════════════════════════════════════════════════╝

Clone do sistema multi-agente do OpenAI Codex:
- spawn_agent / wait_agent / close_agent com limites de profundidade
- Subagentes com diferentes modelos/perfis
- Arvore de agentes com rastreamento de profundidade
- Timeout e gestao de recursos por subagente
- MCP-style integracao com ferramentas externas
"""

import time
import uuid
import logging
import threading
from typing import List, Dict, Optional, Any, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, Future
from core.codex_context import profile_router

logger = logging.getLogger("codex_orchestrator")


@dataclass
class SubAgent:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    model: str = ""
    profile: str = "standard"
    depth: int = 0
    parent_id: Optional[str] = None
    task: str = ""
    status: str = "idle"  # idle | running | completed | failed | timed_out
    result: Any = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    tokens_used: int = 0
    metadata: Dict = field(default_factory=dict)
    future: Any = None  # concurrent.futures.Future


@dataclass
class AgentTree:
    """Arvore de agentes para rastrear hierarquia."""
    root_id: str
    nodes: Dict[str, SubAgent] = field(default_factory=dict)
    max_depth: int = 5
    max_total_agents: int = 20


class AgentSpawner:
    """
    Gerenciador de subagentes com limites de profundidade (clone do Codex).
    Implementa spawn_agent / wait_agent / close_agent.
    """

    def __init__(self, executor: ThreadPoolExecutor = None):
        self._trees: Dict[str, AgentTree] = {}
        self._executor = executor or ThreadPoolExecutor(max_workers=4, thread_name_prefix="subagent")
        self._lock = threading.Lock()
        self._agent_processors: Dict[str, Callable] = {}

    def register_processor(self, agent_type: str, processor: Callable):
        """Registra um processador para um tipo de agente."""
        self._agent_processors[agent_type] = processor

    def spawn_agent(
        self,
        parent_id: str,
        tree_id: str,
        name: str,
        task: str,
        agent_type: str = "default",
        profile: str = None,
        model: str = None,
    ) -> Optional[SubAgent]:
        """Spawna um subagente com verificacao de profundidade."""
        with self._lock:
            tree = self._trees.get(tree_id)
            if not tree:
                return None

            if len(tree.nodes) >= tree.max_total_agents:
                logger.warning(f"Max agents ({tree.max_total_agents}) atingido")
                return None

            parent = tree.nodes.get(parent_id)
            depth = (parent.depth + 1) if parent else 1
            if depth > tree.max_depth:
                logger.warning(f"Profundidade maxima ({tree.max_depth}) atingida")
                return None

            agent = SubAgent(
                name=name,
                depth=depth,
                parent_id=parent_id,
                task=task,
                profile=profile or "standard",
                model=model or "",
            )
            tree.nodes[agent.id] = agent
            logger.info(f"Spawned agent '{name}' (depth {depth}) for task: {task[:60]}")

        # Executa em thread
        def _run():
            agent.status = "running"
            agent.started_at = time.time()
            try:
                processor = self._agent_processors.get(agent_type) or self._agent_processors.get("default")
                if processor:
                    result = processor(agent)
                else:
                    result = self._default_processor(agent)
                agent.result = result
                agent.status = "completed"
                agent.tokens_used = self._estimate_tokens(str(result))
            except Exception as e:
                agent.error = str(e)
                agent.status = "failed"
                logger.error(f"Agent '{name}' failed: {e}")
            finally:
                agent.finished_at = time.time()

        agent.future = self._executor.submit(_run)
        return agent

    def wait_agent(self, agent_id: str, tree_id: str, timeout: float = 120) -> Optional[Any]:
        """Aguarda um subagente completar (clone do wait_agent do Codex)."""
        tree = self._trees.get(tree_id)
        if not tree:
            return None
        agent = tree.nodes.get(agent_id)
        if not agent or not agent.future:
            return None
        try:
            result = agent.future.result(timeout=timeout)
            return result
        except TimeoutError:
            agent.status = "timed_out"
            agent.finished_at = time.time()
            logger.warning(f"Agent '{agent.name}' timed out after {timeout}s")
            return None

    def close_agent(self, agent_id: str, tree_id: str):
        """Fecha/remove um subagente (clone do close_agent do Codex)."""
        tree = self._trees.get(tree_id)
        if not tree:
            return
        agent = tree.nodes.pop(agent_id, None)
        if agent and agent.future and not agent.future.done():
            agent.future.cancel()

    def create_tree(self, root_id: str = None, max_depth: int = 5, max_total_agents: int = 20) -> str:
        tree_id = str(uuid.uuid4())
        tree = AgentTree(root_id=root_id or tree_id, max_depth=max_depth, max_total_agents=max_total_agents)
        tree.nodes[tree.root_id] = SubAgent(
            id=tree.root_id, name="root", depth=0, status="idle"
        )
        self._trees[tree_id] = tree
        return tree_id

    def get_tree_status(self, tree_id: str) -> Optional[Dict]:
        tree = self._trees.get(tree_id)
        if not tree:
            return None
        return {
            "tree_id": tree_id,
            "total_agents": len(tree.nodes),
            "max_depth": tree.max_depth,
            "max_total_agents": tree.max_total_agents,
            "agents": [
                {
                    "id": a.id, "name": a.name, "depth": a.depth,
                    "status": a.status, "task": a.task[:60],
                    "tokens": a.tokens_used,
                    "elapsed": round((a.finished_at or time.time()) - (a.started_at or time.time()), 2)
                    if a.started_at else 0,
                }
                for a in tree.nodes.values()
            ],
        }

    def close_tree(self, tree_id: str):
        tree = self._trees.pop(tree_id, None)
        if tree:
            for agent in tree.nodes.values():
                if agent.future and not agent.future.done():
                    agent.future.cancel()

    def _default_processor(self, agent: SubAgent) -> str:
        """Processador padrao quando nenhum e registrado."""
        config = profile_router.get_config(agent.profile)
        return f"Subagent '{agent.name}': task '{agent.task[:60]}' processed with profile '{agent.profile}'"

    def _estimate_tokens(self, text: str) -> int:
        return len(text) // 4


class OrchestratorBridge:
    """
    Ponte entre o Codex Orchestrator e o sistema multi-agente existente.
    Permite que o AgentSpawner use os agentes existentes do projeto.
    """

    def __init__(self, agent_spawner: AgentSpawner) -> None:
        self.spawner = agent_spawner

    def connect_to_existing_agents(self, agent_registry: Dict[str, Any]):
        """Conecta o spawner aos agentes existentes no projeto."""
        for name, agent in agent_registry.items():
            if hasattr(agent, 'process_message') or hasattr(agent, 'execute'):
                self.spawner.register_processor(name, lambda a, ag=agent: self._call_existing_agent(ag, a))
        self.spawner.register_processor("default", self._default_existing_processor)

    def _call_existing_agent(self, agent_obj: Any, subagent: SubAgent) -> str:
        """Chama um agente existente."""
        if hasattr(agent_obj, 'process_message'):
            return agent_obj.process_message(subagent.task)
        elif hasattr(agent_obj, 'execute'):
            return agent_obj.execute(subagent.task)
        return f"Agent '{subagent.name}' processed"

    def _default_existing_processor(self, subagent: SubAgent) -> str:
        return f"Task processed: {subagent.task[:100]}"


agent_spawner = AgentSpawner()
orchestrator_bridge = OrchestratorBridge(agent_spawner)