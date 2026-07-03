"""
╔══════════════════════════════════════════════════════════════╗
║        COLLABORATIVE PIPELINE - Multi-Agent Chains            ║
╚══════════════════════════════════════════════════════════════╝

Orchestrates agent-to-agent delegation chains where agents:
1. Receive a mission
2. Use LLM to reason about what's needed
3. Delegate sub-tasks to other agents
4. Collect and synthesize results
5. Report back with unified output
"""

import json
import logging
logger = logging.getLogger(__name__)
import time
import uuid
import threading
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum

from core import config

# ─── Fable 5: Self-Verification ────────────────────────────────
from core.self_verification import self_verification


class PipelineStage(Enum):
    PENDING = "pending"
    THINKING = "thinking"
    DELEGATING = "delegating"
    EXECUTING = "executing"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PipelineStep:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent_name: str = ""
    task_type: str = ""
    description: str = ""
    params: Dict = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    parallel: bool = False
    # ─── Fable 5: Verification ────────────────────────────────
    verify_result: bool = False  # Se True, AdversarialAgent revisa o resultado
    verification_depth: str = "normal"  # "quick", "normal", "deep"
    verification_result: Optional[Dict] = None
    status: PipelineStage = PipelineStage.PENDING
    result: Optional[Dict] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    llm_backend: str = ""
    delegation_chain: List[str] = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        if self.started_at:
            end = self.completed_at or time.time()
            return round(end - self.started_at, 2)
        return 0.0


@dataclass
class Pipeline:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    description: str = ""
    steps: List[PipelineStep] = field(default_factory=list)
    status: PipelineStage = PipelineStage.PENDING
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    synthesized_result: str = ""
    metadata: Dict = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        if self.completed_at:
            return round(self.completed_at - self.created_at, 2)
        return round(time.time() - self.created_at, 2)

    @property
    def progress(self) -> float:
        if not self.steps:
            return 0.0
        done = sum(1 for s in self.steps if s.status in (PipelineStage.COMPLETED, PipelineStage.FAILED))
        return done / len(self.steps)


class CollaborativePipeline:
    """
    Manages collaborative pipelines where agents work together.
    Supports sequential, parallel, and chain delegation patterns.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipelines: Dict[str, Pipeline] = {}
        self._orchestrator = None
        self._llm_intelligence = None
        self._max_parallel = config.PARALLEL_MAX_WORKERS
        self._stats = {
            "total_pipelines": 0,
            "completed": 0,
            "failed": 0,
            "avg_steps": 0,
        }

    def _get_orchestrator(self):
        if self._orchestrator is None:
            try:
                from agents.orchestrator import OrchestratorAgent
                # Will be set by engine during init
                pass
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._orchestrator

    def set_orchestrator(self, orchestrator):
        """Called by engine to wire up the orchestrator."""
        self._orchestrator = orchestrator

    def _get_llm(self):
        if self._llm_intelligence is None:
            try:
                from core.llm_intelligence import llm_intelligence
                self._llm_intelligence = llm_intelligence
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._llm_intelligence

    def create_pipeline(
        self,
        name: str,
        description: str,
        steps: List[Dict[str, Any]],
        metadata: Dict = None,
    ) -> Pipeline:
        """Create a new collaborative pipeline from step definitions."""
        pipeline = Pipeline(
            name=name,
            description=description,
            metadata=metadata or {},
        )

        for step_def in steps:
            step = PipelineStep(
                agent_name=step_def.get("agent", ""),
                task_type=step_def.get("task_type", "general"),
                description=step_def.get("description", ""),
                params=step_def.get("params", {}),
                depends_on=step_def.get("depends_on", []),
                parallel=step_def.get("parallel", False),
                verify_result=step_def.get("verify_result", False),
                verification_depth=step_def.get("verification_depth", "normal"),
            )
            pipeline.steps.append(step)

        with self._lock:
            self._pipelines[pipeline.id] = pipeline
            self._stats["total_pipelines"] += 1

        return pipeline

    def plan_pipeline(
        self,
        task_description: str,
        available_agents: Dict[str, Any],
    ) -> Pipeline:
        """
        Use LLM intelligence to automatically plan a pipeline for a task.
        Analyzes the task, decomposes it, and assigns agents.
        """
        llm = self._get_llm()
        agent_names = list(available_agents.keys())
        agent_caps = {}
        for name, agent in available_agents.items():
            agent_caps[name] = getattr(agent, 'capabilities', ['general'])

        if llm:
            plan = llm.plan_delegation(
                orchestrator_name="Orquestrador",
                task_description=task_description,
                available_agents=agent_names,
                agent_capabilities=agent_caps,
            )
        else:
            plan = self._keyword_plan(task_description, agent_names)

        steps = plan.get("steps", [])
        if not steps:
            steps = [{
                "agent": agent_names[0] if agent_names else "Codificador",
                "task_type": "general",
                "description": task_description,
                "params": {},
                "depends_on": [],
                "parallel": False,
            }]

        return self.create_pipeline(
            name=plan.get("analysis", "Auto-planned pipeline")[:50],
            description=task_description,
            steps=steps,
            metadata={"plan": plan},
        )

    def _keyword_plan(self, description: str, agents: list) -> Dict:
        """Fallback keyword-based pipeline planning."""
        desc_lower = description.lower()
        steps = []

        # Research phase
        if any(w in desc_lower for w in ["pesquis", "search", "buscar", "internet"]):
            if "WebScraper" in agents:
                steps.append({
                    "agent": "WebScraper", "task_type": "research",
                    "description": f"Pesquisar: {description}",
                })

        # Analysis phase
        if any(w in desc_lower for w in ["analis", "analyz", "review", "revis"]):
            if "Analisador" in agents:
                steps.append({
                    "agent": "Analisador", "task_type": "analysis",
                    "description": f"Analisar: {description}",
                })

        # Planning phase
        if any(w in desc_lower for w in ["planej", "plan", "estrateg"]):
            if "Planejador" in agents:
                steps.append({
                    "agent": "Planejador", "task_type": "planning",
                    "description": f"Planejar: {description}",
                })

        # Execution phase
        if any(w in desc_lower for w in ["código", "code", "program", "script", "api"]):
            if "Codificador" in agents:
                steps.append({
                    "agent": "Codificador", "task_type": "coding",
                    "description": f"Implementar: {description}",
                })
        elif any(w in desc_lower for w in ["criar", "create", "design", "desenho"]):
            if "Criador" in agents:
                steps.append({
                    "agent": "Criador", "task_type": "creative",
                    "description": f"Criar: {description}",
                })
        else:
            # Default: use first available agent
            if agents:
                steps.append({
                    "agent": agents[0], "task_type": "general",
                    "description": description,
                })

        return {"analysis": "Keyword-based plan", "steps": steps}

    def execute_pipeline(
        self,
        pipeline_id: str,
        agent_registry: Dict[str, Any],
        progress_callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Execute a pipeline step by step, respecting dependencies.
        Agents can delegate sub-tasks to other agents during execution.
        """
        pipeline = self._pipelines.get(pipeline_id)
        if not pipeline:
            return {"success": False, "error": f"Pipeline {pipeline_id} not found"}

        pipeline.status = PipelineStage.THINKING
        completed_steps = {}
        results = []

        # Build dependency graph
        step_map = {s.id: s for s in pipeline.steps}

        while True:
            # Find ready steps (all deps completed)
            ready = []
            for step in pipeline.steps:
                if step.status != PipelineStage.PENDING:
                    continue
                deps_met = all(
                    dep_id in completed_steps
                    for dep_id in step.depends_on
                )
                if deps_met:
                    ready.append(step)

            if not ready:
                break

            # Execute ready steps (parallel if marked)
            parallel_steps = [s for s in ready if s.parallel]
            sequential_steps = [s for s in ready if not s.parallel]

            # Execute parallel batch
            if parallel_steps:
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=self._max_parallel) as executor:
                    futures = {}
                    for step in parallel_steps:
                        agent = agent_registry.get(step.agent_name)
                        if agent:
                            future = executor.submit(self._execute_step, step, agent, pipeline)
                            futures[future] = step

                    for future in concurrent.futures.as_completed(futures):
                        step = futures[future]
                        try:
                            future.result(timeout=config.PARALLEL_TASK_TIMEOUT)
                        except Exception as e:
                            step.status = PipelineStage.FAILED
                            step.error = str(e)
                        completed_steps[step.id] = step
                        results.append(self._step_to_result(step))
                        if progress_callback:
                            progress_callback(pipeline.id, step)

            # Execute sequential steps
            for step in sequential_steps:
                agent = agent_registry.get(step.agent_name)
                if agent:
                    self._execute_step(step, agent, pipeline)
                else:
                    step.status = PipelineStage.FAILED
                    step.error = f"Agent '{step.agent_name}' not found"
                completed_steps[step.id] = step
                results.append(self._step_to_result(step))
                if progress_callback:
                    progress_callback(pipeline.id, step)

        # Synthesize final result
        pipeline.status = PipelineStage.SYNTHESIZING
        llm = self._get_llm()
        successful_results = [r for r in results if r.get("success")]

        if llm and successful_results:
            orchestrator = agent_registry.get("Orquestrador")
            agent_name = orchestrator.name if orchestrator else "Orquestrador"
            pipeline.synthesized_result = llm.synthesize_results(
                agent_name=agent_name,
                original_task=pipeline.description,
                agent_results=successful_results,
            )
        elif successful_results:
            parts = []
            for r in successful_results:
                data = r.get("result", r)
                if isinstance(data, dict):
                    for key in ["message", "output", "summary", "content", "visual_url", "project_path"]:
                        if key in data:
                            parts.append(f"• {data[key]}")
                            break
            pipeline.synthesized_result = "\n".join(parts) if parts else "Pipeline concluído."
        else:
            pipeline.synthesized_result = "Nenhum agente conseguiu completar suas tarefas."

        # Final status
        all_ok = all(s.status == PipelineStage.COMPLETED for s in pipeline.steps)
        pipeline.status = PipelineStage.COMPLETED if all_ok else PipelineStage.FAILED
        pipeline.completed_at = time.time()

        with self._lock:
            if all_ok:
                self._stats["completed"] += 1
            else:
                self._stats["failed"] += 1
            total = self._stats["total_pipelines"]
            self._stats["avg_steps"] = (
                (self._stats["avg_steps"] * (total - 1) + len(pipeline.steps)) / total
                if total > 0 else len(pipeline.steps)
            )

        return {
            "success": all_ok,
            "pipeline_id": pipeline.id,
            "status": pipeline.status.value,
            "result": pipeline.synthesized_result,
            "steps": [self._step_to_result(s) for s in pipeline.steps],
            "elapsed": pipeline.elapsed,
            "progress": pipeline.progress,
        }

    def _execute_step(self, step: PipelineStep, agent, pipeline: Pipeline):
        """Execute a single pipeline step with Fable 5-style reflection.
        If the step fails, the agent reflects on the error, adjusts, and retries.
        If verify_result is True, the result is verified by the AdversarialAgent.
        """
        step.status = PipelineStage.EXECUTING
        step.started_at = time.time()

        try:
            task = {
                "type": step.task_type,
                "description": step.description,
                "params": {**step.params, "pipeline_id": pipeline.id, "step_id": step.id},
            }
            result = self._execute_with_reflection(agent, task, max_reflections=2)
            step.result = result

            # ─── Fable 5: Optional Verification ────────────────
            if step.verify_result and result.get("success"):
                verification = self._execute_step_verification(
                    step, agent, pipeline
                )
                step.verification_result = verification
                if verification.get("passed"):
                    step.status = PipelineStage.COMPLETED
                else:
                    # Verification failed - mark step accordingly
                    issues = verification.get("total_issues", 0)
                    step.error = f"Verification failed: {issues} issues found"
                    step.status = PipelineStage.FAILED
            else:
                step.status = PipelineStage.COMPLETED if result.get("success") else PipelineStage.FAILED

            if not result.get("success") and not step.error:
                step.error = result.get("error", "Unknown error")
        except Exception as e:
            step.status = PipelineStage.FAILED
            step.error = str(e)
        finally:
            step.completed_at = time.time()

    def _execute_step_verification(self, step: PipelineStep, agent,
                                    pipeline: Pipeline) -> Dict:
        """
        Fable 5-style: Verify a pipeline step result using the AdversarialAgent.
        Returns a dict with the verification result.
        """
        try:
            result = self_verification.verify_pipeline_step(
                step_result=step.result or {},
                agent_name=step.agent_name,
                task_description=step.description,
                review_depth=step.verification_depth,
            )
            return {
                "verified": result.get("verified", False),
                "report": result.get("report", {}),
                "issues": result.get("issues", 0),
                "verdict": result.get("verdict", "FAIL"),
            }
        except Exception as e:
            return {
                "verified": False,
                "error": str(e),
                "issues": 0,
            }

    def _execute_with_reflection(self, agent, task: dict, max_reflections: int = 2) -> dict:
        """Fable 5-style reflection loop: execute, reflect on failure, retry with correction.
        This enables self-healing agent execution.
        """
        result = agent.receive_task(task)

        for attempt in range(max_reflections):
            if result.get("success"):
                # Record the reflection for learning
                if attempt > 0:
                    result["_reflections"] = attempt
                return result

            error = result.get("error", "Unknown error")
            if not error:
                return result

            # Fable 5-style reflection: analyze error and adjust
            try:
                if hasattr(agent, 'think'):
                    reflection = agent.think(
                        f"A tarefa falhou. Erro: {error}\n"
                        f"Tarefa original: {task.get('description', '')}\n"
                        f"Analise o erro e sugira como corrigir a abordagem.",
                        context="Reflection loop: analyze failure and self-correct"
                    )
                    if reflection:
                        # Clone params to avoid mutating the original PipelineStep
                        adjusted_params = dict(task.get("params", {}))
                        adjusted_params["reflection"] = reflection
                        adjusted_params["_previous_error"] = error
                        adjusted_params["_reflection_attempt"] = attempt + 1
                        task["params"] = adjusted_params
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

            # Retry with adjusted params
            try:
                result = agent.receive_task(task)
            except Exception as e:
                result = {"success": False, "error": str(e)}

        return result

    def _step_to_result(self, step: PipelineStep) -> Dict:
        return {
            "step_id": step.id,
            "agent": step.agent_name,
            "task_type": step.task_type,
            "status": step.status.value,
            "success": step.status == PipelineStage.COMPLETED,
            "result": step.result,
            "error": step.error,
            "elapsed": step.elapsed,
            "llm_backend": step.llm_backend,
            "verification": step.verification_result,
        }

    def get_pipeline(self, pipeline_id: str) -> Optional[Pipeline]:
        return self._pipelines.get(pipeline_id)

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "active": sum(
                    1 for p in self._pipelines.values()
                    if p.status not in (PipelineStage.COMPLETED, PipelineStage.FAILED)
                ),
            }


# ─── Global Singleton ─────────────────────────────────────────

collaborative_pipeline = CollaborativePipeline()