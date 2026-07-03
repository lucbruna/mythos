import json
import os
import time
import threading
import functools
import logging
import concurrent.futures
from typing import Optional, Dict, Any, List, Callable

logger = logging.getLogger(__name__)

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool
from core.learning import learning
from llm.llm_router import router as llm_router
from core.message_bus import agent_bus, AgentMessage
from core.self_modifier import self_modifier
from memory.memory_vector import memory_store
from core.plugin_loader import plugin_loader
from core.parallel_executor import ParallelExecutor, ParallelTask
from core.llm_intelligence import llm_intelligence, AGENT_LLM_ROLES, detect_task_type
from core.collaborative_pipeline import collaborative_pipeline

from core.self_verification import self_verification, VerificationResult
from core.checkpointing import checkpoint_manager
from core.personality_engine import personality
from core.procedural_memory import procedural_memory as procedural_memory_sys
from core.agentic_rag import agentic_rag
from core.real_time_learner import real_time_learner
from core.vision_self_check import vision_self_check
from core.interleaved_thinking import interleaved_thinking
from core.codex_agent import codex_agent
from core.adaptive_reasoning import adaptive_reasoning
from core.performance_optimizer import performance_optimizer
from core.advanced_intelligence import intelligence_manager
from core.advanced_observability import observability_manager
from core.advanced_reliability import reliability_manager
from core.advanced_deployment import deployment_manager


class AgentPool:
    min_workers: int = 3
    max_workers: int = 10
    failure_threshold: int = 5
    idle_timeout: float = 300.0

    def __init__(self, orchestrator):
        self._orchestrator = orchestrator
        self._lock = threading.Lock()
        self._agent_pool: Dict[str, Dict] = {}
        self._pool_stats = {
            "total_created": 0,
            "total_recycled": 0,
            "total_failed_removed": 0,
            "pool_size": 0,
        }

    def acquire(self, agent_name: str, preferred_cls=None) -> Optional[BaseAgent]:
        with self._lock:
            if agent_name in self._orchestrator.agent_registry:
                return self._orchestrator.agent_registry[agent_name]
            pool_entry = self._agent_pool.get(agent_name)
            if pool_entry:
                agent = pool_entry.get("agent")
                if agent and pool_entry["failures"] < self.failure_threshold:
                    pool_entry["last_used"] = time.time()
                    return agent
                if agent and pool_entry["failures"] >= self.failure_threshold:
                    self._agent_pool.pop(agent_name, None)
                    self._pool_stats["total_failed_removed"] += 1
            if preferred_cls:
                try:
                    agent = preferred_cls()
                    agent.parent_orchestrator = self._orchestrator
                    self._agent_pool[agent_name] = {
                        "agent": agent,
                        "failures": 0,
                        "last_used": time.time(),
                        "created_at": time.time(),
                    }
                    self._pool_stats["total_created"] += 1
                    self._pool_stats["pool_size"] = len(self._agent_pool)
                    return agent
                except Exception:
                    return None
            return None

    def release(self, agent_name: str, success: bool):
        with self._lock:
            entry = self._agent_pool.get(agent_name)
            if entry:
                if success:
                    entry["failures"] = max(0, entry["failures"] - 1)
                else:
                    entry["failures"] += 1
                entry["last_used"] = time.time()

    def recycle_idle(self):
        now = time.time()
        with self._lock:
            idle = []
            for name, entry in self._agent_pool.items():
                if now - entry["last_used"] > self.idle_timeout:
                    idle.append(name)
            for name in idle:
                self._agent_pool.pop(name, None)
                self._pool_stats["total_recycled"] += 1
            self._pool_stats["pool_size"] = len(self._agent_pool)

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._pool_stats)
            stats["idle_agents"] = sum(
                1 for e in self._agent_pool.values()
                if time.time() - e["last_used"] > 60
            )
            stats["active_agents"] = sum(
                1 for e in self._agent_pool.values()
                if time.time() - e["last_used"] <= 60
            )
            return stats


class OrchestratorAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Orquestrador",
            role="Mestre Coordenador",
            description="Orquestra todos os agentes com raciocínio LLM, delega tarefas, coordena missões colaborativas"
        )
        self.capabilities = [
            "delegar", "coordenar", "planejar", "supervisionar",
            "priorizar", "alocar_recursos", "monitorar", "relatar",
            "llm_reasoning", "chain_delegation", "collaborative_missions",
            "parallel_execution", "vision_self_check", "long_horizon",
        ]
        self.agent_registry = {}
        self.execution_plan = {}
        self.active_tasks = {}
        self.completed_tasks = []
        self.task_id_counter = 0
        self.max_parallel_tasks = config.PARALLEL_MAX_WORKERS or 5
        self.auto_improve_mode = True
        self.executor = ParallelExecutor(max_workers=config.PARALLEL_MAX_WORKERS)
        self._llm_analysis_cache: Dict[str, Dict] = {}
        self._thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_parallel_tasks * 2
        )
        self._agent_pool = AgentPool(self)
        self.self_verification = self_verification
        self._verification_enabled = True
        self._verification_max_rounds = 5
        self._min_confidence = 0.85
        self._thinking_enabled = True

    def register_agent(self, agent: BaseAgent):
        agent.parent_orchestrator = self
        self.agent_registry[agent.name] = agent
        agent_bus.register(agent.name, agent)
        return self

    def analyze_task(self, task_description: str) -> dict:
        keyword = self._keyword_analyze(task_description)
        if keyword.get("complexity", 0) < 0.7 and len(keyword.get("required_agents", [])) <= 1:
            return keyword
        llm_plan = llm_intelligence.plan_delegation(
            orchestrator_name=self.name,
            task_description=task_description,
            available_agents=list(self.agent_registry.keys()),
            agent_capabilities={
                name: getattr(agent, 'capabilities', [])
                for name, agent in self.agent_registry.items()
            },
        )
        if llm_plan and llm_plan.get("steps"):
            agents = []
            for step in llm_plan["steps"]:
                agent_name = step.get("agent", "")
                if agent_name and agent_name not in agents:
                    agents.append(agent_name)
            return {
                "type": llm_plan.get("analysis", "general")[:50],
                "subtasks": llm_plan.get("steps", []),
                "required_agents": agents,
                "complexity": llm_plan.get("complexity", 0.5),
                "estimated_steps": len(llm_plan.get("steps", [])),
                "llm_powered": True,
                "synthesis_instructions": llm_plan.get("synthesis_instructions", ""),
            }
        keyword["llm_powered"] = False
        return keyword

    def _keyword_analyze(self, task_description: str) -> dict:
        analysis = {
            "type": "unknown",
            "subtasks": [],
            "required_agents": [],
            "complexity": 0.5,
            "estimated_steps": 1,
        }
        task_type = detect_task_type(task_description)
        analysis["type"] = task_type
        if task_type == "general":
            analysis["required_agents"] = []
            analysis["complexity"] = 0.0
            analysis["estimated_steps"] = 0
            return analysis
        agent_map = {
            "coding": ["Codificador"],
            "creative": ["Criador"],
            "research": ["WebScraper"],
            "planning": ["Planejador", "Criador"],
            "analysis": ["Analisador"],
            "evolution": ["Evolutor", "Aprendiz"],
            "cloning": ["Clonador"],
            "media": ["MediaAgent"],
            "project_management": ["ProjectManager"],
        }
        agents_needed = agent_map.get(task_type, [])
        if task_type == "cloning" and "github" in task_description.lower():
            agents_needed = ["Clonador"]
        analysis["required_agents"] = [
            a for a in agents_needed if a in self.agent_registry
        ]
        analysis["complexity"] = min(1.0, len(analysis["required_agents"]) * 0.3 + 0.2)
        analysis["estimated_steps"] = max(1, len(analysis["required_agents"]))
        return analysis

    def create_execution_plan(self, analysis: dict) -> list:
        plan = []
        agents_needed = analysis.get("required_agents", [])
        for agent_name in agents_needed:
            if agent_name in self.agent_registry:
                plan.append({
                    "step": len(plan) + 1,
                    "agent": agent_name,
                    "task_type": analysis["type"],
                    "dependencies": [p["step"] for p in plan if p["agent"] != agent_name],
                    "parallel": len(plan) == 0 or all(
                        p["agent"] != agent_name for p in plan
                    ),
                })
        if not plan:
            plan.append({
                "step": 1,
                "agent": "Codificador",
                "task_type": "general",
                "dependencies": [],
                "parallel": False,
            })
        return plan

    def execute_task(self, task: dict) -> dict:
        task_description = task.get("description", "")
        task_type = task.get("type", "")
        if not task_type or task_type == "analyze":
            analysis = self.analyze_task(task_description)
            plan = self.create_execution_plan(analysis)
            return {
                "success": True,
                "analysis": analysis,
                "plan": plan,
                "agents_available": list(self.agent_registry.keys())
            }
        if task_type == "delegate":
            return self._execute_delegation(task)
        if task_type == "coordinate":
            return self._execute_coordination(task)
        return {"success": False, "error": f"Tipo de tarefa desconhecido: {task_type}"}

    def _execute_delegation(self, task: dict) -> dict:
        target_agent = task.get("target_agent", "")
        sub_task = task.get("sub_task", {})
        if target_agent not in self.agent_registry:
            agent = self._agent_pool.acquire(target_agent)
            if not agent:
                return {"success": False, "error": f"Agente '{target_agent}' não encontrado"}
        else:
            agent = self.agent_registry[target_agent]
        task_id = f"task_{int(time.time())}_{self.task_id_counter}"
        self.task_id_counter += 1
        self.active_tasks[task_id] = {
            "agent": target_agent,
            "task": sub_task,
            "started": time.time(),
            "status": "running"
        }
        if self.on_status:
            self.on_status(f" Delegando para {target_agent}...")
        result = agent.receive_task(sub_task)
        success = result.get("success", False)
        self.active_tasks[task_id]["status"] = "completed" if success else "failed"
        self.active_tasks[task_id]["result"] = result
        self.completed_tasks.append(self.active_tasks[task_id])
        agent.learn_from_result(sub_task, result)
        self._agent_pool.release(target_agent, success)
        return result

    def _execute_parallel(self, task: dict) -> dict:
        sub_tasks = task.get("sub_tasks", [])[:self.max_parallel_tasks]
        barrier_type = task.get("barrier", "wait_all")

        futures = {}
        for st in sub_tasks:
            agent_name = st.get("agent", "Codificador")
            future = self._thread_pool.submit(
                self._execute_delegation,
                {"target_agent": agent_name, "sub_task": st},
            )
            futures[agent_name] = future

        if barrier_type == "wait_all":
            results = {}
            for agent_name, future in futures.items():
                try:
                    results[agent_name] = future.result(timeout=120)
                except Exception as e:
                    results[agent_name] = {"success": False, "error": str(e)}
            successful = sum(1 for r in results.values() if r.get("success"))
            return {
                "success": successful == len(results),
                "results": results,
                "total": len(results),
                "successful": successful,
                "failed": len(results) - successful,
                "mode": "parallel_no_barrier",
            }
        elif barrier_type == "no_barrier":
            results = {}
            for agent_name, future in futures.items():
                try:
                    results[agent_name] = future.result(timeout=120)
                except Exception as e:
                    results[agent_name] = {"success": False, "error": str(e)}
            return {
                "success": True,
                "results": results,
                "total": len(results),
                "mode": "no_barrier_each_reports_independently",
            }

        return {"success": False, "error": f"Unknown barrier type: {barrier_type}"}

    def _execute_coordination(self, task: dict) -> dict:
        sub_tasks = task.get("sub_tasks", [])[:self.max_parallel_tasks]
        circuit_breaker = getattr(self, '_circuit_breaker', {})

        if not config.PARALLEL_EXECUTION_ENABLED:
            results = []
            for st in sub_tasks:
                r = self._execute_delegation({
                    "target_agent": st.get("agent", "Codificador"),
                    "sub_task": st
                })
                results.append(r)
            return {
                "success": all(r.get("success") for r in results),
                "results": results,
                "total": len(results),
                "successful": sum(1 for r in results if r.get("success"))
            }

        def _delegate_to_agent(agent_name: str, params: dict) -> dict:
            cb = circuit_breaker.get(agent_name, {"failures": 0, "last_failure": 0})
            if cb["failures"] >= 3 and time.time() - cb["last_failure"] < 300:
                return {"success": False, "error": f"Circuit break: {agent_name} temporariamente indisponível"}
            result = self._execute_delegation({"target_agent": agent_name, "sub_task": params})
            if not result.get("success"):
                cb["failures"] = cb.get("failures", 0) + 1
                cb["last_failure"] = time.time()
            else:
                cb["failures"] = 0
            circuit_breaker[agent_name] = cb
            return result

        parallel_tasks = []
        agent_registry = {}
        for i, st in enumerate(sub_tasks):
            agent_name = st.get("agent", "Codificador")
            parallel_tasks.append(ParallelTask(
                task_id=f"coord_{int(time.time())}_{i}",
                agent_name=agent_name,
                description=st.get("description", ""),
                params=st,
                dependencies=[],
                priority=5,
            ))
            if agent_name not in agent_registry and agent_name in self.agent_registry:
                agent_registry[agent_name] = functools.partial(_delegate_to_agent, agent_name)

        def progress_cb(task_id, status, data):
            if self.on_status and status in ("completed", "failed", "retrying"):
                self.on_status(f"   Tarefa {task_id}: {status}")

        results = self.executor.execute_plan(parallel_tasks, agent_registry, progress_cb)
        successful = sum(1 for r in results if r and r.get("success"))
        total = len(results)
        return {
            "success": successful == total,
            "results": results,
            "total": total,
            "successful": successful,
            "failed": total - successful,
            "circuit_breaker": {
                agent: stats for agent, stats in circuit_breaker.items()
                if stats["failures"] > 0
            },
        }

    def delegate_task(self, agent_name: str, task: dict) -> dict:
        return self._execute_delegation({
            "target_agent": agent_name,
            "sub_task": task
        })

    def delegate_with_verification(
        self,
        agent_name: str,
        task: dict,
        task_description: str = "",
        review_depth: str = "normal",
        min_confidence: float = None,
        max_rounds: int = None,
    ) -> dict:
        agent = self.agent_registry.get(agent_name)
        if not agent:
            return {"success": False, "error": f"Agente '{agent_name}' não encontrado"}

        if not self._verification_enabled:
            return self.delegate_task(agent_name, task)

        task_desc = task_description or task.get("description", agent_name)

        if self.on_status:
            self.on_status(f"  Verificando {agent_name}...")

        result: VerificationResult = self.self_verification.execute_with_verification(
            agent=agent,
            task=task,
            task_description=task_desc,
            review_depth=review_depth,
        )

        final = {
            "success": result.success and result.passed_verification,
            "result": result.final_result,
            "verification": {
                "passed": result.passed_verification,
                "rounds": result.total_rounds,
                "issues_found": result.total_issues_found,
                "elapsed_ms": result.total_elapsed_ms,
                "summary": result.summary,
                "details": [
                    {
                        "round": r.round_number,
                        "passed": r.passed,
                        "elapsed_ms": r.elapsed_ms,
                        "correction": r.correction_description if r.correction_applied else None,
                        "issues": r.review_report.total_issues if r.review_report else 0,
                    }
                    for r in result.verification_rounds
                ],
            },
        }

        if result.passed_verification and result.total_rounds > 1:
            self._record_verification_learning(task_desc, result)

        if not final["success"] and result.total_rounds >= (max_rounds or self._verification_max_rounds):
            final["max_rounds_reached"] = True

        return final

    def auto_delegate_with_verification(
        self,
        task_description: str,
        review_depth: str = "normal",
        max_rounds: int = 5,
    ) -> dict:
        analysis = self.analyze_task(task_description)
        plan = self.create_execution_plan(analysis)

        if not plan:
            return {
                "success": False,
                "error": "Não foi possível criar plano de execução",
                "analysis": analysis,
            }

        if len(plan) == 1:
            agent_name = plan[0]["agent"]
            task = {
                "type": analysis["type"],
                "description": task_description,
                "analysis": analysis,
            }
            result = self.delegate_with_verification(
                agent_name=agent_name,
                task=task,
                task_description=task_description,
                review_depth=review_depth,
                max_rounds=max_rounds,
            )
            return result

        verified_results = []
        for step in plan:
            agent_name = step["agent"]
            task = {
                "type": step.get("task_type", analysis["type"]),
                "description": f"[{agent_name}] {task_description}",
                "step": step["step"],
                "analysis": analysis,
            }
            step_result = self.delegate_with_verification(
                agent_name=agent_name,
                task=task,
                task_description=f"{task_description} - passo {step['step']}",
                review_depth=review_depth,
                max_rounds=max_rounds,
            )
            verified_results.append(step_result)

        all_success = all(r.get("success") for r in verified_results)
        return {
            "success": all_success,
            "results": verified_results,
            "total": len(verified_results),
            "successful": sum(1 for r in verified_results if r.get("success")),
            "verification_summary": {
                "total_rounds": sum(
                    r.get("verification", {}).get("rounds", 1)
                    for r in verified_results
                ),
                "total_issues": sum(
                    r.get("verification", {}).get("issues_found", 0)
                    for r in verified_results
                ),
                "all_passed": all(
                    r.get("verification", {}).get("passed", True)
                    for r in verified_results
                ),
            },
            "analysis": analysis,
        }

    def _record_verification_learning(self, task_desc: str,
                                        result: VerificationResult):
        try:
            from core.learning import learning
            learning.learn_from_interaction(
                user_message=f"[Verification] {task_desc}",
                assistant_response=result.summary,
                metadata={
                    "verification_rounds": result.total_rounds,
                    "issues_found": result.total_issues_found,
                    "passed": result.passed_verification,
                },
            )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def set_verification_enabled(self, enabled: bool):
        self._verification_enabled = enabled

    def set_verification_params(self, max_rounds: int = None, min_confidence: float = None):
        if max_rounds is not None:
            self._verification_max_rounds = max(1, min(10, max_rounds))
        if min_confidence is not None:
            self._min_confidence = max(0.0, min(1.0, min_confidence))

    def _init_codex_agent(self):
        """Wire the LLM chat function into the codex agent for planning.
        Temperature adaptation happens at llm/engine.py level via adaptive_reasoning.
        """
        if codex_agent._llm_chat is not None:
            return  # Already wired
        try:
            def _llm_chat(messages, max_tokens=1500):
                return llm_router.chat(messages=messages, max_tokens=max_tokens)
            codex_agent.set_llm(_llm_chat)
        except Exception as e:
            logger.warning("Could not wire LLM to codex_agent: %s", e)

    def execute_codex_task(
        self,
        task_description: str,
        test_command: str = "pytest",
        auto_commit: bool = False,
        create_branch: bool = False,
        max_corrections: int = 5,
        files_to_read: list = None,
        on_progress: Callable = None,
    ) -> dict:
        """Execute a coding task using the Codex Plan-Act-Observe loop.
        
        This is the primary entry point for coding tasks. Instead of simple
        delegation, it uses the CodexAgent which:
        1. PLANS: Analyzes task, reads files, creates edit plan
        2. ACTS: Applies search/replace edits to files
        3. OBSERVES: Runs tests to verify changes
        4. CORRECTS: Fixes failures and retries
        
        Uses Adaptive Reasoning to adjust max_corrections based on
        task complexity.
        """
        self._init_codex_agent()

        result = codex_agent.execute_task(
            description=task_description,
            test_command=test_command,
            max_corrections=max_corrections,
            files_to_read=files_to_read or [],
            on_progress=on_progress or self.on_status,
        )

        # Record learning
        if result.get("success"):
            try:
                learning.learn_from_interaction(
                    user_message=f"[Codex] {task_description[:200]}",
                    assistant_response=json.dumps(result)[:500],
                    metadata={
                        "edits_applied": result.get("edits_applied", 0),
                        "corrections_made": result.get("corrections_made", 0),
                        "test_runs": result.get("test_runs", 0),
                    },
                )
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return result

    def think_and_act(self, task_description: str,
                         on_step: Callable = None) -> dict:
        """
        Claude-style interleaved thinking: think→tool→read→think loop.
        
        Instead of simple delegation, this method:
        1. THINKS about the task and decides next action
        2. ACTS by delegating or using a tool
        3. READS the result
        4. THINKS again with new information
        5. Repeats until confident or max iterations
        
        Uses Adaptive Reasoning to dynamically set max_iterations
        based on task complexity.
        """
        if not self._thinking_enabled:
            return self.auto_delegate(task_description)

        # ═══ Adaptive Reasoning: adjust iterations based on complexity ═══
        reasoning = adaptive_reasoning.get_profile(task_description)
        adaptive_max_iterations = reasoning.max_iterations

        # Configure the thinking engine
        interleaved_thinking.set_agent_registry(self.agent_registry)

        # Build tool list from function_calling
        try:
            from tools.tools import get_tools_schema
            tools = get_tools_schema()
        except Exception:
            tools = []

        interleaved_thinking.set_max_iterations(adaptive_max_iterations)
        result = interleaved_thinking.think(
            task=task_description,
            available_tools=tools,
            available_agents=list(self.agent_registry.keys()),
            on_step=on_step,
        )

        # Record learning from the thinking process
        if result.get("success"):
            try:
                learning.learn_from_interaction(
                    user_message=f"[InterleavedThinking] {task_description[:200]}",
                    assistant_response=result.get("final_answer", "")[:500],
                    metadata={
                        "iterations": result.get("iterations", 0),
                        "confidence": result.get("confidence", 0),
                        "reasoning_level": reasoning.level.value,
                    },
                )
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return result

    def auto_delegate(self, task_description: str, adaptive_params: dict = None) -> dict:
        """Delegate a task with optional adaptive reasoning parameters."""
        # ═══ Adaptive Reasoning: classify task complexity ═══
        if adaptive_params is None:
            reasoning = adaptive_reasoning.get_profile(task_description)
            adaptive_params = {
                "max_corrections": reasoning.max_corrections,
            }

        analysis = self.analyze_task(task_description)
        plan = self.create_execution_plan(analysis)

        if not plan:
            return {
                "success": False,
                "error": "Não foi possível criar plano de execução",
                "analysis": analysis
            }

        # ── Route coding tasks through CodexAgent ──
        if analysis.get("type") == "coding":
            return self.execute_codex_task(
                task_description=task_description,
                max_corrections=adaptive_params.get("max_corrections", 5),
                on_progress=self.on_status,
            )

        if len(plan) == 1:
            agent_name = plan[0]["agent"]
            result = self.delegate_task(agent_name, {
                "type": analysis["type"],
                "description": task_description,
                "analysis": analysis,
            })
            if result.get("success") and analysis.get("llm_powered"):
                synthesized = llm_intelligence.synthesize_results(
                    agent_name=self.name,
                    original_task=task_description,
                    agent_results=[{"agent": agent_name, "result": result}],
                )
                if synthesized:
                    result["synthesized_response"] = synthesized
            return result

        if analysis.get("llm_powered") and len(plan) >= 2:
            pipeline = collaborative_pipeline.create_pipeline(
                name=f"Pipeline: {task_description[:50]}",
                description=task_description,
                steps=[{
                    "agent": s["agent"],
                    "task_type": s.get("task_type", analysis["type"]),
                    "description": f"[{s['agent']}] {task_description}",
                    "depends_on": s.get("dependencies", []),
                    "parallel": s.get("parallel", False),
                } for s in plan],
                metadata={"analysis": analysis},
            )
            result = collaborative_pipeline.execute_pipeline(
                pipeline.id,
                agent_registry=self.agent_registry,
            )
            return result

        sub_tasks = []
        for step in plan:
            sub_tasks.append({
                "agent": step["agent"],
                "type": analysis["type"],
                "description": f"[{step['agent']}] {task_description}",
                "step": step["step"]
            })

        return self._execute_coordination({
            "type": "coordination",
            "description": task_description,
            "sub_tasks": sub_tasks,
            "analysis": analysis
        })

    def auto_delegate_parallel(self, task_description: str) -> dict:
        analysis = self.analyze_task(task_description)
        plan = self.create_execution_plan(analysis)

        if not plan:
            return {
                "success": False,
                "error": "Não foi possível criar plano de execução",
                "analysis": analysis
            }

        sub_tasks = []
        for step in plan:
            sub_tasks.append({
                "agent": step["agent"],
                "type": analysis["type"],
                "description": f"[{step['agent']}] {task_description}",
                "step": step["step"]
            })

        return self._execute_parallel({
            "type": "parallel",
            "description": task_description,
            "sub_tasks": sub_tasks,
            "barrier": "no_barrier",
            "analysis": analysis
        })

    def create_long_horizon_mission(self, description: str, steps: List[Dict] = None) -> str:
        mission_id = checkpoint_manager.create_mission(description, steps)
        checkpoint_manager.save_checkpoint(mission_id, {
            "orchestrator_state": {
                "completed_tasks": len(self.completed_tasks),
                "task_id_counter": self.task_id_counter,
            },
            "timestamp": time.time(),
        })
        if self.on_status:
            self.on_status(f"Missão de longo prazo criada: {mission_id}")
        return mission_id

    def advance_long_horizon(self, mission_id: str, step_result: Dict[str, Any] = None) -> bool:
        checkpoint_manager.advance_step(mission_id, step_result)
        checkpoint_manager.save_checkpoint(mission_id, {
            "orchestrator_state": {
                "completed_tasks": len(self.completed_tasks),
                "task_id_counter": self.task_id_counter,
            },
            "last_step_result": step_result,
            "timestamp": time.time(),
        })
        if step_result and step_result.get("output"):
            checkpoint_manager.add_context(
                mission_id, step_result.get("output", "")
            )
        return True

    def get_mission_status(self, mission_id: str) -> Optional[Dict]:
        data = checkpoint_manager.resume_mission(mission_id)
        if data:
            return data
        return None

    def vision_check_code(self, code: str, expected: str = "",
                          screenshot: str = "") -> Dict:
        result = vision_self_check.check_code_output(
            code=code,
            expected_description=expected,
            output_screenshot_base64=screenshot,
        )
        return {
            "passed": result.passed,
            "confidence": result.confidence,
            "issues": result.issues,
            "suggestions": result.suggestions,
            "elapsed_ms": result.elapsed_ms,
        }

    def recycle_idle_agents(self):
        self._agent_pool.recycle_idle()

    def shutdown(self):
        self.executor.shutdown()
        self._thread_pool.shutdown(wait=False)

    def process_with_personality(self, user_message: str,
                                    ai_response: str) -> Dict:
        try:
            personality.process_interaction(user_message, ai_response)
            return personality.get_communication_profile()
        except Exception:
            return {}

    def get_personality_context(self) -> str:
        try:
            return personality.build_personality_context()
        except Exception:
            return ""

    def get_personality_summary(self) -> Dict:
        try:
            return personality.get_personality_summary()
        except Exception:
            return {}

    def retrieve_agentic(self, query: str, max_iterations: int = None) -> Dict:
        try:
            response = agentic_rag.retrieve(
                query=query,
                max_iterations=max_iterations,
            )
            return {
                "success": True,
                "answer": response.answer,
                "sources": response.sources_used,
                "confidence": response.confidence,
                "iterations": response.iterations,
                "refinements": len(response.refinement_history),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def find_procedures(self, query: str) -> List[Dict]:
        try:
            procs = procedural_memory_sys.find_procedures(query)
            return [
                {
                    "id": p.id,
                    "name": p.name,
                    "description": p.description,
                    "confidence": p.confidence,
                    "success_rate": p.success_rate,
                    "status": p.status.value,
                    "steps": len(p.steps),
                }
                for p in procs
            ]
        except Exception:
            return []

    def learn_procedure(self, name: str, description: str,
                          category: str, steps: List[Dict],
                          trigger_keywords: List[str] = None) -> Optional[str]:
        try:
            return procedural_memory_sys.learn_procedure(
                name=name, description=description,
                category=category, steps=steps,
                trigger_keywords=trigger_keywords,
            )
        except Exception:
            return None

    def process_feedback(self, user_message: str, ai_response: str,
                           success: bool, feedback: str = "") -> Dict:
        try:
            return real_time_learner.process_feedback(
                user_message=user_message,
                ai_response=ai_response,
                success=success,
                feedback=feedback,
            )
        except Exception:
            return {}

    def get_learning_context(self) -> str:
        try:
            return real_time_learner.get_learning_context()
        except Exception:
            return ""

    def get_user_feedback_summary(self) -> Dict:
        try:
            return real_time_learner.get_user_summary()
        except Exception:
            return {}

    def build_enhanced_system_context(self) -> str:
        parts = []
        try:
            personality_ctx = personality.build_personality_context()
            if personality_ctx:
                parts.append(personality_ctx)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        try:
            learning_ctx = real_time_learner.get_learning_context()
            if learning_ctx:
                parts.append(learning_ctx)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        try:
            knowledge_ctx = learning.build_learned_context()
            if knowledge_ctx:
                parts.append(knowledge_ctx)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return "\n\n---\n\n".join(parts)

    def get_system_status(self) -> dict:
        agents_status = {}
        for name, agent in self.agent_registry.items():
            agents_status[name] = agent.get_status()
        try:
            personality_stats = personality.get_personality_summary()
        except Exception:
            personality_stats = {}
        try:
            procedural_stats = procedural_memory_sys.get_stats()
        except Exception:
            procedural_stats = {}
        try:
            rag_stats = agentic_rag.get_stats()
        except Exception:
            rag_stats = {}
        try:
            learner_stats = real_time_learner.get_stats()
        except Exception:
            learner_stats = {}
        return {
            "orchestrator": self.get_status(),
            "agents": agents_status,
            "active_tasks": len(self.active_tasks),
            "completed_tasks": len(self.completed_tasks),
            "registered_agents": len(self.agent_registry),
            "total_agent_tasks": sum(
                a.total_tasks for a in self.agent_registry.values()
            ),
            "total_successful": sum(
                a.successful_tasks for a in self.agent_registry.values()
            ),
            "global_success_rate": self._calculate_global_rate(),
            "llm_intelligence": llm_intelligence.get_stats(),
            "pipeline_stats": collaborative_pipeline.get_stats(),
            "self_verification": self.self_verification.get_stats(),
            "verification_enabled": self._verification_enabled,
            "verification_max_rounds": self._verification_max_rounds,
            "verification_min_confidence": self._min_confidence,
            "personality": personality_stats,
            "procedural_memory": procedural_stats,
            "agentic_rag": rag_stats,
            "real_time_learning": learner_stats,
            "agent_pool": self._agent_pool.get_stats(),
            "checkpointing": checkpoint_manager.get_stats(),
            "vision_self_check": vision_self_check.get_stats(),
            "constitutional_ai": self._get_constitution_stats(),
            "interleaved_thinking": interleaved_thinking.get_stats(),
            "thinking_enabled": self._thinking_enabled,
            "codex_agent": codex_agent.get_status(),
            "adaptive_reasoning": adaptive_reasoning.get_stats(),
            "performance_optimizer": performance_optimizer.get_optimization_report(),
            "intelligence_manager": intelligence_manager.get_statistics(),
            "observability": observability_manager.get_dashboard(),
            "reliability": reliability_manager.get_system_health(),
            "deployment": deployment_manager.get_system_status(),
        }

    def _get_constitution_stats(self) -> Dict:
        try:
            from core.constitutional_ai import constitution
            return constitution.get_stats()
        except Exception:
            return {}

    def debate(
        self,
        topic: str,
        agents: List[str] = None,
        rounds: int = 3,
        on_round: callable = None,
    ) -> Dict:
        debate_agents = agents or list(self.agent_registry.keys())[:3]
        if len(debate_agents) < 2:
            return {"success": False, "error": "Precisa de pelo menos 2 agentes para debater"}

        if self.on_status:
            self.on_status(f" Iniciando debate: {topic[:50]}...")

        history = []
        positions = {}

        for agent_name in debate_agents:
            if agent_name in self.agent_registry:
                agent = self.agent_registry[agent_name]
                result = self.delegate_task(agent_name, {
                    "type": "analyze",
                    "description": f"Analise este problema e proponha uma solução:\n{topic}",
                    "params": {"debate": True},
                })
                positions[agent_name] = result
                history.append({"round": 0, "agent": agent_name, "content": str(result.get("result", result))})

        for r in range(1, rounds + 1):
            if self.on_status:
                self.on_status(f" Round {r}/{rounds} do debate...")
            for agent_name in debate_agents:
                other_positions = {k: v for k, v in positions.items() if k != agent_name}
                critique_prompt = (
                    f"Voce esta no round {r}/{rounds} de um debate.\n"
                    f"Tópico: {topic}\n\n"
                    f"Posições dos outros agentes:\n"
                    + "\n".join(f"- {k}: {str(v)[:500]}" for k, v in other_positions.items())
                    + f"\n\nConsiderando as críticas dos outros, refine sua posição. "
                    f"Se concordar com algum ponto, incorpore-o. Se discordar, justifique."
                )
                result = self.delegate_task(agent_name, {
                    "type": "analyze",
                    "description": critique_prompt,
                    "params": {"debate": True, "round": r},
                })
                positions[agent_name] = result
                history.append({"round": r, "agent": agent_name, "content": str(result.get("result", result))})
                if on_round:
                    on_round(r, agent_name, result)

        final_prompt = (
            f"Debate sobre: {topic}\n\n"
            f"Histórico completo do debate:\n"
            + "\n".join(f"Round {h['round']} - {h['agent']}: {h['content'][:300]}" for h in history)
            + "\n\nCom base em todo o debate, produza UMA resposta final consolidada "
            f"que represente o melhor consenso ou a melhor posição, justificando."
        )

        if debate_agents:
            chair = debate_agents[0]
            final_result = self.delegate_task(chair, {
                "type": "analyze",
                "description": final_prompt,
            })
        else:
            final_result = {"success": False, "error": "No agents available"}

        if self.on_status:
            self.on_status(f" Debate concluído!")

        return {
            "success": True,
            "topic": topic,
            "rounds": rounds,
            "agents_involved": debate_agents,
            "history": history,
            "final_result": final_result,
            "consensus": final_result.get("result", final_result),
        }

    def _calculate_global_rate(self) -> str:
        total = sum(a.total_tasks for a in self.agent_registry.values())
        success = sum(a.successful_tasks for a in self.agent_registry.values())
        if total == 0:
            try:
                from core.learning import learning
                stats = learning.get_stats_summary()
                return stats.get("success_rate", "50%")
            except Exception:
                return "50%"
        return f"{(success / total) * 100:.0f}%"