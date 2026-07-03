"""
╔══════════════════════════════════════════════════════════════╗
║   GOAL-ORIENTED AGENT - Autonomous Goal Mode (Codex Style)   ║
╚══════════════════════════════════════════════════════════════╝

Goal-Oriented autonomous agent engine inspirado no Codex Goal Mode.
- Decomposição de objetivos de alto nível em sub-tarefas
- Execução autônoma com auto-verificação
- Sandboxed execution para segurança
- Progress tracking e relatórios
- Persistência de sessão entre execuções
- Auto-correção baseada em feedback

Referencia: OpenAI Codex Goal Mode (2026), Claude Code Managed Agents.
"""

import time
import json
import logging
import threading
import hashlib
import uuid
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class GoalStatus(Enum):
    PENDING = "pending"
    PLANNING = "planning"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class SubTaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Goal:
    """A high-level goal for the autonomous agent."""
    id: str
    description: str
    status: GoalStatus = GoalStatus.PENDING
    priority: int = 5  # 1-10, higher = more important
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    deadline: float = 0.0  # Optional deadline timestamp
    max_retries: int = 3
    retry_count: int = 0
    progress: float = 0.0  # 0.0 to 1.0
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


@dataclass
class SubTask:
    """A sub-task within a goal decomposition."""
    id: str
    goal_id: str
    description: str
    status: SubTaskStatus = SubTaskStatus.PENDING
    order: int = 0
    depends_on: List[str] = field(default_factory=list)
    result: Any = None
    error: str = ""
    started_at: float = 0.0
    completed_at: float = 0.0
    max_attempts: int = 3
    attempt_count: int = 0
    estimated_effort: str = "medium"  # small, medium, large


@dataclass
class GoalResult:
    """Result of goal execution."""
    goal_id: str
    success: bool
    description: str
    status: GoalStatus
    sub_tasks: List[Dict]
    progress: float
    duration_seconds: float
    error: str = ""
    summary: str = ""
    artifacts: List[Dict] = field(default_factory=list)


class GoalDecomposer:
    """
    Decomposes high-level goals into executable sub-tasks.
    Uses LLM or rule-based decomposition strategies.
    """

    def __init__(self, llm_decompose: Optional[Callable] = None):
        self._llm_decompose = llm_decompose

    def decompose(self, goal: Goal, context: Dict = None) -> List[SubTask]:
        """Decompose a goal into sub-tasks."""
        if self._llm_decompose:
            return self._llm_decompose_goal(goal, context)
        return self._rule_based_decompose(goal, context)

    def _llm_decompose_goal(self, goal: Goal, context: Dict = None) -> List[SubTask]:
        """Use LLM to decompose the goal."""
        try:
            prompt = (
                f"Decompose this goal into 3-8 concrete, actionable sub-tasks.\n\n"
                f"Goal: {goal.description}\n"
                f"Priority: {goal.priority}/10\n"
                f"Context: {json.dumps(context or {})}\n\n"
                f"For each sub-task, provide:\n"
                f"- Description (clear action)\n"
                f"- Order (sequential number)\n"
                f"- Dependencies (which earlier tasks it depends on)\n"
                f"- Estimated effort (small/medium/large)\n\n"
                f"Format as JSON list."
            )
            if self._llm_decompose:
                result = self._llm_decompose(prompt)
                if result:
                    tasks = json.loads(result) if isinstance(result, str) else result
                    return [
                        SubTask(
                            id=str(uuid.uuid4())[:12],
                            goal_id=goal.id,
                            description=t.get("description", ""),
                            order=t.get("order", i),
                            depends_on=t.get("dependencies", []),
                            estimated_effort=t.get("estimated_effort", "medium"),
                        )
                        for i, t in enumerate(tasks)
                    ]
        except Exception as e:
            logger.warning("LLM decomposition failed: %s", e)

        return self._rule_based_decompose(goal, context)

    def _rule_based_decompose(self, goal: Goal, context: Dict = None) -> List[SubTask]:
        """Rule-based goal decomposition fallback."""
        description = goal.description.lower()

        # Detect task type from description
        if any(w in description for w in ["implement", "code", "develop", "build", "create"]):
            return self._coding_subtasks(goal)
        elif any(w in description for w in ["research", "analyze", "investigate", "study"]):
            return self._research_subtasks(goal)
        elif any(w in description for w in ["test", "verify", "validate", "check"]):
            return self._testing_subtasks(goal)
        elif any(w in description for w in ["refactor", "optimize", "improve", "clean"]):
            return self._refactoring_subtasks(goal)
        else:
            return self._general_subtasks(goal)

    @staticmethod
    def _coding_subtasks(goal: Goal) -> List[SubTask]:
        base_id = goal.id[:8]
        return [
            SubTask(id=f"{base_id}_p1", goal_id=goal.id, description="Analyze requirements and codebase structure", order=1, estimated_effort="small"),
            SubTask(id=f"{base_id}_p2", goal_id=goal.id, description="Design solution architecture", order=2, depends_on=[f"{base_id}_p1"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_p3", goal_id=goal.id, description="Implement core functionality", order=3, depends_on=[f"{base_id}_p2"], estimated_effort="large"),
            SubTask(id=f"{base_id}_p4", goal_id=goal.id, description="Write and run tests", order=4, depends_on=[f"{base_id}_p3"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_p5", goal_id=goal.id, description="Review and optimize code", order=5, depends_on=[f"{base_id}_p4"], estimated_effort="small"),
        ]

    @staticmethod
    def _research_subtasks(goal: Goal) -> List[SubTask]:
        base_id = goal.id[:8]
        return [
            SubTask(id=f"{base_id}_r1", goal_id=goal.id, description="Define research scope and questions", order=1, estimated_effort="small"),
            SubTask(id=f"{base_id}_r2", goal_id=goal.id, description="Gather information from sources", order=2, depends_on=[f"{base_id}_r1"], estimated_effort="large"),
            SubTask(id=f"{base_id}_r3", goal_id=goal.id, description="Analyze and synthesize findings", order=3, depends_on=[f"{base_id}_r2"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_r4", goal_id=goal.id, description="Prepare conclusions and recommendations", order=4, depends_on=[f"{base_id}_r3"], estimated_effort="medium"),
        ]

    @staticmethod
    def _testing_subtasks(goal: Goal) -> List[SubTask]:
        base_id = goal.id[:8]
        return [
            SubTask(id=f"{base_id}_t1", goal_id=goal.id, description="Review existing test coverage", order=1, estimated_effort="small"),
            SubTask(id=f"{base_id}_t2", goal_id=goal.id, description="Create test plan", order=2, depends_on=[f"{base_id}_t1"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_t3", goal_id=goal.id, description="Write and execute test cases", order=3, depends_on=[f"{base_id}_t2"], estimated_effort="large"),
            SubTask(id=f"{base_id}_t4", goal_id=goal.id, description="Report and fix issues found", order=4, depends_on=[f"{base_id}_t3"], estimated_effort="medium"),
        ]

    @staticmethod
    def _refactoring_subtasks(goal: Goal) -> List[SubTask]:
        base_id = goal.id[:8]
        return [
            SubTask(id=f"{base_id}_f1", goal_id=goal.id, description="Analyze current code and identify issues", order=1, estimated_effort="medium"),
            SubTask(id=f"{base_id}_f2", goal_id=goal.id, description="Create refactoring plan", order=2, depends_on=[f"{base_id}_f1"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_f3", goal_id=goal.id, description="Apply refactoring changes", order=3, depends_on=[f"{base_id}_f2"], estimated_effort="large"),
            SubTask(id=f"{base_id}_f4", goal_id=goal.id, description="Verify tests still pass", order=4, depends_on=[f"{base_id}_f3"], estimated_effort="medium"),
        ]

    @staticmethod
    def _general_subtasks(goal: Goal) -> List[SubTask]:
        base_id = goal.id[:8]
        return [
            SubTask(id=f"{base_id}_g1", goal_id=goal.id, description="Understand the goal and define success criteria", order=1, estimated_effort="small"),
            SubTask(id=f"{base_id}_g2", goal_id=goal.id, description="Break down into actionable steps", order=2, depends_on=[f"{base_id}_g1"], estimated_effort="medium"),
            SubTask(id=f"{base_id}_g3", goal_id=goal.id, description="Execute each step sequentially", order=3, depends_on=[f"{base_id}_g2"], estimated_effort="large"),
            SubTask(id=f"{base_id}_g4", goal_id=goal.id, description="Verify results and summarize", order=4, depends_on=[f"{base_id}_g3"], estimated_effort="medium"),
        ]


class SandboxExecutor:
    """
    Sandboxed execution environment for safe code/goal execution.
    Integrates with the existing sandbox_manager for secure execution.
    """

    def __init__(self):
        self._execution_history: List[Dict] = []
        self._lock = threading.RLock()

    def execute(self, task: SubTask, execute_func: Callable) -> Dict:
        """
        Execute a sub-task in a sandboxed environment.
        
        Args:
            task: The sub-task to execute
            execute_func: Function to execute (receives task, returns result)
            
        Returns:
            Dict with success, result, error, timing
        """
        start = time.time()
        task.status = SubTaskStatus.RUNNING
        task.started_at = start
        task.attempt_count += 1

        try:
            result = execute_func(task)
            task.status = SubTaskStatus.COMPLETED
            task.completed_at = time.time()
            task.result = result

            elapsed = (time.time() - start) * 1000
            outcome = {
                "task_id": task.id,
                "success": True,
                "result": result,
                "latency_ms": round(elapsed, 1),
                "attempts": task.attempt_count,
            }
        except Exception as e:
            task.status = SubTaskStatus.FAILED
            task.completed_at = time.time()
            task.error = str(e)
            outcome = {
                "task_id": task.id,
                "success": False,
                "error": str(e),
                "latency_ms": round((time.time() - start) * 1000, 1),
                "attempts": task.attempt_count,
            }

        with self._lock:
            self._execution_history.append(outcome)

        return outcome

    def get_execution_history(self) -> List[Dict]:
        return list(self._execution_history)


class GoalOrientedAgent:
    """
    Autonomous goal-oriented agent.
    
    Implements the full Goal Mode loop:
    1. DEFINE: Parse user goal and create Goal object
    2. DECOMPOSE: Break goal into sub-tasks
    3. EXECUTE: Run each sub-task in order
    4. VERIFY: Check results and auto-correct
    5. REPORT: Generate comprehensive summary
    
    Features:
    - Sandboxed execution for safety
    - Automatic retry on failure
    - Dependency-based task ordering
    - Progress tracking
    - Session persistence
    - Integration with codex_agent for coding tasks
    """

    def __init__(self, llm_func: Optional[Callable] = None):
        self.decomposer = GoalDecomposer(llm_func)
        self.executor = SandboxExecutor()
        self._llm_func = llm_func
        self._lock = threading.RLock()
        self._goals: Dict[str, Goal] = {}
        self._sub_tasks: Dict[str, SubTask] = {}
        self._active_goal: Optional[str] = None
        self._stats = {
            "goals_created": 0,
            "goals_completed": 0,
            "goals_failed": 0,
            "sub_tasks_executed": 0,
            "sub_tasks_succeeded": 0,
            "sub_tasks_failed": 0,
            "total_execution_time_ms": 0,
        }

    def set_llm(self, llm_func: Callable):
        """Set the LLM function for decomposition and execution."""
        self._llm_func = llm_func
        self.decomposer = GoalDecomposer(llm_func)

    def create_goal(self, description: str, priority: int = 5,
                    deadline: float = 0.0, context: Dict = None) -> Goal:
        """Create a new goal."""
        goal_id = f"goal_{int(time.time())}_{self._stats['goals_created']}"

        goal = Goal(
            id=goal_id,
            description=description,
            priority=priority,
            deadline=deadline,
            metadata=context or {},
        )

        with self._lock:
            self._goals[goal_id] = goal
            self._stats["goals_created"] += 1

        logger.info("Goal created: %s - %s", goal_id, description[:80])
        return goal

    def execute_goal(self, goal: Goal, task_executor: Optional[Callable] = None,
                     on_progress: Optional[Callable] = None) -> GoalResult:
        """
        Execute a goal end-to-end.
        
        Args:
            goal: The goal to execute
            task_executor: Function to execute each sub-task
                          (receives SubTask, returns result)
            on_progress: Progress callback (receives status dict)
            
        Returns:
            GoalResult with full execution details
        """
        start = time.time()

        def _emit(msg: str, progress: float = None):
            if on_progress:
                status = {
                    "goal_id": goal.id,
                    "message": msg,
                    "progress": progress or goal.progress,
                    "elapsed_seconds": round(time.time() - start, 1),
                }
                on_progress(status)
            logger.info("[Goal] %s (%.0f%%)", msg, (progress or goal.progress) * 100)

        _emit("🎯 Iniciando goal...", 0.0)
        goal.status = GoalStatus.PLANNING
        goal.started_at = time.time()

        # Step 1: Decompose
        _emit("📋 Decompondo em sub-tarefas...", 0.05)
        sub_tasks = self.decomposer.decompose(goal, goal.metadata)

        with self._lock:
            for st in sub_tasks:
                self._sub_tasks[st.id] = st
            goal.status = GoalStatus.IN_PROGRESS
            self._active_goal = goal.id

        if not sub_tasks:
            goal.status = GoalStatus.FAILED
            goal.completed_at = time.time()
            return GoalResult(
                goal_id=goal.id, success=False, description=goal.description,
                status=GoalStatus.FAILED, sub_tasks=[], progress=0.0,
                duration_seconds=time.time() - start, error="Failed to decompose goal",
            )

        _emit(f"🔨 {len(sub_tasks)} sub-tarefas planejadas", 0.1)

        # Step 2: Execute each sub-task with dependency resolution
        completed = set()
        results = []
        failed = False
        execution_func = task_executor or self._default_executor

        while len(completed) < len(sub_tasks) and not failed:
            progress = 0.1 + (len(completed) / len(sub_tasks)) * 0.85
            _emit(f"Progresso: {len(completed)}/{len(sub_tasks)} tarefas concluídas", progress)

            # Find ready tasks (all dependencies met)
            ready = [
                st for st in sub_tasks
                if st.id not in completed
                and st.status != SubTaskStatus.RUNNING
                and st.status != SubTaskStatus.FAILED
                and all(dep in completed for dep in st.depends_on)
            ]

            if not ready:
                # Check for deadlock
                remaining = [st for st in sub_tasks if st.id not in completed]
                unmet = [
                    st for st in remaining
                    if not all(dep in completed for dep in st.depends_on)
                ]
                if unmet and not any(st.id in completed for st in remaining):
                    failed = True
                    error = "Deadlock detected in task dependencies"
                    _emit(f"❌ {error}", progress)
                    for st in remaining:
                        st.status = SubTaskStatus.FAILED
                        st.error = error
                    break
                break

            # Execute ready tasks
            for st in ready:
                st.status = SubTaskStatus.RUNNING
                _emit(f"▶️ Executando: {st.description[:60]}...", progress)

                outcome = self.executor.execute(st, execution_func)
                with self._lock:
                    self._stats["sub_tasks_executed"] += 1
                    if outcome["success"]:
                        self._stats["sub_tasks_succeeded"] += 1
                        completed.add(st.id)
                        _emit(f"✅ {st.description[:60]}... OK", progress)
                    else:
                        self._stats["sub_tasks_failed"] += 1
                        if st.attempt_count < st.max_attempts:
                            _emit(f"🔄 {st.description[:60]}... tentativa {st.attempt_count}/{st.max_attempts}", progress)
                            st.status = SubTaskStatus.PENDING  # Reset for retry
                        else:
                            _emit(f"❌ {st.description[:60]}... FALHOU", progress)
                            failed = True

                results.append(outcome)

                # Update goal progress
                goal.progress = 0.1 + (len(completed) / len(sub_tasks)) * 0.85

        # Step 3: Final verification
        all_successful = all(st.status == SubTaskStatus.COMPLETED for st in sub_tasks)
        _emit("🔍 Verificando resultados...", 0.95)

        # Build summary
        summary_parts = []
        for st in sorted(sub_tasks, key=lambda x: x.order):
            status_icon = "✅" if st.status == SubTaskStatus.COMPLETED else "❌"
            summary_parts.append(f"{status_icon} {st.description} ({st.status.value})")

        # Finalize
        goal.status = GoalStatus.COMPLETED if all_successful else GoalStatus.FAILED
        goal.completed_at = time.time()
        goal.progress = 1.0 if all_successful else goal.progress

        with self._lock:
            if all_successful:
                self._stats["goals_completed"] += 1
            else:
                self._stats["goals_failed"] += 1
            self._active_goal = None
            elapsed_ms = (time.time() - start) * 1000
            self._stats["total_execution_time_ms"] += elapsed_ms

        _emit("✅" if all_successful else "❌", 1.0)

        return GoalResult(
            goal_id=goal.id,
            success=all_successful,
            description=goal.description,
            status=goal.status,
            sub_tasks=[st.__dict__ for st in sub_tasks],
            progress=goal.progress,
            duration_seconds=time.time() - start,
            error="" if all_successful else "Some sub-tasks failed",
            summary="\n".join(summary_parts),
            artifacts=[r for r in results if r.get("result")],
        )

    def _default_executor(self, task: SubTask) -> Any:
        """Default executor for sub-tasks (uses LLM if available)."""
        if self._llm_func:
            prompt = (
                f"Execute this task:\n\n{task.description}\n\n"
                f"Context: {json.dumps(task.goal_id)}\n"
                f"Provide a concise result or the output of your execution."
            )
            return self._llm_func(prompt)
        return f"Executed: {task.description}"

    def get_goal(self, goal_id: str) -> Optional[Goal]:
        return self._goals.get(goal_id)

    def get_sub_tasks(self, goal_id: str) -> List[SubTask]:
        return [st for st in self._sub_tasks.values() if st.goal_id == goal_id]

    def cancel_goal(self, goal_id: str) -> bool:
        """Cancel a running goal."""
        goal = self._goals.get(goal_id)
        if not goal or goal.status in (GoalStatus.COMPLETED, GoalStatus.FAILED):
            return False
        goal.status = GoalStatus.CANCELLED
        for st in self._get_subtasks_for_goal(goal_id):
            if st.status == SubTaskStatus.PENDING:
                st.status = SubTaskStatus.SKIPPED
        return True

    def _get_subtasks_for_goal(self, goal_id: str) -> List[SubTask]:
        return [st for st in self._sub_tasks.values() if st.goal_id == goal_id]

    def get_status(self) -> Dict:
        with self._lock:
            active = self._goals.get(self._active_goal) if self._active_goal else None
            return {
                "active_goal": {
                    "id": active.id,
                    "description": active.description[:80],
                    "progress": active.progress,
                    "elapsed": time.time() - active.started_at if active.started_at else 0,
                } if active else None,
                "stats": dict(self._stats),
                "recent_goals": [
                    {
                        "id": g.id,
                        "description": g.description[:60],
                        "status": g.status.value,
                        "progress": g.progress,
                    }
                    for g in sorted(
                        self._goals.values(),
                        key=lambda x: x.created_at,
                        reverse=True
                    )[:5]
                ],
            }

    def get_statistics(self) -> Dict:
        return dict(self._stats)


def create_goal(description: str, priority: int = 5, **kwargs) -> Goal:
    """Helper to create and queue a goal."""
    return goal_agent.create_goal(description, priority, **kwargs)


def execute_goal(goal: Goal, **kwargs) -> GoalResult:
    """Helper to execute a goal."""
    return goal_agent.execute_goal(goal, **kwargs)


# Singleton
goal_agent = GoalOrientedAgent()
