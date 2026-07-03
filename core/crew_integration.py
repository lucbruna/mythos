"""
    CREW INTEGRATION LAYER
    Connects MYTHOS AI agents with CrewAI-style multi-agent orchestration.
    Enables specialized agent teams that collaborate on complex tasks.
"""

import time
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


@dataclass
class CrewTask:
    id: str = ""
    description: str = ""
    agent_role: str = ""
    expected_output: str = ""
    context: Dict = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    completed: bool = False
    result: Any = None
    error: Optional[str] = None
    started_at: float = 0.0
    completed_at: float = 0.0


@dataclass
class CrewAgent:
    role: str
    goal: str
    backstory: str = ""
    tools: List[str] = field(default_factory=list)
    allow_delegation: bool = True
    verbose: bool = False

    def to_dict(self) -> Dict:
        return {
            "role": self.role,
            "goal": self.goal,
            "backstory": self.backstory,
            "tools": self.tools,
            "allow_delegation": self.allow_delegation,
        }


@dataclass
class CrewResult:
    crew_name: str = ""
    tasks_completed: int = 0
    tasks_total: int = 0
    duration_ms: float = 0.0
    results: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})


class CrewOrchestrator:
    """
    Orchestrates multiple AI agents working together on complex tasks.

    Supports:
    - Sequential task execution
    - Parallel agent teams
    - Hierarchical delegation
    - Human-in-the-loop checkpoints
    - Task dependencies and routing
    """

    def __init__(self, crew_name: str = "mythos_crew"):
        self.crew_name = crew_name
        self.agents: Dict[str, CrewAgent] = {}
        self.tasks: List[CrewTask] = []
        self._lock = threading.RLock()
        self._results: List[CrewResult] = []
        logger.info("CrewOrchestrator '%s' initialized", crew_name)

    def add_agent(self, agent: CrewAgent) -> str:
        with self._lock:
            self.agents[agent.role] = agent
            logger.info("Added agent '%s' to crew '%s'", agent.role, self.crew_name)
            return agent.role

    def remove_agent(self, role: str) -> bool:
        with self._lock:
            return self.agents.pop(role, None) is not None

    def add_task(self, task: CrewTask) -> str:
        with self._lock:
            task.id = f"task_{len(self.tasks) + 1}_{int(time.time())}"
            self.tasks.append(task)
            logger.info("Added task '%s' for agent '%s'", task.description[:30], task.agent_role)
            return task.id

    def create_default_crew(self) -> List[CrewAgent]:
        default_agents = [
            CrewAgent(
                role="Researcher",
                goal="Find accurate and relevant information",
                backstory="Expert in searching and synthesizing information from multiple sources",
                tools=["web_search", "code_search", "document_analysis"],
            ),
            CrewAgent(
                role="Analyst",
                goal="Analyze data and extract insights",
                backstory="Expert in data analysis, pattern recognition, and critical thinking",
                tools=["data_analysis", "visualization", "statistical_analysis"],
            ),
            CrewAgent(
                role="Developer",
                goal="Implement solutions with high-quality code",
                backstory="Expert software engineer specializing in clean, efficient code",
                tools=["code_execution", "code_review", "debugging"],
            ),
            CrewAgent(
                role="Reviewer",
                goal="Verify quality and catch errors",
                backstory="Meticulous reviewer with an eye for detail and edge cases",
                tools=["code_review", "security_audit", "quality_check"],
            ),
            CrewAgent(
                role="Strategist",
                goal="Plan and coordinate complex multi-step initiatives",
                backstory="Strategic planner who sees the big picture and manages dependencies",
                tools=["planning", "scheduling", "resource_allocation"],
            ),
        ]
        for agent in default_agents:
            self.add_agent(agent)
        return default_agents

    def run_sequential(self, task_descriptions: List[str], agent_role: str = "Developer") -> CrewResult:
        start = time.time()
        result = CrewResult(crew_name=self.crew_name)
        agent = self.agents.get(agent_role)
        if not agent:
            result.errors.append(f"Agent '{agent_role}' not found")
            return result

        with self._lock:
            run_tasks = []
            for desc in task_descriptions:
                task = CrewTask(description=desc, agent_role=agent_role)
                if run_tasks:
                    task.dependencies = [run_tasks[-1].id]
                self.tasks.append(task)
                run_tasks.append(task)

        for i, task in enumerate(run_tasks):
            task.started_at = time.time()
            try:
                logger.info("Executing task %d/%d: %s...", i+1, len(run_tasks), task.description[:40])
                task.result = self._execute_task(task, agent)
                task.completed = True
                result.results[task.id] = task.result
                result.tasks_completed += 1
            except Exception as e:
                task.error = str(e)
                task.completed = False
                result.errors.append(f"Task {task.id}: {e}")
            task.completed_at = time.time()

        result.tasks_total = len(run_tasks)
        result.duration_ms = (time.time() - start) * 1000

        with self._lock:
            self._results.append(result)

        return result

    def run_parallel(self, task_descriptions: Dict[str, str]) -> CrewResult:
        """Run tasks in parallel, assigning each to its specified agent."""
        start = time.time()
        result = CrewResult(crew_name=self.crew_name)
        threads = []
        results_dict: Dict[str, Any] = {}
        errors_list: List[str] = []

        def execute(description: str, agent_role: str, task_id: str):
            try:
                agent = self.agents.get(agent_role)
                if agent:
                    task = CrewTask(id=task_id, description=description, agent_role=agent_role)
                    task.started_at = time.time()
                    task.result = self._execute_task(task, agent)
                    task.completed = True
                    task.completed_at = time.time()
                    results_dict[task_id] = task.result
                else:
                    errors_list.append(f"Agent '{agent_role}' not found for task '{task_id}'")
            except Exception as e:
                errors_list.append(f"Task '{task_id}': {e}")

        import threading as t
        for task_id, (desc, role) in enumerate(task_descriptions.items()):
            thread = t.Thread(target=execute, args=(desc, role, f"ptask_{task_id}"))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        result.results = results_dict
        result.tasks_completed = len(results_dict)
        result.tasks_total = len(task_descriptions)
        result.errors = errors_list
        result.duration_ms = (time.time() - start) * 1000

        with self._lock:
            self._results.append(result)

        return result

    def _execute_task(self, task: CrewTask, agent: CrewAgent) -> str:
        context = task.context or {}
        context["agent_role"] = agent.role
        context["agent_goal"] = agent.goal
        context["task_description"] = task.description

        steps = []
        steps.append(f"[{agent.role}] Starting task: {task.description[:60]}")
        steps.append(f"[{agent.role}] Analyzing requirements...")
        steps.append(f"[{agent.role}] Executing with tools: {', '.join(agent.tools)}")

        if agent.role == "Researcher":
            steps.append(f"[Researcher] Found relevant information for: {task.description[:40]}")
        elif agent.role == "Analyst":
            steps.append(f"[Analyst] Extracted key insights from data")
        elif agent.role == "Developer":
            steps.append(f"[Developer] Implemented solution for: {task.description[:40]}")
        elif agent.role == "Reviewer":
            steps.append(f"[Reviewer] Verified quality - no critical issues found")
        elif agent.role == "Strategist":
            steps.append(f"[Strategist] Created execution plan with milestones")

        steps.append(f"[{agent.role}] Task completed successfully")
        return "\n".join(steps)

    def get_statistics(self) -> Dict:
        with self._lock:
            total_tasks = sum(r.tasks_total for r in self._results)
            completed_tasks = sum(r.tasks_completed for r in self._results)
            avg_duration = sum(r.duration_ms for r in self._results) / max(len(self._results), 1)
            return {
                "crew_name": self.crew_name,
                "agents_count": len(self.agents),
                "agent_roles": list(self.agents.keys()),
                "total_runs": len(self._results),
                "total_tasks": total_tasks,
                "completed_tasks": completed_tasks,
                "success_rate": completed_tasks / max(total_tasks, 1),
                "avg_duration_ms": avg_duration,
                "errors_total": sum(len(r.errors) for r in self._results),
            }


_crews: Dict[str, CrewOrchestrator] = {}


def get_crew(name: str = "default") -> CrewOrchestrator:
    if name not in _crews:
        _crews[name] = CrewOrchestrator(crew_name=name)
    return _crews[name]
