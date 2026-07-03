"""Tests for Goal-Oriented Agent - Autonomous Goal Mode."""

import pytest
from core.goal_oriented_agent import (
    goal_agent, GoalOrientedAgent, Goal, GoalResult, SubTask,
    GoalStatus, SubTaskStatus, GoalDecomposer, SandboxExecutor,
)


class TestGoalAndSubTask:
    """Tests for Goal and SubTask data classes."""

    def test_create_goal(self):
        """Creating a goal should set all fields."""
        goal = Goal(id="test_1", description="Test goal", priority=7)
        assert goal.id == "test_1"
        assert goal.description == "Test goal"
        assert goal.priority == 7
        assert goal.status == GoalStatus.PENDING
        assert goal.progress == 0.0

    def test_goal_defaults(self):
        """Goals should have sensible defaults."""
        goal = Goal(id="g1", description="Test")
        assert goal.priority == 5
        assert goal.max_retries == 3
        assert goal.status == GoalStatus.PENDING

    def test_create_subtask(self):
        """Creating a sub-task should work."""
        task = SubTask(id="st1", goal_id="g1", description="Do something", order=1)
        assert task.id == "st1"
        assert task.goal_id == "g1"
        assert task.status == SubTaskStatus.PENDING
        assert task.estimated_effort == "medium"

    def test_subtask_dependencies(self):
        """Sub-tasks should support dependencies."""
        task = SubTask(id="st2", goal_id="g1", description="Step 2", order=2,
                       depends_on=["st1"])
        assert "st1" in task.depends_on

    def test_goal_status_transitions(self):
        """Goal status enum should cover all states."""
        statuses = [s for s in GoalStatus]
        assert GoalStatus.PENDING in statuses
        assert GoalStatus.COMPLETED in statuses
        assert GoalStatus.FAILED in statuses
        assert GoalStatus.CANCELLED in statuses

    def test_goal_result_creation(self):
        """GoalResult should store execution results."""
        result = GoalResult(
            goal_id="g1", success=True, description="Test",
            status=GoalStatus.COMPLETED, sub_tasks=[], progress=1.0,
            duration_seconds=1.5, summary="All done",
        )
        assert result.success is True
        assert result.progress == 1.0
        assert result.summary == "All done"


class TestGoalDecomposer:
    """Tests for goal decomposition strategies."""

    def test_coding_task_decomposition(self):
        """Coding tasks should produce coding sub-tasks."""
        decomposer = GoalDecomposer()
        goal = Goal(id="g1", description="Implement user authentication system")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3
        assert any("Analyze" in t.description for t in tasks)
        assert any("Implement" in t.description for t in tasks)
        assert any("tests" in t.description.lower() for t in tasks)

    def test_research_task_decomposition(self):
        """Research tasks should produce research sub-tasks."""
        decomposer = GoalDecomposer()
        goal = Goal(id="g2", description="Research machine learning algorithms")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3
        assert any("scope" in t.description.lower() for t in tasks)

    def test_testing_task_decomposition(self):
        """Testing tasks should produce testing sub-tasks."""
        decomposer = GoalDecomposer()
        goal = Goal(id="g3", description="Test the login module")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3
        assert any("test" in t.description.lower() for t in tasks)

    def test_refactoring_task_decomposition(self):
        """Refactoring tasks should produce refactoring sub-tasks."""
        decomposer = GoalDecomposer()
        goal = Goal(id="g4", description="Refactor the database layer")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3
        assert any("refactor" in t.description.lower() for t in tasks)

    def test_general_task_decomposition(self):
        """General tasks should produce generic sub-tasks."""
        decomposer = GoalDecomposer()
        goal = Goal(id="g5", description="Organize the team meeting")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3

    def test_decomposition_with_llm(self):
        """Decomposition with custom LLM function should work."""
        def mock_llm(prompt: str) -> str:
            return '[{"description": "Custom step", "order": 1}]'

        decomposer = GoalDecomposer(llm_decompose=mock_llm)
        goal = Goal(id="g6", description="Custom goal")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 1

    def test_decomposition_with_failing_llm(self):
        """Failing LLM should fall back to rule-based."""
        def failing_llm(prompt: str) -> str:
            raise RuntimeError("LLM failed")

        decomposer = GoalDecomposer(llm_decompose=failing_llm)
        goal = Goal(id="g7", description="Build something")
        tasks = decomposer.decompose(goal)
        assert len(tasks) >= 3  # Falls back to rule-based


class TestSandboxExecutor:
    """Tests for the sandboxed task executor."""

    def test_successful_execution(self):
        """Successful tasks should complete correctly."""
        executor = SandboxExecutor()
        task = SubTask(id="ex1", goal_id="g1", description="Execute", order=1)

        def success_func(t):
            return "Success result"

        outcome = executor.execute(task, success_func)
        assert outcome["success"] is True
        assert outcome["result"] == "Success result"
        assert task.status == SubTaskStatus.COMPLETED

    def test_failed_execution(self):
        """Failed tasks should report errors."""
        executor = SandboxExecutor()
        task = SubTask(id="ex2", goal_id="g1", description="Fail", order=1)

        def fail_func(t):
            raise ValueError("Something went wrong")

        outcome = executor.execute(task, fail_func)
        assert outcome["success"] is False
        assert "Something went wrong" in outcome["error"]
        assert task.status == SubTaskStatus.FAILED

    def test_execution_tracking(self):
        """Execution history should be tracked."""
        executor = SandboxExecutor()
        task = SubTask(id="ex3", goal_id="g1", description="Track", order=1)
        executor.execute(task, lambda t: "ok")
        history = executor.get_execution_history()
        assert len(history) >= 1
        assert history[0]["task_id"] == "ex3"


class TestGoalOrientedAgent:
    """Tests for the main Goal-Oriented Agent."""

    def test_create_goal(self):
        """Creating a goal via the agent should work."""
        goal = goal_agent.create_goal("Test goal", priority=8)
        assert goal.description == "Test goal"
        assert goal.priority == 8
        assert goal.id.startswith("goal_")
        assert goal_agent.get_goal(goal.id) is not None

    def test_execute_simple_goal(self):
        """Executing a simple goal should complete successfully."""
        def executor(task):
            return f"Done: {task.description}"

        goal = goal_agent.create_goal("Simple test", priority=1)
        result = goal_agent.execute_goal(goal, task_executor=executor)
        assert result.success is True
        assert result.progress == 1.0
        assert len(result.sub_tasks) >= 3

    def test_execute_with_progress_callback(self):
        """Progress callback should be called during execution."""
        progress_updates = []

        def on_progress(status):
            progress_updates.append(status)

        def executor(task):
            return f"Done: {task.description}"

        goal = goal_agent.create_goal("Progress test")
        result = goal_agent.execute_goal(goal, task_executor=executor,
                                          on_progress=on_progress)
        assert len(progress_updates) > 0
        assert result.success is True

    def test_cancel_goal(self):
        """Cancelling a goal should work."""
        goal = goal_agent.create_goal("Cancellable")
        assert goal_agent.cancel_goal(goal.id) is True

    def test_cancel_completed_goal(self):
        """Cancelling a completed goal should return False."""
        goal = goal_agent.create_goal("Already done")
        goal.status = GoalStatus.COMPLETED
        assert goal_agent.cancel_goal(goal.id) is False

    def test_get_status(self):
        """Getting agent status should return valid info."""
        status = goal_agent.get_status()
        assert "stats" in status
        assert "recent_goals" in status

    def test_get_statistics(self):
        """Agent statistics should be available."""
        stats = goal_agent.get_statistics()
        assert "goals_created" in stats
        assert "goals_completed" in stats
        assert "goals_failed" in stats

    def test_sub_tasks_for_goal(self):
        """Getting sub-tasks for a goal should work."""
        goal = goal_agent.create_goal("Subtask test")
        subtasks = goal_agent.get_sub_tasks(goal.id)
        assert isinstance(subtasks, list)

    def test_default_executor(self):
        """Default executor should produce a string result."""
        task = SubTask(id="def1", goal_id="g1", description="Default execute", order=1)
        result = goal_agent._default_executor(task)
        assert isinstance(result, str)
        assert "Default execute" in result

    def test_thread_safety(self):
        """Concurrent goal operations should not crash."""
        import threading
        errors = []

        def run_goal():
            try:
                g = goal_agent.create_goal("Concurrent test")
                goal_agent.execute_goal(g, task_executor=lambda t: "ok")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run_goal) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestGoalHelpers:
    """Tests for convenience helper functions."""

    def test_create_goal_helper(self):
        """Create goal helper should work."""
        from core.goal_oriented_agent import create_goal
        goal = create_goal("Helper test goal", priority=3)
        assert isinstance(goal, Goal)
        assert goal.description == "Helper test goal"

    def test_execute_goal_helper(self):
        """Execute goal helper should work."""
        from core.goal_oriented_agent import create_goal, execute_goal

        def executor(t):
            return "ok"

        g = create_goal("Execute helper test")
        # Check it returns a GoalResult
        result = goal_agent.execute_goal(g, task_executor=executor)
        assert isinstance(result, GoalResult)
