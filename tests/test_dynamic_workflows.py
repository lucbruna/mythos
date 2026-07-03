"""Tests for dynamic_workflows module."""

import pytest
from core.dynamic_workflows import DynamicWorkflowEngine, WorkflowTask, WorkflowStatus, TaskPriority


@pytest.fixture
def engine():
    return DynamicWorkflowEngine(max_parallel_tasks=10)


class TestDynamicWorkflowEngine:
    def test_create_workflow(self, engine):
        wf = engine.create_workflow("test", "A test workflow")
        assert wf.name == "test"
        assert wf.status == WorkflowStatus.PENDING

    def test_create_with_tasks(self, engine):
        tasks = [
            WorkflowTask(id="t1", name="task1", description="desc1", agent_role="worker"),
            WorkflowTask(id="t2", name="task2", description="desc2", agent_role="worker"),
        ]
        wf = engine.create_workflow("multi-task", "desc", tasks=tasks)
        assert wf.total_tasks == 2

    def test_execute_workflow(self, engine):
        tasks = [
            WorkflowTask(id="t1", name="test", description="desc", agent_role="worker"),
        ]
        wf = engine.create_workflow("exec-test", "desc", tasks=tasks)
        wf = engine.run_workflow(wf.id)
        assert wf.status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED)
        assert wf.progress > 0

    def test_template_creation(self, engine):
        wf = engine.create_from_template("code_review", {"code": "test code"})
        assert wf.name == "Parallel Code Review"
        assert wf.total_tasks >= 3

    def test_cancel_workflow(self, engine):
        wf = engine.create_workflow("cancel-test", "desc")
        assert engine.cancel_workflow(wf.id) == True
        updated = engine.get_workflow(wf.id)
        assert updated.status == WorkflowStatus.CANCELLED

    def test_list_templates(self, engine):
        templates = engine.get_available_templates()
        assert "code_review" in templates
        assert "research" in templates

    def test_stats(self, engine):
        engine.create_workflow("stats-test", "desc")
        stats = engine.get_stats()
        assert stats["total_workflows"] >= 1
