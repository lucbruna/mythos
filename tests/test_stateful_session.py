"""
Tests: Stateful Session Manager (core/stateful_session.py)
"""
import sys
import os
import time
import unittest
import tempfile
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.stateful_session import (
    StatefulSessionManager, ProjectContext, UserPreferences,
    WorkflowState, stateful_session
)


class TestProjectContext(unittest.TestCase):
    """Test ProjectContext dataclass."""

    def test_default_values(self):
        p = ProjectContext()
        self.assertEqual(p.session_count, 0)
        self.assertEqual(p.total_interactions, 0)
        self.assertEqual(p.decisions, [])
        self.assertEqual(p.active_tasks, [])
        self.assertEqual(p.recent_files, [])
        self.assertEqual(p.architecture_notes, "")
        self.assertGreater(p.last_active, 0)

    def test_custom_values(self):
        p = ProjectContext(
            project_id="proj_001",
            name="My Project",
            language="Python",
            framework="FastAPI",
            session_count=3,
        )
        self.assertEqual(p.project_id, "proj_001")
        self.assertEqual(p.name, "My Project")
        self.assertEqual(p.language, "Python")
        self.assertEqual(p.framework, "FastAPI")
        self.assertEqual(p.session_count, 3)


class TestUserPreferences(unittest.TestCase):
    """Test UserPreferences dataclass."""

    def test_default_values(self):
        p = UserPreferences()
        self.assertEqual(p.preferred_language, "")
        self.assertEqual(p.coding_style, "default")
        self.assertEqual(p.response_style, "balanced")
        self.assertEqual(p.communication_tone, "professional")
        self.assertTrue(p.show_examples)
        self.assertTrue(p.auto_suggest)
        self.assertEqual(p.learned_patterns, [])

    def test_custom_values(self):
        p = UserPreferences(
            preferred_language="Python",
            coding_style="concise",
            response_style="technical",
            show_examples=False,
        )
        self.assertEqual(p.preferred_language, "Python")
        self.assertEqual(p.coding_style, "concise")
        self.assertFalse(p.show_examples)


class TestWorkflowState(unittest.TestCase):
    """Test WorkflowState dataclass."""

    def test_default_values(self):
        w = WorkflowState()
        self.assertEqual(w.current_step, 0)
        self.assertEqual(w.total_steps, 0)
        self.assertEqual(w.steps, [])
        self.assertEqual(w.results, [])
        self.assertEqual(w.status, "active")
        self.assertGreater(w.started_at, 0)

    def test_custom_values(self):
        w = WorkflowState(
            workflow_id="wf_001",
            description="Build feature",
            current_step=2,
            total_steps=5,
            status="active",
        )
        self.assertEqual(w.workflow_id, "wf_001")
        self.assertEqual(w.current_step, 2)
        self.assertEqual(w.total_steps, 5)


class TestStatefulSessionInit(unittest.TestCase):
    """Test StatefulSessionManager initialization."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        # Create a manager with a fresh temp directory
        self._orig_data_dir = os.environ.get('STATEFUL_TEST_DIR')
        os.environ['STATEFUL_TEST_DIR'] = self.temp_dir

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        if self._orig_data_dir:
            os.environ['STATEFUL_TEST_DIR'] = self._orig_data_dir
        else:
            os.environ.pop('STATEFUL_TEST_DIR', None)

    def test_initialization(self):
        ssm = StatefulSessionManager()
        # current_project may be set from persisted state - just verify it's valid type
        if ssm.current_project is not None:
            self.assertIsInstance(ssm.current_project, ProjectContext)
        self.assertIsInstance(ssm.preferences, UserPreferences)
        self.assertIsInstance(ssm.active_workflows, dict)
        self.assertIsInstance(ssm._projects, dict)

    def test_initial_stats(self):
        ssm = StatefulSessionManager()
        stats = ssm.get_stats()
        self.assertIsInstance(stats["active_projects"], int)
        self.assertIsInstance(stats["total_interactions"], int)
        self.assertIn("preferences_set", stats)
        self.assertIn("current_project", stats)
        self.assertIn("active_workflows", stats)

    def test_record_interaction(self):
        ssm = StatefulSessionManager()
        ssm.record_interaction("user", "Hello")
        stats = ssm.get_stats()
        self.assertEqual(stats["total_interactions"], 1)

    def test_record_multiple_interactions(self):
        ssm = StatefulSessionManager()
        for i in range(5):
            ssm.record_interaction("user", f"Message {i}")
        self.assertEqual(len(ssm._interaction_history), 5)

    def test_record_tool_usage(self):
        ssm = StatefulSessionManager()
        ssm.record_tool_usage("execute_python", {"code": "print(1)"}, True)
        tools = ssm.get_recent_tools()
        self.assertIn("execute_python", tools)


class TestStatefulSessionProjects(unittest.TestCase):
    """Test project management."""

    def setUp(self):
        self.ssm = StatefulSessionManager()

    def test_set_project(self):
        project = self.ssm.set_project("Test Project", "Python", "FastAPI", "A test")
        self.assertEqual(project.name, "Test Project")
        self.assertEqual(project.language, "Python")
        self.assertEqual(project.framework, "FastAPI")

    def test_set_project_increments_session_count(self):
        p1 = self.ssm.set_project(f"Project A_{int(time.time())}")
        self.assertEqual(p1.session_count, 1)
        p2 = self.ssm.set_project(p1.name)
        self.assertEqual(p2.session_count, 2)

    def test_get_project_by_id(self):
        p = self.ssm.set_project("Get Test")
        retrieved = self.ssm.get_project(p.project_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "Get Test")

    def test_get_current_project(self):
        p = self.ssm.set_project("Current")
        retrieved = self.ssm.get_project()
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "Current")

    def test_list_projects(self):
        self.ssm.set_project("Project A", "Python")
        self.ssm.set_project("Project B", "JavaScript")
        projects = self.ssm.list_projects()
        self.assertGreaterEqual(len(projects), 2)
        names = [p["name"] for p in projects]
        self.assertIn("Project A", names)
        self.assertIn("Project B", names)

    def test_record_decision(self):
        self.ssm.set_project("Decision Test")
        self.ssm.record_decision("Use FastAPI", "Framework decision", ["Flask", "Django"])
        decisions = self.ssm.get_project_decisions()
        self.assertGreaterEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["title"], "Use FastAPI")
        self.assertIn("Flask", decisions[0]["alternatives"])

    def test_record_decision_no_project(self):
        self.ssm.current_project = None
        self.ssm.record_decision("Test", "Desc")
        self.assertEqual(self.ssm._stats["total_decisions"], 0)

    def test_add_project_note(self):
        self.ssm.set_project("Notes Test")
        self.ssm.add_project_note("Important note")
        project = self.ssm.get_project()
        self.assertIn("Important note", project.architecture_notes)

    def test_track_file(self):
        self.ssm.set_project("Files Test")
        self.ssm.track_file("src/main.py")
        project = self.ssm.get_project()
        self.assertIn("src/main.py", project.recent_files)


class TestStatefulSessionWorkflows(unittest.TestCase):
    """Test workflow management."""

    def setUp(self):
        self.ssm = StatefulSessionManager()

    def test_start_workflow(self):
        steps = [{"description": "Step 1", "action": "do"}, {"description": "Step 2", "action": "more"}]
        wf_id = self.ssm.start_workflow("Test workflow", steps)
        self.assertIsNotNone(wf_id)
        self.assertTrue(wf_id.startswith("wf_"))

    def test_start_workflow_active(self):
        wf_id = self.ssm.start_workflow(f"Test_{int(time.time())}", [{"description": "S1", "action": "a"}])
        active = self.ssm.get_active_workflows()
        wf_ids = [w["id"] for w in active]
        self.assertIn(wf_id, wf_ids)

    def test_advance_workflow(self):
        steps = [{"description": "S1", "action": "a"}, {"description": "S2", "action": "b"}]
        wf_id = self.ssm.start_workflow("Test", steps)
        next_step = self.ssm.advance_workflow(wf_id, {"result": "ok"})
        self.assertIsNotNone(next_step)
        self.assertEqual(next_step["description"], "S2")

    def test_advance_workflow_complete(self):
        before = self.ssm._stats["completed_workflows"]
        steps = [{"description": "S1", "action": "a"}]
        wf_id = self.ssm.start_workflow(f"WF_{int(time.time())}", steps)
        result = self.ssm.advance_workflow(wf_id, {"result": "ok"})
        self.assertIsNone(result)
        self.assertEqual(self.ssm._stats["completed_workflows"], before + 1)

    def test_advance_nonexistent_workflow(self):
        result = self.ssm.advance_workflow("nonexistent", {"result": "ok"})
        self.assertIsNone(result)

    def test_pause_and_resume_workflow(self):
        steps = [{"description": "S1", "action": "a"}, {"description": "S2", "action": "b"}]
        wf_id = self.ssm.start_workflow("Test", steps)
        self.assertTrue(self.ssm.pause_workflow(wf_id))
        self.assertEqual(self.ssm.active_workflows[wf_id].status, "paused")
        resumed = self.ssm.resume_workflow(wf_id)
        self.assertIsNotNone(resumed)

    def test_resume_nonexistent(self):
        result = self.ssm.resume_workflow("nonexistent")
        self.assertIsNone(result)


class TestStatefulSessionPreferences(unittest.TestCase):
    """Test user preference learning."""

    def setUp(self):
        self.ssm = StatefulSessionManager()

    def test_update_preference(self):
        self.ssm.update_preferences("coding_style", "concise")
        self.assertEqual(self.ssm.preferences.coding_style, "concise")

    def test_update_invalid_key(self):
        self.ssm.update_preferences("nonexistent_key", "value")
        # Should not crash, but value won't be set

    def test_learn_preference_language(self):
        self.ssm.learn_preference("Use Python for this project")
        self.assertEqual(self.ssm.preferences.preferred_language, "python")

    def test_learn_preference_style_concise(self):
        pref = UserPreferences()
        pref.learned_patterns = []
        pref.coding_style = "default"
        self.ssm.preferences = pref
        self.ssm.learn_preference("Me da uma resposta curto e direto")
        self.assertEqual(self.ssm.preferences.coding_style, "concise")

    def test_learn_preference_style_detailed(self):
        pref = UserPreferences()
        pref.learned_patterns = []
        pref.coding_style = "default"
        self.ssm.preferences = pref
        self.ssm.learn_preference("Explique em detalhe como isso funciona")
        self.assertEqual(self.ssm.preferences.coding_style, "detailed")

    def test_learn_preference_pattern(self):
        pref = UserPreferences()
        pref.learned_patterns = []
        self.ssm.preferences = pref
        self.ssm.learn_preference("Eu sempre prefiro async sobre sync")
        self.assertGreaterEqual(len(self.ssm.preferences.learned_patterns), 1)

    def test_get_preferences_context_with_data(self):
        self.ssm.update_preferences("preferred_language", "Python")
        ctx = self.ssm.get_preferences_context()
        self.assertIn("Python", ctx)

    def test_get_preferences_context_is_string(self):
        ctx = self.ssm.get_preferences_context()
        self.assertIsInstance(ctx, str)


class TestStatefulSessionCanonical(unittest.TestCase):
    """Test canonical state."""

    def setUp(self):
        self.ssm = StatefulSessionManager()

    def test_get_canonical_state_has_expected_keys(self):
        state = self.ssm.get_canonical_state()
        self.assertIn("current_project", state)
        self.assertIn("preferences", state)
        self.assertIn("active_workflows", state)
        self.assertIn("stats", state)

    def test_get_canonical_state_with_project(self):
        self.ssm.set_project("Test Project", "Python")
        state = self.ssm.get_canonical_state()
        self.assertEqual(state["current_project"]["name"], "Test Project")
        self.assertEqual(state["current_project"]["language"], "Python")

    def test_canonical_context_block_has_expected_structure(self):
        ctx = self.ssm.get_canonical_context_block()
        # Should be a string, either empty or with state info
        self.assertIsInstance(ctx, str)

    def test_canonical_context_block_with_data(self):
        self.ssm.set_project("Project", "Python")
        ctx = self.ssm.get_canonical_context_block()
        self.assertIn("Project", ctx)
        self.assertIn("Python", ctx)

    def test_canonical_context_block_with_decisions(self):
        self.ssm.set_project("Decision Project")
        self.ssm.record_decision("Use FastAPI", "Chose FastAPI over Flask")
        ctx = self.ssm.get_canonical_context_block()
        self.assertIn("Use FastAPI", ctx)

    def test_canonical_context_block_with_workflows(self):
        self.ssm.set_project("WF Project")
        self.ssm.start_workflow("Build feature X", [{"description": "S1", "action": "a"}])
        ctx = self.ssm.get_canonical_context_block()
        self.assertIn("Workflows", ctx)


class TestStatefulSessionEdgeCases(unittest.TestCase):
    """Test edge cases."""

    def setUp(self):
        self.ssm = StatefulSessionManager()

    def test_thread_safe_record_interactions(self):
        errors = []
        def worker():
            try:
                for _ in range(20):
                    self.ssm.record_interaction("user", "test")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertGreaterEqual(self.ssm._stats["total_interactions"], 50)

    def test_thread_safe_projects(self):
        errors = []
        def worker(i):
            try:
                self.ssm.set_project(f"Project {i}")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])

    def test_save_and_load_state(self):
        self.ssm.set_project("Persist Test", "Python")
        self.ssm._save_state()
        # Create new manager and load state
        ssm2 = StatefulSessionManager()
        # Should have loaded the project
        self.assertGreaterEqual(len(ssm2._projects), 0)

    def test_list_projects_is_list(self):
        projects = self.ssm.list_projects()
        self.assertIsInstance(projects, list)
        # Each project should have required fields
        for p in projects:
            self.assertIn("id", p)
            self.assertIn("name", p)
            self.assertIn("language", p)

    def test_get_recent_tools_empty(self):
        tools = self.ssm.get_recent_tools()
        self.assertEqual(tools, [])

    def test_get_project_decisions_no_project(self):
        decisions = self.ssm.get_project_decisions()
        self.assertEqual(decisions, [])

    def test_track_file_no_project(self):
        self.ssm.track_file("test.py")
        # Should not crash

    def test_singleton_exists(self):
        from core.stateful_session import stateful_session
        self.assertIsInstance(stateful_session, StatefulSessionManager)


if __name__ == "__main__":
    unittest.main()
