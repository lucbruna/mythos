"""
Unit Tests for Agent System (BaseAgent + AdversarialAgent).

Tests cover:
- BaseAgent initialization and status
- receive_task / execute_task
- think() with and without LLM
- delegate_to, ask_agent, chain_delegation
- Delegation history
- learn_from_result
- AdversarialAgent initialization
- execute_task with different types
- review_code_safety (two-layer)
- get_review_stats, get_status
- _keyword_verdict, _parse_safety_response
"""

import json
import time
import unittest
from unittest.mock import MagicMock, patch


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - Initialization
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentInit(unittest.TestCase):

    def test_initialization(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("TestAgent", "Tester", "An agent for testing")
        self.assertEqual(agent.name, "TestAgent")
        self.assertEqual(agent.role, "Tester")
        self.assertEqual(agent.description, "An agent for testing")
        self.assertFalse(agent.is_busy)
        self.assertEqual(agent.total_tasks, 0)
        self.assertEqual(agent.successful_tasks, 0)
        self.assertEqual(agent.confidence, 0.5)

    def test_default_capabilities(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("A", "B", "C")
        self.assertEqual(agent.capabilities, [])

    def test_skills_dict(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("A", "B", "C")
        agent.add_skill("python", lambda x: x)
        self.assertIn("python", agent.skills)
        self.assertEqual(agent.get_status()["skills"], ["python"])


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - receive_task / execute_task
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentReceiveTask(unittest.TestCase):

    def test_receive_task_calls_execute(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True, "type": task.get("type")}

        agent = TestAgent("Test", "Tester", "Test")
        result = agent.receive_task({"type": "coding", "description": "Write code"})
        self.assertTrue(result["success"])
        self.assertEqual(result["type"], "coding")

    def test_receive_task_increments_counter(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        self.assertEqual(agent.total_tasks, 0)
        agent.receive_task({"type": "general"})
        self.assertEqual(agent.total_tasks, 1)
        agent.receive_task({"type": "general"})
        self.assertEqual(agent.total_tasks, 2)

    def test_receive_task_sets_busy(self):
        from agents.base_agent import BaseAgent

        was_busy = False

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                nonlocal was_busy
                was_busy = self.is_busy
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        agent.receive_task({"type": "general"})
        self.assertTrue(was_busy)
        self.assertFalse(agent.is_busy)

    def test_default_execute_task(self):
        from agents.base_agent import BaseAgent

        agent = BaseAgent("Test", "Tester", "Test without execute_task")
        result = agent.receive_task({"type": "general"})
        self.assertFalse(result["success"])
        self.assertIn("não implementou", result["error"])

    def test_can_handle(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        agent.capabilities = ["coding", "debug"]
        self.assertTrue(agent.can_handle("coding"))
        self.assertTrue(agent.can_handle("debug"))
        self.assertFalse(agent.can_handle("design"))


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - get_status
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentGetStatus(unittest.TestCase):

    def test_status_has_required_fields(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Agent", "Role", "Desc")
        status = agent.get_status()
        required = ["name", "role", "description", "is_busy", "total_tasks",
                     "successful_tasks", "success_rate", "confidence", "capabilities"]
        for field in required:
            self.assertIn(field, status, f"Missing field: {field}")

    def test_status_reflects_tasks(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Agent", "Role", "Desc")
        agent.receive_task({"type": "general"})
        agent.learn_from_result({"type": "general"}, {"success": True})
        status = agent.get_status()
        self.assertEqual(status["total_tasks"], 1)
        self.assertEqual(status["successful_tasks"], 1)

    def test_success_rate_format(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Agent", "Role", "Desc")
        status = agent.get_status()
        self.assertIn("%", status["success_rate"])


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - think()
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentThink(unittest.TestCase):

    def test_think_returns_empty_without_llm(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        from core.llm_intelligence import LLMIntelligence
        fake_intel = LLMIntelligence()
        fake_intel._router = None
        fake_intel._get_router = MagicMock(return_value=None)
        agent._llm_intelligence = fake_intel

        result = agent.think("What should I do?")
        self.assertEqual(result, "")

    def test_think_json_no_llm(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        from core.llm_intelligence import LLMIntelligence
        fake_intel = LLMIntelligence()
        fake_intel._router = None
        fake_intel._get_router = MagicMock(return_value=None)
        agent._llm_intelligence = fake_intel

        result = agent.think_json("Return JSON")
        self.assertIsNone(result)

    def test_think_json_parses_valid(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        mock_llm = MagicMock()
        mock_llm.think.return_value.content = '{"key": "value"}'
        mock_llm.think.return_value.success = True
        agent._llm_intelligence = mock_llm

        result = agent.think_json("Return {'key': 'value'}")
        self.assertEqual(result, {"key": "value"})


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - Delegation
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentDelegation(unittest.TestCase):

    def test_delegate_to_calls_orchestrator(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.return_value = {"success": True, "data": "done"}
        agent.parent_orchestrator = mock_orch

        result = agent.delegate_to("Specialist", {"type": "coding", "description": "Do it"})
        self.assertTrue(result["success"])
        mock_orch.delegate_task.assert_called_once()

    def test_delegate_to_no_orchestrator(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        result = agent.delegate_to("Specialist", {"type": "coding"})
        self.assertFalse(result["success"])
        self.assertIn("Sem orquestrador", result["error"])

    def test_ask_agent_question(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.return_value = {"success": True, "answer": "42"}
        agent.parent_orchestrator = mock_orch

        result = agent.ask_agent("Oracle", "What is 6*7?")
        self.assertEqual(result["answer"], "42")

    def test_delegation_history_tracked(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.return_value = {"success": True}
        agent.parent_orchestrator = mock_orch

        agent.delegate_to("AgentB", {"type": "coding"})
        agent.delegate_to("AgentC", {"type": "creative"})

        history = agent.get_delegation_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["to"], "AgentB")
        self.assertEqual(history[1]["to"], "AgentC")

    def test_delegation_history_empty(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        self.assertEqual(agent.get_delegation_history(), [])

    def test_chain_delegation(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.side_effect = [
            {"success": True, "message": "A done"},
            {"success": True, "message": "B done"},
        ]
        agent.parent_orchestrator = mock_orch

        chain = [
            {"agent": "AgentA", "type": "coding", "description": "Step 1"},
            {"agent": "AgentB", "type": "coding", "description": "Step 2"},
        ]
        results = agent.chain_delegation(chain)
        self.assertEqual(len(results), 2)
        self.assertEqual(mock_orch.delegate_task.call_count, 2)


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - learn_from_result
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentLearn(unittest.TestCase):

    def test_learn_from_success(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        agent.learn_from_result({"type": "coding"}, {"success": True})
        self.assertEqual(agent.successful_tasks, 1)
        self.assertGreater(agent.confidence, 0.5)
        self.assertEqual(len(agent.memory), 1)

    def test_learn_from_failure(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        agent.learn_from_result({"type": "coding"}, {"success": False})
        self.assertEqual(agent.successful_tasks, 0)
        self.assertEqual(len(agent.memory), 0)

    def test_confidence_capped_at_one(self):
        from agents.base_agent import BaseAgent

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        for _ in range(100):
            agent.learn_from_result({"type": "coding"}, {"success": True})
        self.assertLessEqual(agent.confidence, 1.0)


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent - receive_message
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentReceiveMessage(unittest.TestCase):

    def test_ping_response(self):
        from agents.base_agent import BaseAgent
        from core.message_bus import AgentMessage

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        msg = AgentMessage(sender="orchestrator", action="ping", payload={})
        result = agent.receive_message(msg)
        self.assertEqual(result["status"], "alive")
        self.assertEqual(result["agent"], "Test")

    def test_status_response(self):
        from agents.base_agent import BaseAgent
        from core.message_bus import AgentMessage

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        msg = AgentMessage(sender="orchestrator", action="status", payload={})
        result = agent.receive_message(msg)
        self.assertIn("name", result)
        self.assertEqual(result["name"], "Test")

    def test_get_capabilities(self):
        from agents.base_agent import BaseAgent
        from core.message_bus import AgentMessage

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = TestAgent("Test", "Tester", "Test")
        agent.capabilities = ["coding"]
        msg = AgentMessage(sender="orchestrator", action="get_capabilities", payload={})
        result = agent.receive_message(msg)
        self.assertIn("coding", result["capabilities"])

    def test_unknown_action_delegated(self):
        from agents.base_agent import BaseAgent
        from core.message_bus import AgentMessage

        class TestAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True, "action": task.get("type")}

        agent = TestAgent("Test", "Tester", "Test")
        msg = AgentMessage(sender="orchestrator", action="custom_action",
                           payload={"data": "value"})
        result = agent.receive_message(msg)
        self.assertTrue(result["success"])


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - Initialization
# ═══════════════════════════════════════════════════════════════

class TestAdversarialAgentInit(unittest.TestCase):

    def test_initialization(self):
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        self.assertEqual(agent.name, "Adversarial")
        self.assertEqual(agent.role, "Revisor Crítico (Adversarial)")
        self.assertIn("review", agent.capabilities)
        self.assertIn("audit", agent.capabilities)
        self.assertIn("code_safety", agent.capabilities)

    def test_review_history_empty(self):
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        stats = agent.get_review_stats()
        self.assertEqual(stats["total_reviews"], 0)


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - execute_task dispatch
# ═══════════════════════════════════════════════════════════════

class TestAdversarialAgentExecuteTask(unittest.TestCase):

    def setUp(self):
        from core.adversarial_agent import AdversarialAgent
        self.agent = AdversarialAgent()
        self.agent.think = MagicMock(return_value=json.dumps({
            "verdict": "PASS",
            "summary": "No issues found",
            "issues": [],
        }))

    def test_review_task_type(self):
        result = self.agent.execute_task({
            "type": "review",
            "description": "Review code",
            "params": {"target_agent": "Codificador", "result": {"data": "test"}},
        })
        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "PASS")

    def test_quick_check_task_type(self):
        result = self.agent.execute_task({
            "type": "quick_check",
            "description": "Quick check",
            "params": {"target_agent": "Codificador", "result": {"ok": True}},
        })
        self.assertTrue(result["success"])

    def test_code_safety_task_type(self):
        result = self.agent.execute_task({
            "type": "code_safety",
            "params": {"code": "print('hello')", "language": "python"},
        })
        self.assertTrue(result["success"])
        self.assertIn("safe", result)

    def test_unknown_task_type_falls_back_to_review(self):
        result = self.agent.execute_task({
            "type": "unknown_type",
            "params": {"target_agent": "Codificador", "result": {}},
        })
        self.assertTrue(result["success"])


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - _keyword_verdict
# ═══════════════════════════════════════════════════════════════

class TestAdversarialKeywordVerdict(unittest.TestCase):

    def setUp(self):
        from core.adversarial_agent import AdversarialAgent
        self.agent = AdversarialAgent()

    def test_fail_keywords_dominate(self):
        result = self.agent._keyword_verdict("There is a BUG and SECURITY issue")
        self.assertEqual(result, "FAIL")

    def test_pass_keywords_dominate(self):
        result = self.agent._keyword_verdict("Everything looks good, no issues found")
        self.assertEqual(result, "PASS")

    def test_equal_scores_default_fail(self):
        result = self.agent._keyword_verdict("bug issue looks good all good")
        # bug(1) + issue(1) = 2 fail; looks good(1) + all good(1) = 2 pass -> tied -> FAIL
        self.assertEqual(result, "FAIL")

    def test_no_keywords_default_fail(self):
        result = self.agent._keyword_verdict("This is a neutral statement about code")
        self.assertEqual(result, "FAIL")

    def test_portuguese_fail_keywords(self):
        result = self.agent._keyword_verdict("Encontrei um problema e uma falha grave")
        self.assertEqual(result, "FAIL")


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - _parse_safety_response
# ═══════════════════════════════════════════════════════════════

class TestAdversarialParseSafety(unittest.TestCase):

    def setUp(self):
        from core.adversarial_agent import AdversarialAgent
        self.agent = AdversarialAgent()

    def test_empty_response_default_unsafe(self):
        result = self.agent._parse_safety_response("")
        self.assertFalse(result["safe"])
        self.assertIn("No response", result["reason"])

    def test_valid_json_safe(self):
        result = self.agent._parse_safety_response(
            '{"safe": true, "reason": "Clean code", "confidence": 0.9, "issues": []}'
        )
        self.assertTrue(result["safe"])
        self.assertEqual(result["confidence"], 0.9)

    def test_valid_json_unsafe(self):
        result = self.agent._parse_safety_response(
            '{"safe": false, "reason": "Suspicious pattern", "confidence": 0.8, "issues": []}'
        )
        self.assertFalse(result["safe"])

    def test_markdown_json(self):
        result = self.agent._parse_safety_response(
            'Here is my review:\n```json\n{"safe": true, "reason": "ok", "confidence": 0.7, "issues": []}\n```'
        )
        self.assertTrue(result["safe"])

    def test_error_indicators_default_unsafe(self):
        result = self.agent._parse_safety_response(
            "error: unavailable not configured api key"
        )
        self.assertFalse(result["safe"])
        self.assertIn("LLM unavailable", result["reason"])

    def test_keyword_unsafe_dominates(self):
        result = self.agent._parse_safety_response(
            "This code has a dangerous vulnerability and injection risk"
        )
        self.assertFalse(result["safe"])

    def test_keyword_safe_requires_strong_evidence(self):
        result = self.agent._parse_safety_response(
            "Code is safe and secure. No issues. Clean code."
        )
        self.assertTrue(result["safe"])

    def test_keyword_mixed_default_unsafe(self):
        result = self.agent._parse_safety_response(
            "Code is safe but has a vulnerability risk"
        )
        self.assertFalse(result["safe"])


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - review_code_safety
# ═══════════════════════════════════════════════════════════════

class TestAdversarialReviewCodeSafety(unittest.TestCase):

    def test_benign_code_passes(self):
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        result = agent.review_code_safety("print('Hello, world!')", "python")
        self.assertTrue(result["safe"])
        self.assertIn("passed", result["summary"])

    def test_malicious_format_c_blocked_by_static(self):
        """format C: should be blocked by static safety classifier."""
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        result = agent.review_code_safety("format C:", "shell")
        self.assertFalse(result["safe"])
        self.assertIn("static", result["summary"].lower())
        static = result.get("static_result", {})
        self.assertTrue(static.get("blocked", False))

    def test_review_adds_to_history(self):
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        agent.review_code_safety("print('test')", "python")
        stats = agent.get_review_stats()
        self.assertGreaterEqual(stats["total_reviews"], 1)

    def test_suspicious_code_handled_by_adversarial_layer(self):
        """Medium-severity suspicious code triggers adversarial review without being blocked by static."""
        from core.adversarial_agent import AdversarialAgent

        class MockAdversarial(AdversarialAgent):
            def think(self, prompt, **kwargs):
                return json.dumps({
                    "safe": True,
                    "reason": "False positive - benign pattern",
                    "confidence": 0.9,
                    "issues": [],
                })

        agent = MockAdversarial()
        # Code classified as suspicious (medium) by static classifier, not blocked
        result = agent.review_code_safety(
            "while True:\n    pass",
            "python"
        )
        # Static says suspicious but NOT blocked (medium). Adversarial says safe.
        self.assertTrue(result["safe"])

    def test_review_stats_tracking(self):
        from core.adversarial_agent import AdversarialAgent
        agent = AdversarialAgent()
        agent.review_code_safety("print('1')", "python")
        agent.review_code_safety("print('2')", "python")
        stats = agent.get_review_stats()
        self.assertGreaterEqual(stats["total_reviews"], 2)


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - get_review_stats / get_status
# ═══════════════════════════════════════════════════════════════

class TestAdversarialAgentStats(unittest.TestCase):

    def setUp(self):
        from core.adversarial_agent import AdversarialAgent
        self.agent = AdversarialAgent()

    def test_empty_stats(self):
        stats = self.agent.get_review_stats()
        self.assertEqual(stats["total_reviews"], 0)

    def test_status_has_review_stats(self):
        self.agent.think = MagicMock(return_value=json.dumps({
            "verdict": "PASS", "summary": "ok", "issues": []
        }))
        self.agent.review_result("TestAgent", "Test task", {"data": "test"})
        status = self.agent.get_status()
        self.assertIn("review_stats", status)
        self.assertGreaterEqual(status["review_stats"]["total_reviews"], 1)

    def test_status_has_base_fields(self):
        self.agent.think = MagicMock(return_value=json.dumps({
            "verdict": "PASS", "summary": "ok", "issues": []
        }))
        self.agent.review_result("Agent", "Task", {})
        status = self.agent.get_status()
        self.assertIn("name", status)
        self.assertIn("role", status)
        self.assertIn("capabilities", status)


# ═══════════════════════════════════════════════════════════════
# TEST: AdversarialAgent - audit mode
# ═══════════════════════════════════════════════════════════════

class TestAdversarialAudit(unittest.TestCase):

    def test_deep_audit_combines_three_passes(self):
        from core.adversarial_agent import AdversarialAgent

        class MockAdversarial(AdversarialAgent):
            def think(self, prompt, **kwargs):
                return json.dumps({
                    "verdict": "PASS",
                    "summary": "All good",
                    "issues": [],
                })
            def _perform_review(self, task):
                return {"success": True, "passed": True, "issues_found": 0, "report": {}}

        agent = MockAdversarial()
        result = agent.execute_task({
            "type": "audit",
            "params": {"target_agent": "Codificador", "result": {"data": "test"}},
        })
        self.assertTrue(result["success"])
        self.assertIn("audit_passes", result)
        self.assertIn("security", result["audit_passes"])
        self.assertIn("performance", result["audit_passes"])
        self.assertIn("correctness", result["audit_passes"])


if __name__ == "__main__":
    unittest.main()
