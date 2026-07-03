"""
Unit Tests for LLM Intelligence Layer and Collaborative Pipeline.

Tests cover:
- Task type detection
- LLM thinking with mocked backends
- Delegation planning (LLM-powered + fallback)
- Result synthesis
- Pipeline creation and execution
- Agent delegation chains
- End-to-end orchestrator→agent flow
"""

import json
import time
import threading
import unittest
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Dict, Any, List


# ─── Mock Helpers ─────────────────────────────────────────────

class MockRouter:
    """Mock LLM Router for testing without real API calls."""

    def __init__(self):
        self.available_backends = {
            "groq": True,
            "google": True,
            "deepseek": True,
            "openai": True,
            "anthropic": True,
            "local": True,
        }
        self.backends = {}
        self._call_count = 0
        self._last_messages = None
        self._mock_response = "Mock LLM response"

    def chat(self, messages, backend=None, task_type="general",
             max_tokens=None, temperature=None):
        self._call_count += 1
        self._last_messages = messages
        return self._mock_response

    def get_best_backend(self, task_type="general", max_cost=None, agent_role=None):
        return "groq"


class MockAgent:
    """Mock agent for pipeline testing."""

    def __init__(self, name, result=None):
        self.name = name
        self.capabilities = ["general", "coding", "creative"]
        self.total_tasks = 0
        self.successful_tasks = 0
        self.is_busy = False
        self._result = result or {"success": True, "message": f"{name} concluído"}
        self.parent_orchestrator = None

    def receive_task(self, task):
        self.total_tasks += 1
        self.is_busy = True
        result = self._result.copy()
        result["task_received"] = task.get("description", "")
        self.is_busy = False
        return result

    def get_status(self):
        return {
            "name": self.name,
            "total_tasks": self.total_tasks,
            "successful_tasks": self.successful_tasks,
            "is_busy": self.is_busy,
        }

    def learn_from_result(self, task, result):
        if result.get("success"):
            self.successful_tasks += 1


class FailingAgent(MockAgent):
    """Agent that always fails."""

    def receive_task(self, task):
        self.total_tasks += 1
        return {"success": False, "error": "Simulated failure"}


# ═══════════════════════════════════════════════════════════════
# TEST: detect_task_type
# ═══════════════════════════════════════════════════════════════

class TestDetectTaskType(unittest.TestCase):
    """Test the keyword-based task type detection."""

    def test_coding_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Escreva um código Python"), "coding")
        self.assertEqual(detect_task_type("Create a REST API endpoint"), "coding")
        self.assertEqual(detect_task_type("Implemente uma função de debug"), "coding")

    def test_creative_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Crie um desenho colorido"), "creative")
        self.assertEqual(detect_task_type("Design a banner for the website"), "creative")

    def test_research_detection(self):
        from core.llm_intelligence import detect_task_type
        # Use keywords that clearly match 'research' without matching 'creative'
        self.assertEqual(detect_task_type("Pesquisar e buscar informações na internet"), "research")
        self.assertEqual(detect_task_type("Search the internet for news"), "research")

    def test_planning_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Planejar um roadmap de 6 meses"), "planning")
        self.assertEqual(detect_task_type("Create a school curriculum plan"), "planning")

    def test_analysis_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Analisar a segurança do código"), "analysis")
        self.assertEqual(detect_task_type("Review performance metrics"), "analysis")

    def test_evolution_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Evoluir o sistema de aprendizado"), "evolution")
        self.assertEqual(detect_task_type("Improve the self-learning module"), "evolution")

    def test_cloning_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Clonar este site completo"), "cloning")
        self.assertEqual(detect_task_type("Download and extract media files"), "cloning")

    def test_project_management_detection(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Gerenciar o projeto da equipe"), "project_management")
        self.assertEqual(detect_task_type("Coordinate tasks across team"), "project_management")

    def test_general_fallback(self):
        from core.llm_intelligence import detect_task_type
        self.assertEqual(detect_task_type("Olá, tudo bem?"), "general")
        self.assertEqual(detect_task_type(""), "general")

    def test_multi_keyword_returns_highest_score(self):
        from core.llm_intelligence import detect_task_type
        # "criar código" has both creative and coding keywords
        result = detect_task_type("criar código python")
        self.assertIn(result, ["coding", "creative"])


# ═══════════════════════════════════════════════════════════════
# TEST: LLMResponse dataclass
# ═══════════════════════════════════════════════════════════════

class TestLLMResponse(unittest.TestCase):

    def test_successful_response(self):
        from core.llm_intelligence import LLMResponse
        resp = LLMResponse(content="Hello", backend="groq", model="llama-3.3", success=True)
        self.assertTrue(resp.success)
        self.assertEqual(resp.content, "Hello")
        self.assertEqual(resp.backend, "groq")
        self.assertEqual(resp.error, "")

    def test_failed_response(self):
        from core.llm_intelligence import LLMResponse
        resp = LLMResponse(content="", backend="openai", model="", success=False, error="timeout")
        self.assertFalse(resp.success)
        self.assertEqual(resp.error, "timeout")


# ═══════════════════════════════════════════════════════════════
# TEST: LLMIntelligence.think()
# ═══════════════════════════════════════════════════════════════

class TestLLMIntelligenceThink(unittest.TestCase):
    """Test the core think() method with mocked router."""

    def setUp(self):
        from core.llm_intelligence import LLMIntelligence
        self.intelligence = LLMIntelligence()
        self.mock_router = MockRouter()
        self.intelligence._router = self.mock_router

    def test_think_returns_content(self):
        self.mock_router._mock_response = "def hello(): return 'world'"
        result = self.intelligence.think(
            agent_name="Codificador",
            prompt="Write a hello function",
            task_type="coding",
        )
        self.assertTrue(result.success)
        self.assertEqual(result.content, "def hello(): return 'world'")

    def test_think_uses_correct_backend_for_role(self):
        self.intelligence.think(agent_name="Codificador", prompt="test")
        # Codificador's primary is deepseek
        self.assertEqual(self.mock_router._last_messages[0]["role"], "system")
        self.assertIn("software engineer", self.mock_router._last_messages[0]["content"].lower())

    def test_think_includes_context(self):
        self.intelligence.think(
            agent_name="Analisador",
            prompt="Analyze this",
            context="File: main.py, 500 lines",
        )
        system_msg = self.mock_router._last_messages[0]["content"]
        self.assertIn("File: main.py, 500 lines", system_msg)

    def test_think_fallback_when_no_router(self):
        from core.llm_intelligence import LLMIntelligence
        intel = LLMIntelligence()
        intel._router = None
        # Mock _get_router to return None
        intel._get_router = MagicMock(return_value=None)
        result = intel.think(agent_name="Codificador", prompt="test")
        self.assertFalse(result.success)
        self.assertIn("not available", result.error)

    def test_think_increments_stats(self):
        self.intelligence.think(agent_name="Codificador", prompt="test1")
        self.intelligence.think(agent_name="Criador", prompt="test2")
        stats = self.intelligence.get_stats()
        self.assertEqual(stats["total_calls"], 2)
        self.assertEqual(stats["by_agent"]["Codificador"], 1)
        self.assertEqual(stats["by_agent"]["Criador"], 1)

    def test_think_records_error_stats(self):
        self.mock_router.chat = MagicMock(side_effect=RuntimeError("API down"))
        result = self.intelligence.think(agent_name="Codificador", prompt="test")
        self.assertFalse(result.success)
        self.assertEqual(self.intelligence.get_stats()["errors"], 1)

    def test_think_creates_role_specific_messages(self):
        self.intelligence.think(
            agent_name="Planejador",
            prompt="Plan a project",
            context="Budget: $10k",
        )
        system_msg = self.mock_router._last_messages[0]["content"]
        self.assertIn("strategic planning", system_msg.lower())

    def test_think_uses_temperature_from_role_config(self):
        self.mock_router.chat = MagicMock(return_value="ok")
        self.intelligence.think(agent_name="Codificador", prompt="test")
        call_kwargs = self.mock_router.chat.call_args
        # Codificador temperature is 0.3
        self.assertEqual(call_kwargs[1]["temperature"], 0.3)

    def test_think_allows_temperature_override(self):
        self.mock_router.chat = MagicMock(return_value="ok")
        self.intelligence.think(agent_name="Codificador", prompt="test", temperature=0.9)
        call_kwargs = self.mock_router.chat.call_args
        self.assertEqual(call_kwargs[1]["temperature"], 0.9)


# ═══════════════════════════════════════════════════════════════
# TEST: plan_delegation()
# ═══════════════════════════════════════════════════════════════

class TestPlanDelegation(unittest.TestCase):

    def setUp(self):
        from core.llm_intelligence import LLMIntelligence
        self.intelligence = LLMIntelligence()
        self.mock_router = MockRouter()
        self.intelligence._router = self.mock_router

    def test_plan_delegation_with_valid_llm_json(self):
        plan_data = {
            "analysis": "Need coding and research",
            "complexity": 0.7,
            "steps": [
                {"agent": "WebScraper", "task_type": "research", "description": "Research topic"},
                {"agent": "Codificador", "task_type": "coding", "description": "Write code"},
            ],
            "synthesis_instructions": "Combine research and code",
        }
        self.mock_router._mock_response = json.dumps(plan_data)
        result = self.intelligence.plan_delegation(
            orchestrator_name="Orquestrador",
            task_description="Research and build a feature",
            available_agents=["Codificador", "WebScraper", "Criador"],
            agent_capabilities={"Codificador": ["coding"], "WebScraper": ["research"]},
        )
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual(result["steps"][0]["agent"], "WebScraper")
        self.assertEqual(result["steps"][1]["agent"], "Codificador")

    def test_plan_delegation_with_markdown_json(self):
        plan_data = {"analysis": "Simple task", "complexity": 0.3, "steps": [
            {"agent": "Codificador", "task_type": "coding", "description": "Code it"}
        ]}
        self.mock_router._mock_response = f"Here's the plan:\n```json\n{json.dumps(plan_data)}\n```\nDone!"
        result = self.intelligence.plan_delegation(
            orchestrator_name="Orquestrador",
            task_description="Write a script",
            available_agents=["Codificador"],
            agent_capabilities={"Codificador": ["coding"]},
        )
        self.assertEqual(result["steps"][0]["agent"], "Codificador")

    def test_plan_delegation_fallback_on_invalid_json(self):
        self.mock_router._mock_response = "I can't return JSON right now, sorry."
        result = self.intelligence.plan_delegation(
            orchestrator_name="Orquestrador",
            task_description="Pesquisar sobre Python e criar código",
            available_agents=["Codificador", "WebScraper"],
            agent_capabilities={"Codificador": ["coding"], "WebScraper": ["research"]},
        )
        # Should fall back to keyword-based
        self.assertIn("steps", result)
        self.assertTrue(len(result["steps"]) > 0)

    def test_plan_delegation_fallback_on_llm_failure(self):
        self.mock_router.chat = MagicMock(side_effect=RuntimeError("API error"))
        result = self.intelligence.plan_delegation(
            orchestrator_name="Orquestrador",
            task_description="Criar um site completo",
            available_agents=["Codificador", "Criador"],
            agent_capabilities={},
        )
        self.assertIn("steps", result)


# ═══════════════════════════════════════════════════════════════
# TEST: _fallback_delegation()
# ═══════════════════════════════════════════════════════════════

class TestFallbackDelegation(unittest.TestCase):

    def setUp(self):
        from core.llm_intelligence import LLMIntelligence
        self.intelligence = LLMIntelligence()
        self.intelligence._router = None

    def test_fallback_coding_task(self):
        result = self.intelligence._fallback_delegation(
            "Escreva um script Python", ["Codificador", "Criador"]
        )
        self.assertEqual(result["steps"][0]["agent"], "Codificador")
        self.assertEqual(result["steps"][0]["task_type"], "coding")

    def test_fallback_creative_task(self):
        result = self.intelligence._fallback_delegation(
            "Crie um desenho artístico", ["Codificador", "Criador"]
        )
        self.assertEqual(result["steps"][0]["agent"], "Criador")

    def test_fallback_research_task(self):
        result = self.intelligence._fallback_delegation(
            "Pesquisar sobre machine learning", ["WebScraper", "Codificador"]
        )
        self.assertEqual(result["steps"][0]["agent"], "WebScraper")

    def test_fallback_uses_first_agent_when_preferred_unavailable(self):
        result = self.intelligence._fallback_delegation(
            "Escreva código", ["Criador", "MediaAgent"]
        )
        # Codificador not in available, should pick first available
        self.assertEqual(result["steps"][0]["agent"], "Criador")

    def test_fallback_empty_agents(self):
        result = self.intelligence._fallback_delegation("Any task", [])
        # Should handle empty list gracefully
        self.assertIn("steps", result)

    def test_fallback_general_task(self):
        result = self.intelligence._fallback_delegation(
            "Olá, tudo bem?", ["Codificador", "Criador"]
        )
        # General tasks default to Codificador
        self.assertEqual(result["steps"][0]["agent"], "Codificador")

    def test_fallback_has_required_fields(self):
        result = self.intelligence._fallback_delegation("test", ["Codificador"])
        self.assertIn("analysis", result)
        self.assertIn("complexity", result)
        self.assertIn("steps", result)
        self.assertIn("synthesis_instructions", result)
        self.assertEqual(result["complexity"], 0.5)


# ═══════════════════════════════════════════════════════════════
# TEST: synthesize_results()
# ═══════════════════════════════════════════════════════════════

class TestSynthesizeResults(unittest.TestCase):

    def setUp(self):
        from core.llm_intelligence import LLMIntelligence
        self.intelligence = LLMIntelligence()
        self.mock_router = MockRouter()
        self.intelligence._router = self.mock_router

    def test_synthesize_with_llm(self):
        self.mock_router._mock_response = "Todos os agentes concluíram com sucesso!"
        result = self.intelligence.synthesize_results(
            agent_name="Orquestrador",
            original_task="Build a website",
            agent_results=[
                {"agent": "WebScraper", "success": True, "result": {"message": "Research done"}},
                {"agent": "Codificador", "success": True, "result": {"message": "Code written"}},
            ],
        )
        self.assertEqual(result, "Todos os agentes concluíram com sucesso!")

    def test_synthesize_fallback_without_llm(self):
        self.mock_router.chat = MagicMock(side_effect=RuntimeError("No LLM"))
        result = self.intelligence.synthesize_results(
            agent_name="Orquestrador",
            original_task="Build something",
            agent_results=[
                {"agent": "Codificador", "success": True, "result": {"message": "Done!"}},
                {"agent": "Criador", "success": False, "result": {}},
            ],
        )
        # Should extract message from successful results
        self.assertIn("Done!", result)

    def test_synthesize_all_failed(self):
        self.mock_router.chat = MagicMock(side_effect=RuntimeError("No LLM"))
        result = self.intelligence.synthesize_results(
            agent_name="Orquestrador",
            original_task="Task",
            agent_results=[
                {"agent": "A", "success": False, "result": {}},
            ],
        )
        self.assertIn("Resultados processados", result)

    def test_synthesize_empty_results(self):
        self.mock_router.chat = MagicMock(side_effect=RuntimeError("No LLM"))
        result = self.intelligence.synthesize_results(
            agent_name="Orquestrador",
            original_task="Task",
            agent_results=[],
        )
        self.assertIn("Resultados processados", result)


# ═══════════════════════════════════════════════════════════════
# TEST: Agent LLM Roles Configuration
# ═══════════════════════════════════════════════════════════════

class TestAgentLLMRoles(unittest.TestCase):

    def test_all_roles_have_required_fields(self):
        from core.llm_intelligence import AGENT_LLM_ROLES
        required = ["primary", "fallback", "task_types", "temperature", "max_tokens", "system_prefix"]
        for agent_name, config in AGENT_LLM_ROLES.items():
            for field in required:
                self.assertIn(field, config, f"{agent_name} missing {field}")

    def test_all_roles_have_valid_temperatures(self):
        from core.llm_intelligence import AGENT_LLM_ROLES
        for agent_name, config in AGENT_LLM_ROLES.items():
            self.assertGreaterEqual(config["temperature"], 0.0)
            self.assertLessEqual(config["temperature"], 1.0)

    def test_known_agents_are_mapped(self):
        from core.llm_intelligence import AGENT_LLM_ROLES
        expected = [
            "Codificador", "Criador", "Clonador", "Aprendiz", "WebScraper",
            "Planejador", "Analisador", "Evolutor", "MediaAgent",
            "ProjectManager", "Orquestrador",
        ]
        for name in expected:
            self.assertIn(name, AGENT_LLM_ROLES, f"{name} not in AGENT_LLM_ROLES")


# ═══════════════════════════════════════════════════════════════
# TEST: Collaborative Pipeline
# ═══════════════════════════════════════════════════════════════

class TestCollaborativePipeline(unittest.TestCase):
    """Test pipeline creation and execution."""

    def setUp(self):
        from core.collaborative_pipeline import CollaborativePipeline, PipelineStage
        self.PipelineStage = PipelineStage
        self.pipeline = CollaborativePipeline()

    def test_create_pipeline(self):
        p = self.pipeline.create_pipeline(
            name="Test Pipeline",
            description="Build a feature",
            steps=[
                {"agent": "WebScraper", "task_type": "research", "description": "Research"},
                {"agent": "Codificador", "task_type": "coding", "description": "Code it"},
            ],
        )
        self.assertEqual(p.name, "Test Pipeline")
        self.assertEqual(len(p.steps), 2)
        self.assertEqual(p.steps[0].agent_name, "WebScraper")
        self.assertEqual(p.steps[1].agent_name, "Codificador")

    def test_create_pipeline_with_dependencies(self):
        p = self.pipeline.create_pipeline(
            name="Dependent Pipeline",
            description="Sequential task",
            steps=[
                {"agent": "WebScraper", "task_type": "research", "description": "Step 1"},
                {"agent": "Codificador", "task_type": "coding", "description": "Step 2", "depends_on": ["step1"]},
            ],
        )
        self.assertEqual(len(p.steps), 2)
        self.assertIn("step1", p.steps[1].depends_on)

    def test_create_pipeline_with_metadata(self):
        p = self.pipeline.create_pipeline(
            name="Meta Pipeline",
            description="Test",
            steps=[{"agent": "Codificador", "task_type": "coding", "description": "Code"}],
            metadata={"source": "test", "priority": 10},
        )
        self.assertEqual(p.metadata["source"], "test")
        self.assertEqual(p.metadata["priority"], 10)

    def test_get_pipeline(self):
        p = self.pipeline.create_pipeline(
            name="Retrieve Test", description="Test", steps=[]
        )
        retrieved = self.pipeline.get_pipeline(p.id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "Retrieve Test")

    def test_get_nonexistent_pipeline(self):
        result = self.pipeline.get_pipeline("nonexistent-id")
        self.assertIsNone(result)

    def test_execute_pipeline_success(self):
        mock_agent = MockAgent("Codificador", {"success": True, "message": "Code done!"})
        registry = {"Codificador": mock_agent}

        p = self.pipeline.create_pipeline(
            name="Simple Pipeline",
            description="Write code",
            steps=[
                {"agent": "Codificador", "task_type": "coding", "description": "Write code"},
            ],
        )
        result = self.pipeline.execute_pipeline(p.id, registry)
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["steps"]), 1)
        self.assertTrue(result["steps"][0]["success"])
        self.assertEqual(mock_agent.total_tasks, 1)

    def test_execute_pipeline_agent_not_found(self):
        p = self.pipeline.create_pipeline(
            name="Missing Agent",
            description="Task",
            steps=[
                {"agent": "NonexistentAgent", "task_type": "general", "description": "Do stuff"},
            ],
        )
        result = self.pipeline.execute_pipeline(p.id, {})
        self.assertFalse(result["success"])
        self.assertIn("not found", result["steps"][0]["error"])

    def test_execute_pipeline_with_failing_agent(self):
        fail_agent = FailingAgent("FailingAgent")
        registry = {"FailingAgent": fail_agent}

        p = self.pipeline.create_pipeline(
            name="Failing Pipeline",
            description="Will fail",
            steps=[
                {"agent": "FailingAgent", "task_type": "general", "description": "Fail"},
            ],
        )
        result = self.pipeline.execute_pipeline(p.id, registry)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "failed")

    def test_execute_pipeline_sequential_multiple_agents(self):
        agent_a = MockAgent("AgentA", {"success": True, "message": "A done"})
        agent_b = MockAgent("AgentB", {"success": True, "message": "B done"})
        registry = {"AgentA": agent_a, "AgentB": agent_b}

        p = self.pipeline.create_pipeline(
            name="Sequential Pipeline",
            description="A then B",
            steps=[
                {"agent": "AgentA", "task_type": "general", "description": "Step A"},
                {"agent": "AgentB", "task_type": "general", "description": "Step B"},
            ],
        )
        result = self.pipeline.execute_pipeline(p.id, registry)
        self.assertTrue(result["success"])
        self.assertEqual(agent_a.total_tasks, 1)
        self.assertEqual(agent_b.total_tasks, 1)

    def test_execute_pipeline_parallel_agents(self):
        agent_a = MockAgent("AgentA", {"success": True, "message": "A done"})
        agent_b = MockAgent("AgentB", {"success": True, "message": "B done"})
        registry = {"AgentA": agent_a, "AgentB": agent_b}

        p = self.pipeline.create_pipeline(
            name="Parallel Pipeline",
            description="A and B in parallel",
            steps=[
                {"agent": "AgentA", "task_type": "general", "description": "Parallel A", "parallel": True},
                {"agent": "AgentB", "task_type": "general", "description": "Parallel B", "parallel": True},
            ],
        )
        result = self.pipeline.execute_pipeline(p.id, registry)
        self.assertTrue(result["success"])

    def test_execute_pipeline_nonexistent_id(self):
        result = self.pipeline.execute_pipeline("fake-id", {})
        self.assertFalse(result["success"])
        self.assertIn("not found", result["error"])

    def test_pipeline_stats(self):
        self.pipeline.create_pipeline(name="P1", description="D1", steps=[
            {"agent": "A", "task_type": "t", "description": "d"}
        ])
        stats = self.pipeline.get_stats()
        self.assertEqual(stats["total_pipelines"], 1)

    def test_pipeline_progress(self):
        from core.collaborative_pipeline import PipelineStage
        p = self.pipeline.create_pipeline(
            name="Progress Test", description="Test", steps=[
                {"agent": "A", "task_type": "t", "description": "d1"},
                {"agent": "A", "task_type": "t", "description": "d2"},
            ],
        )
        # No steps completed yet
        self.assertEqual(p.progress, 0.0)

    def test_pipeline_step_elapsed(self):
        from core.collaborative_pipeline import PipelineStep, PipelineStage
        step = PipelineStep(agent_name="A", task_type="t")
        step.started_at = time.time() - 1.0
        step.completed_at = time.time()
        self.assertGreater(step.elapsed, 0.5)

    def test_pipeline_step_not_started_elapsed(self):
        from core.collaborative_pipeline import PipelineStep
        step = PipelineStep()
        self.assertEqual(step.elapsed, 0.0)


# ═══════════════════════════════════════════════════════════════
# TEST: Keyword Plan Fallback
# ═══════════════════════════════════════════════════════════════

class TestKeywordPlan(unittest.TestCase):

    def setUp(self):
        from core.collaborative_pipeline import CollaborativePipeline
        self.pipeline = CollaborativePipeline()

    def test_keyword_plan_research(self):
        plan = self.pipeline._keyword_plan(
            "Pesquisar sobre Python", ["WebScraper", "Codificador"]
        )
        agents = [s["agent"] for s in plan["steps"]]
        self.assertIn("WebScraper", agents)

    def test_keyword_plan_coding(self):
        plan = self.pipeline._keyword_plan(
            "Escrever código Python", ["Codificador", "WebScraper"]
        )
        agents = [s["agent"] for s in plan["steps"]]
        self.assertIn("Codificador", agents)

    def test_keyword_plan_creative(self):
        plan = self.pipeline._keyword_plan(
            "Criar um design bonito", ["Criador", "Codificador"]
        )
        agents = [s["agent"] for s in plan["steps"]]
        self.assertIn("Criador", agents)

    def test_keyword_plan_default(self):
        plan = self.pipeline._keyword_plan(
            "Olá mundo", ["Codificador"]
        )
        agents = [s["agent"] for s in plan["steps"]]
        self.assertIn("Codificador", agents)

    def test_keyword_plan_empty_agents(self):
        plan = self.pipeline._keyword_plan("test code", [])
        self.assertEqual(plan["steps"], [])


# ═══════════════════════════════════════════════════════════════
# TEST: Integration — Orchestrator→Agent Delegation Chain
# ═══════════════════════════════════════════════════════════════

class TestIntegrationDelegationChain(unittest.TestCase):
    """End-to-end test: orchestrator analyzes task → delegates to agents → synthesizes."""

    def test_full_delegation_chain(self):
        """Simulates: user request → LLM analysis → multi-agent pipeline → result."""
        from core.llm_intelligence import LLMIntelligence
        from core.collaborative_pipeline import CollaborativePipeline

        # 1. Setup intelligence layer with mock router
        intel = LLMIntelligence()
        mock_router = MockRouter()
        intel._router = mock_router

        # 2. Setup agents
        research_result = {"success": True, "message": "Found 10 articles about AI"}
        code_result = {"success": True, "message": "Created ML pipeline script"}

        web_agent = MockAgent("WebScraper", research_result)
        code_agent = MockAgent("Codificador", code_result)

        registry = {
            "WebScraper": web_agent,
            "Codificador": code_agent,
        }

        # 3. Create and execute pipeline
        pipeline = CollaborativePipeline()

        # Simulate LLM-powered delegation plan
        delegation_plan = {
            "analysis": "Need research then coding",
            "complexity": 0.6,
            "steps": [
                {"agent": "WebScraper", "task_type": "research", "description": "Research AI topics"},
                {"agent": "Codificador", "task_type": "coding", "description": "Build ML pipeline"},
            ],
            "synthesis_instructions": "Combine research findings with code",
        }
        mock_router._mock_response = json.dumps(delegation_plan)

        # 4. Plan delegation via LLM
        plan = intel.plan_delegation(
            orchestrator_name="Orquestrador",
            task_description="Pesquisar sobre ML e criar um pipeline",
            available_agents=["WebScraper", "Codificador"],
            agent_capabilities={"WebScraper": ["research"], "Codificador": ["coding"]},
        )
        self.assertEqual(len(plan["steps"]), 2)

        # 5. Create pipeline from plan
        p = pipeline.create_pipeline(
            name="ML Pipeline",
            description="Research and build ML pipeline",
            steps=plan["steps"],
        )

        # 6. Execute pipeline
        exec_result = pipeline.execute_pipeline(p.id, registry)
        self.assertTrue(exec_result["success"])
        self.assertEqual(web_agent.total_tasks, 1)
        self.assertEqual(code_agent.total_tasks, 1)

        # 7. Synthesize results
        mock_router._mock_response = "Pesquisa concluída com 10 artigos e pipeline ML criado com sucesso!"
        synthesis = intel.synthesize_results(
            agent_name="Orquestrador",
            original_task="Pesquisar sobre ML e criar um pipeline",
            agent_results=[
                {"agent": "WebScraper", "success": True, "result": research_result},
                {"agent": "Codificador", "success": True, "result": code_result},
            ],
        )
        self.assertIn("sucesso", synthesis)

        # 8. Verify stats
        stats = intel.get_stats()
        self.assertGreaterEqual(stats["total_calls"], 2)  # plan + synthesize

    def test_delegation_chain_with_failure_recovery(self):
        """Test that pipeline handles agent failures gracefully."""
        from core.llm_intelligence import LLMIntelligence
        from core.collaborative_pipeline import CollaborativePipeline

        intel = LLMIntelligence()
        intel._router = None  # No LLM, use fallbacks

        pipeline = CollaborativePipeline()

        # One agent succeeds, one fails
        good_agent = MockAgent("AgentA", {"success": True, "message": "Done"})
        bad_agent = FailingAgent("AgentB")

        registry = {"AgentA": good_agent, "AgentB": bad_agent}

        p = pipeline.create_pipeline(
            name="Mixed Pipeline",
            description="Success and failure",
            steps=[
                {"agent": "AgentA", "task_type": "general", "description": "Good step"},
                {"agent": "AgentB", "task_type": "general", "description": "Bad step"},
            ],
        )

        result = pipeline.execute_pipeline(p.id, registry)
        self.assertFalse(result["success"])  # Overall failed
        self.assertEqual(result["status"], "failed")

        # But individual steps still have results
        step_results = result["steps"]
        self.assertTrue(step_results[0]["success"])
        self.assertFalse(step_results[1]["success"])

    def test_agent_to_agent_delegation(self):
        """Test that agents can delegate to each other via orchestrator."""
        from agents.base_agent import BaseAgent

        # Create a minimal agent with a mock orchestrator
        class TestAgent(BaseAgent):
            def execute_task(self, task):
                # Agent reasons, then delegates to another agent
                thought = self.think(
                    f"I need help with: {task.get('description', '')}",
                    context="Delegating to specialist"
                )
                # Delegate to another agent
                result = self.delegate_to("SpecialistAgent", {
                    "type": "specialized",
                    "description": task.get("description", ""),
                })
                return {"success": True, "thought": thought, "delegated_result": result}

        # Setup mock orchestrator
        mock_orchestrator = MagicMock()
        specialist_result = {"success": True, "message": "Specialist done"}
        mock_orchestrator.delegate_task.return_value = specialist_result
        mock_orchestrator.agent_registry = {}

        agent = TestAgent("TestAgent", "Tester", "Tests delegation")
        agent.parent_orchestrator = mock_orchestrator
        agent._router = None  # No real LLM

        result = agent.receive_task({
            "type": "general",
            "description": "Do something complex",
        })

        self.assertTrue(result["success"])
        mock_orchestrator.delegate_task.assert_called_once()
        self.assertEqual(result["delegated_result"], specialist_result)

    def test_chain_delegation(self):
        """Test multi-hop chain delegation: Agent A → B → C."""
        from agents.base_agent import BaseAgent

        class ChainAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True, "agent": self.name, "message": f"{self.name} completed"}

        # Create agents
        agent_a = ChainAgent("AgentA", "A", "First")
        agent_b = ChainAgent("AgentB", "B", "Second")
        agent_c = ChainAgent("AgentC", "C", "Third")

        # Setup orchestrator mock
        mock_orch = MagicMock()
        mock_orch.delegate_task.side_effect = [
            {"success": True, "message": "AgentB done"},
            {"success": True, "message": "AgentC done"},
        ]

        agent_a.parent_orchestrator = mock_orch

        # Execute chain delegation
        chain = [
            {"agent": "AgentB", "type": "coding", "description": "Step 1"},
            {"agent": "AgentC", "type": "coding", "description": "Step 2"},
        ]
        results = agent_a.chain_delegation(chain)

        self.assertEqual(len(results), 2)
        self.assertEqual(mock_orch.delegate_task.call_count, 2)

        # Verify accumulated context was passed
        second_call_desc = mock_orch.delegate_task.call_args_list[1][0][1]["description"]
        self.assertIn("AgentB", second_call_desc)  # Context from first delegation


# ═══════════════════════════════════════════════════════════════
# TEST: BaseAgent LLM Methods
# ═══════════════════════════════════════════════════════════════

class TestBaseAgentLLMMethods(unittest.TestCase):

    def test_think_returns_empty_without_router(self):
        from agents.base_agent import BaseAgent

        class SimpleAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = SimpleAgent("Test", "Tester", "Test")
        # Explicitly set _llm_intelligence with no router
        from core.llm_intelligence import LLMIntelligence
        fake_intel = LLMIntelligence()
        fake_intel._router = None
        fake_intel._get_router = MagicMock(return_value=None)
        agent._llm_intelligence = fake_intel

        result = agent.think("What should I do?")
        self.assertEqual(result, "")

    def test_ask_agent_delegates(self):
        from agents.base_agent import BaseAgent

        class SimpleAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = SimpleAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.return_value = {"success": True, "answer": "42"}
        agent.parent_orchestrator = mock_orch

        result = agent.ask_agent("Specialist", "What is 6*7?")
        self.assertEqual(result["answer"], "42")
        mock_orch.delegate_task.assert_called_once()

    def test_delegation_history_tracked(self):
        from agents.base_agent import BaseAgent

        class SimpleAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = SimpleAgent("Test", "Tester", "Test")
        mock_orch = MagicMock()
        mock_orch.delegate_task.return_value = {"success": True}
        agent.parent_orchestrator = mock_orch

        agent.delegate_to("AgentB", {"type": "coding", "description": "Do stuff"})
        agent.delegate_to("AgentC", {"type": "creative", "description": "Make art"})

        history = agent.get_delegation_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["to"], "AgentB")
        self.assertEqual(history[1]["to"], "AgentC")

    def test_get_delegation_history_empty(self):
        from agents.base_agent import BaseAgent

        class SimpleAgent(BaseAgent):
            def execute_task(self, task):
                return {"success": True}

        agent = SimpleAgent("Test", "Tester", "Test")
        self.assertEqual(agent.get_delegation_history(), [])


# ═══════════════════════════════════════════════════════════════
# TEST: Thread Safety
# ═══════════════════════════════════════════════════════════════

class TestThreadSafety(unittest.TestCase):

    def test_concurrent_think_calls(self):
        """Verify stats don't corrupt under concurrent access."""
        from core.llm_intelligence import LLMIntelligence

        intel = LLMIntelligence()
        mock_router = MockRouter()
        intel._router = mock_router

        def think_worker(agent_name):
            for _ in range(10):
                intel.think(agent_name=agent_name, prompt="test")

        threads = []
        for name in ["Codificador", "Criador", "Analisador"]:
            t = threading.Thread(target=think_worker, args=(name,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=10)

        stats = intel.get_stats()
        self.assertEqual(stats["total_calls"], 30)
        self.assertEqual(stats["errors"], 0)


# ═══════════════════════════════════════════════════════════════
# TEST: PipelineStage States
# ═══════════════════════════════════════════════════════════════

class TestPipelineStage(unittest.TestCase):

    def test_all_stages_exist(self):
        from core.collaborative_pipeline import PipelineStage
        stages = [s.value for s in PipelineStage]
        self.assertIn("pending", stages)
        self.assertIn("thinking", stages)
        self.assertIn("executing", stages)
        self.assertIn("completed", stages)
        self.assertIn("failed", stages)


if __name__ == "__main__":
    unittest.main()
