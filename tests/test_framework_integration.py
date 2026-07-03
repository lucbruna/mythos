"""
MYTHOS AI - Framework Integration Tests
Testes para os 10 frameworks integrados: CrewAI, Mem0, DSPy, PydanticAI, SmolAgents, OpenAI-Agents, Agno, LangGraph, Letta, Google ADK
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestFrameworkIntegrator(unittest.TestCase):
    """Testes para o FrameworkIntegrator principal."""

    def setUp(self):
        from core.framework_integrator import framework_integrator
        self.integrator = framework_integrator

    def test_import_framework_integrator(self):
        """Testa import do framework_integrator."""
        from core.framework_integrator import FrameworkIntegrator
        self.assertIsNotNone(FrameworkIntegrator)

    def test_framework_integrator_singleton(self):
        """Testa que framework_integrator é singleton."""
        from core.framework_integrator import framework_integrator, FrameworkIntegrator
        self.assertIsInstance(self.integrator, FrameworkIntegrator)

    def test_get_all_status(self):
        """Testa que get_all_status retorna todos os 10 frameworks."""
        status = self.integrator.get_all_status()
        self.assertEqual(len(status), 10)
        expected = ["crewai", "mem0", "dspy", "pydantic_ai", "smolagents",
                    "openai_agents", "agno", "langgraph", "letta", "google_adk"]
        for fw in expected:
            self.assertIn(fw, status)

    def test_get_available_frameworks(self):
        """Testa que get_available_frameworks retorna lista."""
        available = self.integrator.get_available_frameworks()
        self.assertIsInstance(available, list)

    def test_get_stats(self):
        """Testa que get_stats retorna stats completos."""
        stats = self.integrator.get_stats()
        self.assertIn("total_frameworks", stats)
        self.assertIn("available", stats)
        self.assertIn("available_list", stats)
        self.assertIn("frameworks", stats)
        self.assertEqual(stats["total_frameworks"], 10)

    def test_memory_add(self):
        """Testa mem0 memory_add."""
        result = self.integrator.memory_add("test memory", user_id="test_user")
        self.assertIsInstance(result, dict)

    def test_memory_search(self):
        """Testa mem0 memory_search."""
        result = self.integrator.memory_search("test query", user_id="test_user")
        self.assertIsInstance(result, list)


class TestCrewAIWrapper(unittest.TestCase):
    """Testes para o CrewAIWrapper."""

    def setUp(self):
        from core.framework_integrator import CrewAIWrapper
        self.wrapper = CrewAIWrapper()

    def test_get_stats(self):
        """Testa get_stats do CrewAI."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestMem0Wrapper(unittest.TestCase):
    """Testes para o Mem0Wrapper."""

    def setUp(self):
        from core.framework_integrator import Mem0Wrapper
        self.wrapper = Mem0Wrapper()

    def test_get_stats(self):
        """Testa get_stats do Mem0."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestDSPyWrapper(unittest.TestCase):
    """Testes para o DSPyWrapper."""

    def setUp(self):
        from core.framework_integrator import DSPyWrapper
        self.wrapper = DSPyWrapper()

    def test_get_stats(self):
        """Testa get_stats do DSPy."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestPydanticAIWrapper(unittest.TestCase):
    """Testes para o PydanticAIWrapper."""

    def setUp(self):
        from core.framework_integrator import PydanticAIWrapper
        self.wrapper = PydanticAIWrapper()

    def test_get_stats(self):
        """Testa get_stats do PydanticAI."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestSmolAgentsWrapper(unittest.TestCase):
    """Testes para o SmolAgentsWrapper."""

    def setUp(self):
        from core.framework_integrator import SmolAgentsWrapper
        self.wrapper = SmolAgentsWrapper()

    def test_get_stats(self):
        """Testa get_stats do SmolAgents."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestOpenAIAgentsWrapper(unittest.TestCase):
    """Testes para o OpenAIAgentsWrapper."""

    def setUp(self):
        from core.framework_integrator import OpenAIAgentsWrapper
        self.wrapper = OpenAIAgentsWrapper()

    def test_get_stats(self):
        """Testa get_stats do OpenAI-Agents."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestAgnoWrapper(unittest.TestCase):
    """Testes para o AgnoWrapper."""

    def setUp(self):
        from core.framework_integrator import AgnoWrapper
        self.wrapper = AgnoWrapper()

    def test_get_stats(self):
        """Testa get_stats do Agno."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestLangGraphWrapper(unittest.TestCase):
    """Testes para o LangGraphWrapper."""

    def setUp(self):
        from core.framework_integrator import LangGraphWrapper
        self.wrapper = LangGraphWrapper()

    def test_get_stats(self):
        """Testa get_stats do LangGraph."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)

    def test_create_state_graph(self):
        """Testa create_state_graph."""
        builder = self.wrapper.create_state_graph("test_graph")
        if self.wrapper._status and self.wrapper._status.available:
            self.assertIsNotNone(builder)


class TestLettaWrapper(unittest.TestCase):
    """Testes para o LettaWrapper."""

    def setUp(self):
        from core.framework_integrator import LettaWrapper
        self.wrapper = LettaWrapper()

    def test_get_stats(self):
        """Testa get_stats do Letta."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestGoogleADKWrapper(unittest.TestCase):
    """Testes para o GoogleADKWrapper."""

    def setUp(self):
        from core.framework_integrator import GoogleADKWrapper
        self.wrapper = GoogleADKWrapper()

    def test_get_stats(self):
        """Testa get_stats do Google ADK."""
        stats = self.wrapper.get_stats()
        self.assertIn("available", stats)
        self.assertIn("version", stats)
        self.assertIn("capabilities", stats)


class TestCrewAIAgents(unittest.TestCase):
    """Testes para os agentes CrewAI pré-configurados."""

    def setUp(self):
        from core.crewai_agents import crewai_agents
        self.agents = crewai_agents

    def test_import_crewai_agents(self):
        """Testa import do crewai_agents."""
        from core.crewai_agents import CrewAIAgents
        self.assertIsNotNone(CrewAIAgents)

    def test_get_stats(self):
        """Testa get_stats dos agentes CrewAI."""
        stats = self.agents.get_stats()
        self.assertIn("available", stats)
        self.assertIn("tools", stats)
        self.assertIn("agents", stats)

    def test_create_coder_agent(self):
        """Testa criação do coder agent."""
        agent = self.agents.create_coder_agent("python")
        if self.agents.get_stats()["available"]:
            self.assertIsNotNone(agent)


class TestDSPyModules(unittest.TestCase):
    """Testes para os módulos DSPy."""

    def setUp(self):
        from core.dspy_signatures import dspy_modules
        self.modules = dspy_modules

    def test_import_dspy_modules(self):
        """Testa import do dspy_modules."""
        from core.dspy_signatures import DSPyModules
        self.assertIsNotNone(DSPyModules)

    def test_get_stats(self):
        """Testa get_stats dos módulos DSPy."""
        stats = self.modules.get_stats()
        self.assertIn("available", stats)
        self.assertIn("modules", stats)
        self.assertIn("count", stats)

    def test_generate_code(self):
        """Testa geração de código DSPy."""
        result = self.modules.generate_code("Create a hello world function", "python")
        self.assertIsInstance(result, dict)


class TestSmolAgentsManager(unittest.TestCase):
    """Testes para o SmolAgentsManager."""

    def setUp(self):
        from core.smolagents_integration import smolagents_manager
        self.manager = smolagents_manager

    def test_import_smolagents_manager(self):
        """Testa import do smolagents_manager."""
        from core.smolagents_integration import SmolAgentsManager
        self.assertIsNotNone(SmolAgentsManager)

    def test_get_stats(self):
        """Testa get_stats do SmolAgents."""
        stats = self.manager.get_stats()
        self.assertIn("available", stats)
        self.assertIn("tools", stats)
        self.assertIn("agents", stats)


class TestConfigIntegrations(unittest.TestCase):
    """Testes para as configs dos frameworks."""

    def test_framework_configs_exist(self):
        """Testa que todas as configs dos frameworks existem."""
        from core import config
        self.assertTrue(hasattr(config, 'FRAMEWORK_INTEGRATOR_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_CREWAI_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_MEM0_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_DSPY_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_PYDANTIC_AI_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_SMOLAGENTS_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_OPENAI_AGENTS_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_AGNO_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_LANGGRAPH_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_LETTA_ENABLED'))
        self.assertTrue(hasattr(config, 'FRAMEWORK_GOOGLE_ADK_ENABLED'))

    def test_crewai_configs(self):
        """Testa configs do CrewAI."""
        from core import config
        self.assertTrue(hasattr(config, 'CREWAI_DEFAULT_PROCESS'))
        self.assertTrue(hasattr(config, 'CREWAI_MAX_AGENTS'))
        self.assertTrue(hasattr(config, 'CREWAI_VERBOSE'))

    def test_mem0_configs(self):
        """Testa configs do Mem0."""
        from core import config
        self.assertTrue(hasattr(config, 'MEM0_USER_ID'))
        self.assertTrue(hasattr(config, 'MEM0_SEARCH_LIMIT'))
        self.assertTrue(hasattr(config, 'MEM0_AUTO_CONSOLIDATE'))

    def test_dspy_configs(self):
        """Testa configs do DSPy."""
        from core import config
        self.assertTrue(hasattr(config, 'DSPY_DEFAULT_OPTIMIZER'))
        self.assertTrue(hasattr(config, 'DSPY_SIGNATURE_FIELDS'))

    def test_langgraph_configs(self):
        """Testa configs do LangGraph."""
        from core import config
        self.assertTrue(hasattr(config, 'LANGGRAPH_CHECKPOINT_BACKEND'))
        self.assertTrue(hasattr(config, 'LANGGRAPH_MAX_STEPS'))
        self.assertTrue(hasattr(config, 'LANGGRAPH_MEMORY_ENABLED'))

    def test_letta_configs(self):
        """Testa configs do Letta."""
        from core import config
        self.assertTrue(hasattr(config, 'LETTA_MEMORY_BLOCK_SIZE'))
        self.assertTrue(hasattr(config, 'LETTA_ARCHIVAL_LIMIT'))
        self.assertTrue(hasattr(config, 'LETTA_PASSAGE_SIZE'))

    def test_google_adk_configs(self):
        """Testa configs do Google ADK."""
        from core import config
        self.assertTrue(hasattr(config, 'GOOGLE_ADK_SESSION_BACKEND'))
        self.assertTrue(hasattr(config, 'GOOGLE_ADK_MAX_EVENTS'))
        self.assertTrue(hasattr(config, 'GOOGLE_ADK_MEMORY_ENABLED'))


if __name__ == "__main__":
    unittest.main(verbosity=2)
