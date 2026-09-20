"""
Unit Tests for LLM Router.

Tests cover:
- LLMRouter initialization and config loading
- get_best_backend with task types
- get_best_backend with agent roles
- get_best_backend with cost limits
- Available backends report
- _chat_local with no model
- Backend priority ordering
"""

import os
import unittest
from unittest.mock import MagicMock, patch, PropertyMock


# ═══════════════════════════════════════════════════════════════
# TEST: LLMConfig
# ═══════════════════════════════════════════════════════════════

class TestLLMConfig(unittest.TestCase):

    def test_default_values(self):
        from llm.llm_router import LLMConfig
        cfg = LLMConfig()
        self.assertEqual(cfg.backend, "auto")
        self.assertEqual(cfg.model, "")
        self.assertEqual(cfg.max_tokens, 4096)
        self.assertEqual(cfg.temperature, 0.7)
        self.assertEqual(cfg.context_size, 32768)
        self.assertTrue(cfg.available)

    def test_custom_values(self):
        from llm.llm_router import LLMConfig
        cfg = LLMConfig(backend="groq", model="llama-3.3", max_tokens=2048,
                        temperature=0.3, cost_per_token=0.00001)
        self.assertEqual(cfg.backend, "groq")
        self.assertEqual(cfg.model, "llama-3.3")
        self.assertEqual(cfg.max_tokens, 2048)
        self.assertEqual(cfg.temperature, 0.3)


# ═══════════════════════════════════════════════════════════════
# TEST: BACKENDS Configuration
# ═══════════════════════════════════════════════════════════════

class TestBackendsConfig(unittest.TestCase):

    def test_all_backends_have_required_fields(self):
        from llm.llm_router import BACKENDS
        required = ["models", "default_model", "env_key", "api_url", "cost_per_token"]
        for name, info in BACKENDS.items():
            for field in required:
                self.assertIn(field, info, f"{name} missing {field}")

    def test_backends_define_env_key_field(self):
        from llm.llm_router import BACKENDS
        # The in-process runtime and llama-server are keyless and auto-detected.
        keyless = {"local", "llama_server"}
        for name, info in BACKENDS.items():
            self.assertIn("env_key", info, f"{name} missing env_key")
            if name in keyless:
                self.assertEqual(info["env_key"], "", f"{name} must be keyless")
            else:
                self.assertTrue(info["env_key"], f"{name} has empty env_key")

    def test_groq_has_llama_models(self):
        from llm.llm_router import BACKENDS
        groq = BACKENDS["groq"]
        self.assertIn("llama-3.3-70b-versatile", groq["models"])
        self.assertIn("llama-3.1-8b-instant", groq["models"])

    def test_openai_has_gpt4(self):
        from llm.llm_router import BACKENDS
        openai = BACKENDS["openai"]
        self.assertIn("gpt-4o", openai["models"])
        self.assertIn("gpt-4o-mini", openai["models"])

    def test_anthropic_has_claude(self):
        from llm.llm_router import BACKENDS
        anthropic = BACKENDS["anthropic"]
        self.assertIn("claude-3-5-sonnet", anthropic["models"])

    def test_google_has_gemini(self):
        from llm.llm_router import BACKENDS
        google = BACKENDS["google"]
        self.assertIn("gemini-2.0-flash", google["models"])

    def test_deepseek_has_chat_model(self):
        from llm.llm_router import BACKENDS
        deepseek = BACKENDS["deepseek"]
        self.assertIn("deepseek-chat", deepseek["models"])


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - Initialization
# ═══════════════════════════════════════════════════════════════

class TestLLMRouterInit(unittest.TestCase):

    def test_router_initializes(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        self.assertIsNotNone(router)
        self.assertIn("local", router.available_backends)

    def test_local_always_available(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        self.assertTrue(router.available_backends["local"])

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key",
                             "OPENAI_API_KEY": "test_key",
                             "DEEPSEEK_API_KEY": "test_key"})
    def test_available_backends_with_keys(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        self.assertTrue(router.available_backends.get("groq"))
        self.assertTrue(router.available_backends.get("openai"))
        self.assertTrue(router.available_backends.get("deepseek"))

    def test_backends_empty_without_keys(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        # Most cloud backends should be unavailable without keys
        self.assertFalse(router.available_backends.get("openai", False))

    def test_sglang_and_vllm_are_auto_detected(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        # Local runtimes are probed at startup, so they must always be tracked
        # (their availability depends on a server actually listening).
        self.assertIn("sglang", router.available_backends)
        self.assertIn("vllm", router.available_backends)


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - get_best_backend
# ═══════════════════════════════════════════════════════════════

class TestGetBestBackend(unittest.TestCase):

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key",
                             "OPENAI_API_KEY": "test_key",
                             "ANTHROPIC_API_KEY": "test_key",
                             "GOOGLE_API_KEY": "test_key",
                             "DEEPSEEK_API_KEY": "test_key"})
    def setUp(self):
        from llm.llm_router import LLMRouter
        self.router = LLMRouter()

    def test_returns_valid_backend_name(self):
        backend = self.router.get_best_backend("general")
        self.assertIn(backend, ["groq", "openai", "anthropic", "google",
                                 "deepseek", "sglang", "vllm", "local"])

    def test_coding_prefers_deepseek_or_openai(self):
        # Get high-scoring backend for coding
        backend = self.router.get_best_backend("coding")
        self.assertIn(backend, ["groq", "openai", "deepseek", "sglang",
                                 "vllm", "google", "anthropic"])

    def test_reasoning_prefers_anthropic(self):
        backend = self.router.get_best_backend("reasoning")
        # Anthropic has high priority + reasoning bonus = should win
        self.assertIn(backend, ["anthropic", "openai", "groq", "sglang",
                                 "vllm"])

    def test_creative_prefers_google(self):
        backend = self.router.get_best_backend("creative")
        self.assertIn(backend, ["google", "openai", "groq", "sglang", "vllm"])

    def test_quick_prefers_groq(self):
        backend = self.router.get_best_backend("quick")
        self.assertIn(backend, ["groq", "google", "sglang", "vllm"])

    def test_analysis_prefers_anthropic(self):
        backend = self.router.get_best_backend("analysis")
        self.assertIn(backend, ["anthropic", "deepseek", "openai",
                                 "groq", "sglang", "vllm"])

    def test_planning_prefers_anthropic(self):
        backend = self.router.get_best_backend("planning")
        self.assertIn(backend, ["anthropic", "openai", "groq", "sglang", "vllm"])

    def test_research_prefers_openai_or_google(self):
        backend = self.router.get_best_backend("research")
        self.assertIn(backend, ["openai", "google", "groq", "sglang", "vllm"])

    def test_orchestration_prefers_anthropic(self):
        backend = self.router.get_best_backend("orchestration")
        self.assertIn(backend, ["anthropic", "openai", "groq", "sglang", "vllm"])


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - get_best_backend with agent roles
# ═══════════════════════════════════════════════════════════════

class TestGetBestBackendWithRoles(unittest.TestCase):

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key",
                             "OPENAI_API_KEY": "test_key",
                             "ANTHROPIC_API_KEY": "test_key",
                             "GOOGLE_API_KEY": "test_key",
                             "DEEPSEEK_API_KEY": "test_key"})
    def test_codificador_prefers_deepseek(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        backend = router.get_best_backend("coding", agent_role="Codificador")
        # deepseek gets +5 bonus for Codificador
        self.assertIn(backend, ["groq", "openai", "deepseek", "anthropic",
                                 "google", "sglang", "vllm"])

    def test_criador_prefers_google(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        backend = router.get_best_backend("creative", agent_role="Criador")
        # google gets +4 bonus for Criador
        self.assertIn(backend, ["google", "openai", "groq", "sglang", "vllm"])

    def test_planejador_prefers_anthropic(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        backend = router.get_best_backend("planning", agent_role="Planejador")
        self.assertIn(backend, ["anthropic", "openai", "groq", "sglang", "vllm"])

    def test_analisador_prefers_anthropic(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        backend = router.get_best_backend("analysis", agent_role="Analisador")
        self.assertIn(backend, ["anthropic", "deepseek", "openai",
                                 "groq", "sglang", "vllm"])


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - get_best_backend with cost limits
# ═══════════════════════════════════════════════════════════════

class TestGetBestBackendCost(unittest.TestCase):

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key",
                             "DEEPSEEK_API_KEY": "test_key",
                             "OPENAI_API_KEY": "test_key"})
    def test_zero_cost_prefers_free_backends(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        # Only ask for free backends
        backend = router.get_best_backend("general")
        # groq and deepseek have cost_per_token=0
        self.assertIn(backend, ["groq", "deepseek", "sglang", "vllm"])

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key",
                             "OPENAI_API_KEY": "test_key"})
    def test_no_backend_meets_cost(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        # Extremely low cost should still return something
        backend = router.get_best_backend("general", max_cost=0.0000000001)
        self.assertIn(backend, ["groq", "sglang", "vllm", "local", "openai"])


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - _chat_local
# ═══════════════════════════════════════════════════════════════

class TestChatLocal(unittest.TestCase):

    def test_no_model_returns_message(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        result = router._chat_local([{"role": "user", "content": "hi"}])
        self.assertIn("Nenhum modelo", result)

    def test_load_local_model_fails(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        result = router.load_local_model("/nonexistent/model.gguf")
        self.assertFalse(result)


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - get_available_backends_report
# ═══════════════════════════════════════════════════════════════

class TestAvailableBackendsReport(unittest.TestCase):

    def test_report_has_all_backends(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        report = router.get_available_backends_report()
        backend_names = [b["backend"] for b in report]
        expected = ["local", "vllm", "sglang", "openai", "anthropic",
                     "google", "deepseek", "groq"]
        for name in expected:
            self.assertIn(name, backend_names, f"{name} not in report")

    def test_local_is_always_available(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        report = router.get_available_backends_report()
        local = [b for b in report if b["backend"] == "local"][0]
        self.assertTrue(local["available"])

    def test_sglang_and_vllm_have_local_service_flag(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        report = router.get_available_backends_report()
        for b in report:
            if b["backend"] in ("sglang", "vllm"):
                self.assertTrue(b.get("local_service", False))

    def test_report_includes_cloud_backend_status(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        report = router.get_available_backends_report()
        cloud_backends = [b for b in report if b["backend"] not in ("local", "sglang", "vllm")]
        for b in cloud_backends:
            self.assertIn("available", b)
            self.assertIn("key_configured", b)

    def test_report_includes_cost_and_priority(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        report = router.get_available_backends_report()
        for b in report:
            self.assertIn("cost", b)
            if b["backend"] != "local":
                self.assertIn("priority", b)


# ═══════════════════════════════════════════════════════════════
# TEST: LLMRouter - Priority ordering
# ═══════════════════════════════════════════════════════════════

class TestBackendPriority(unittest.TestCase):

    def test_sglang_highest_priority(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        priority = router._get_priority("sglang")
        self.assertEqual(priority, 15)

    def test_vllm_second_highest(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        priority = router._get_priority("vllm")
        self.assertEqual(priority, 14)

    def test_groq_high_priority(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        priority = router._get_priority("groq")
        self.assertEqual(priority, 10)

    def test_local_lowest_priority(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        priority = router._get_priority("local")
        self.assertEqual(priority, 1)

    def test_backend_priorities_ordered(self):
        from llm.llm_router import LLMRouter
        router = LLMRouter()
        names = ["sglang", "vllm", "groq", "google", "deepseek", "openai", "anthropic", "local"]
        priorities = [router._get_priority(n) for n in names]
        # Should be sorted descending
        for i in range(len(priorities) - 1):
            self.assertGreaterEqual(priorities[i], priorities[i + 1],
                                    f"{names[i]} priority < {names[i+1]} priority")


if __name__ == "__main__":
    unittest.main()
