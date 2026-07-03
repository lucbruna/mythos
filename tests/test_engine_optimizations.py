"""
Unit Tests for Engine Optimizations: _fast_llm_response, _stream_simple_query,
and parallel RAG pipeline in process_message.

Tests cover:
- _fast_llm_response: streaming online, streaming local, non-streaming fallback, empty
- _stream_simple_query: 0.6B fast model, online streaming, local streaming, fallbacks
- Greeting early-exit and parallel RAG pipeline
"""

import json
import time
import threading
import unittest
from unittest.mock import MagicMock, patch


# ═══════════════════════════════════════════════════════════════
# TEST: _fast_llm_response
# ═══════════════════════════════════════════════════════════════

class TestFastLLMResponse(unittest.TestCase):
    """Tests for AIAgent._fast_llm_response() - fast response for greetings."""

    def setUp(self):
        from llm.engine import AIAgent
        with patch("core.config.LOCAL_MODEL_PATH", ""), \
             patch("core.config.FAST_MODEL_PATH", ""):
            self.agent = AIAgent()
        self.agent.on_token = MagicMock()
        self.agent._current_task_type = "general"
        self.messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "oi"},
        ]

    @patch("llm.engine.llm_router")
    def test_streaming_online_backend(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.return_value = ["Olá!", " Como", " vai?"]

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá! Como vai?")
        mock_router.chat_stream.assert_called_once()
        self.assertEqual(self.agent.on_token.call_count, 3)

    @patch("llm.engine.llm_router")
    def test_streaming_online_fails_falls_to_local(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.side_effect = Exception("Connection error")

        self.agent.llm.loaded = True
        self.agent.llm._strip_think = MagicMock(return_value="Olá local!")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Olá local!")
        self.agent.llm.chat_stream = MagicMock(return_value=["Olá", " local!"])

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá local!")
        self.agent.llm.chat_stream.assert_called_once()

    @patch("llm.engine.llm_router")
    def test_non_streaming_fallback_when_no_on_token(self, mock_router):
        self.agent.on_token = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat.return_value = "Olá! Tudo bem?"

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá! Tudo bem?")
        mock_router.chat.assert_called_once()

    @patch("llm.engine.llm_router")
    def test_non_streaming_returns_empty_falls_to_local(self, mock_router):
        self.agent.on_token = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat.return_value = ""

        self.agent.llm.loaded = True
        self.agent.llm.chat = MagicMock(return_value="Olá local!")

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá local!")
        self.agent.llm.chat.assert_called_once()

    @patch("llm.engine.llm_router")
    def test_all_backends_fail_returns_empty(self, mock_router):
        self.agent.on_token = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat.return_value = ""
        self.agent.llm.loaded = False

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "")

    @patch("llm.engine.llm_router")
    def test_best_backend_is_local_uses_local(self, mock_router):
        self.agent.on_token = None
        mock_router.get_best_backend.return_value = "local"
        self.agent.llm.loaded = True
        self.agent.llm.chat = MagicMock(return_value="Olá!")

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá!")
        self.agent.llm.chat.assert_called_once()
        mock_router.chat.assert_not_called()

    @patch("llm.engine.llm_router")
    def test_streaming_online_single_token(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.return_value = ["Olá!"]

        result = self.agent._fast_llm_response(self.messages)

        self.assertEqual(result, "Olá!")
        self.agent.on_token.assert_called_once_with("Olá!")


# ═══════════════════════════════════════════════════════════════
# TEST: _stream_simple_query
# ═══════════════════════════════════════════════════════════════

class TestStreamSimpleQuery(unittest.TestCase):
    """Tests for AIAgent._stream_simple_query() - streaming for simple questions."""

    def setUp(self):
        from llm.engine import AIAgent
        with patch("core.config.LOCAL_MODEL_PATH", ""), \
             patch("core.config.FAST_MODEL_PATH", ""):
            self.agent = AIAgent()
        self.agent.on_token = MagicMock()
        self.agent.on_status = MagicMock()
        self.agent._current_task_type = "general"
        self.messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "O que é Python?"},
        ]

    @patch("llm.engine.llm_router")
    def test_06b_fast_model_streaming(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"

        mock_fast = MagicMock()
        mock_fast.return_value = [
            {"choices": [{"text": "Python é "}]},
            {"choices": [{"text": "uma linguagem"}]},
        ]
        self.agent._get_fast_llm = MagicMock(return_value=mock_fast)
        self.agent.llm._strip_think = MagicMock(return_value="Python é uma linguagem")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Python é uma linguagem")

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Python é uma linguagem")
        mock_fast.assert_called_once()
        self.assertEqual(self.agent.on_token.call_count, 2)
        self.agent.on_status.assert_any_call("Gerando resposta rapida...")

    @patch("llm.engine.llm_router")
    def test_online_streaming_when_no_fast_model(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.return_value = ["Python é ", "uma linguagem."]
        self.agent._get_fast_llm = MagicMock(return_value=None)

        self.agent.llm._strip_think = MagicMock(return_value="Python é uma linguagem.")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Python é uma linguagem.")

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Python é uma linguagem.")
        mock_router.chat_stream.assert_called_once()
        self.agent.on_status.assert_any_call("Gerando resposta...")

    @patch("llm.engine.llm_router")
    def test_local_streaming_when_no_online(self, mock_router):
        mock_router.get_best_backend.return_value = "local"
        self.agent._get_fast_llm = MagicMock(return_value=None)
        self.agent.llm.loaded = True
        self.agent.llm.chat_stream = MagicMock(return_value=["Local ", "response"])
        self.agent.llm._strip_think = MagicMock(return_value="Local response")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Local response")

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Local response")
        self.agent.llm.chat_stream.assert_called_once()
        self.agent.on_status.assert_any_call("Gerando resposta local...")

    @patch("llm.engine.llm_router")
    def test_all_backends_fail_returns_empty(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.side_effect = Exception("fail")
        self.agent._get_fast_llm = MagicMock(return_value=None)

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "")

    @patch("llm.engine.llm_router")
    def test_fast_model_fails_falls_to_online(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.return_value = ["Online response"]

        mock_fast = MagicMock()
        mock_fast.side_effect = Exception("fast model crash")
        self.agent._get_fast_llm = MagicMock(return_value=mock_fast)

        self.agent.llm._strip_think = MagicMock(return_value="Online response")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Online response")

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Online response")
        mock_router.chat_stream.assert_called_once()

    @patch("llm.engine.llm_router")
    def test_fast_model_empty_falls_to_online(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.return_value = ["Online response"]

        mock_fast = MagicMock()
        mock_fast.return_value = []
        self.agent._get_fast_llm = MagicMock(return_value=mock_fast)

        self.agent.llm._strip_think = MagicMock(return_value="Online response")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Online response")

        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Online response")

    @patch("llm.engine.llm_router")
    def test_06b_adds_to_conversation(self, mock_router):
        mock_router.get_best_backend.return_value = "groq"

        mock_fast = MagicMock()
        mock_fast.return_value = [{"choices": [{"text": "Resposta"}]}]
        self.agent._get_fast_llm = MagicMock(return_value=mock_fast)
        self.agent.llm._strip_think = MagicMock(return_value="Resposta")
        self.agent.llm._ensure_portuguese = MagicMock(return_value="Resposta")

        self.agent.conversation.messages = []
        result = self.agent._stream_simple_query(self.messages)

        self.assertEqual(result, "Resposta")
        assistant_msgs = [m for m in self.agent.conversation.messages if m.role == "assistant"]
        self.assertEqual(len(assistant_msgs), 1)


# ═══════════════════════════════════════════════════════════════
# TEST: process_message greeting early-exit
# ═══════════════════════════════════════════════════════════════

class TestProcessMessageGreetingEarlyExit(unittest.TestCase):
    """Tests for the greeting early-exit optimization in process_message()."""

    def setUp(self):
        from llm.engine import AIAgent
        with patch("core.config.LOCAL_MODEL_PATH", ""), \
             patch("core.config.FAST_MODEL_PATH", ""), \
             patch("core.episodic_memory.episodic_memory.add_to_working"), \
             patch("core.adaptive_context.adaptive_context.add_segment"):
            self.agent = AIAgent()
        self.agent.on_token = MagicMock()
        self.agent.on_status = MagicMock()
        self.agent.on_response = MagicMock()

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.llm_router")
    def test_various_greetings_trigger_early_exit(self, mock_router, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.side_effect = lambda *a, **kw: ["Oi!"]

        greetings = ["oi", "ola", "olá", "hey", "hello", "bom dia",
                      "boa tarde", "boa noite", "tudo bem", "blz"]

        for greeting in greetings:
            self.agent.conversation.messages = []
            result = self.agent.process_message(greeting)
            self.assertIsNotNone(result)
            self.assertGreater(len(result), 0)

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.llm_router")
    def test_greeting_adds_to_conversation(self, mock_router, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.side_effect = lambda *a, **kw: ["Olá!"]

        self.agent.process_message("oi")

        user_msgs = [m for m in self.agent.conversation.messages if m.role == "user"]
        asst_msgs = [m for m in self.agent.conversation.messages if m.role == "assistant"]
        self.assertEqual(len(user_msgs), 1)
        self.assertEqual(len(asst_msgs), 1)

    @patch("llm.engine.prompt_cache")
    def test_semantic_cache_hit_skips_llm(self, mock_cache):
        mock_cache.get_semantic.return_value = "Cached greeting response"

        with patch("llm.engine.llm_router") as mock_router:
            result = self.agent.process_message("oi")

            self.assertEqual(result, "Cached greeting response")
            mock_router.chat_stream.assert_not_called()
            mock_router.chat.assert_not_called()

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_greeting_skips_rag_and_adaptive(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_stream.side_effect = lambda *a, **kw: ["Olá!"]

        self.agent.process_message("oi")

        mock_rag.retrieve.assert_not_called()
        mock_ac.add_segment.assert_not_called()


# ═══════════════════════════════════════════════════════════════
# TEST: Parallel RAG Pipeline
# ═══════════════════════════════════════════════════════════════

class TestParallelRAGPipeline(unittest.TestCase):
    """Tests for the parallel RAG + adaptive_context + online_status pipeline."""

    def setUp(self):
        from llm.engine import AIAgent
        with patch("core.config.LOCAL_MODEL_PATH", ""), \
             patch("core.config.FAST_MODEL_PATH", ""), \
             patch("core.episodic_memory.episodic_memory.add_to_working"), \
             patch("core.adaptive_context.adaptive_context.add_segment"):
            self.agent = AIAgent()
        self.agent.on_token = MagicMock()
        self.agent.on_status = MagicMock()
        self.agent.on_thinking = MagicMock()
        self.agent.on_response = MagicMock()

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_parallel_threads_are_spawned(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True

        rag_result = MagicMock()
        rag_result.context = "RAG context here"
        rag_result.cache_hit = False

        def slow_rag(*args, **kwargs):
            time.sleep(0.1)
            return rag_result
        mock_rag.retrieve.side_effect = slow_rag

        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_with_tools.return_value = {
            "content": "Resposta mock",
            "tool_calls": None,
        }

        result = self.agent.process_message("Explique o que é machine learning")

        mock_rag.retrieve.assert_called_once()
        mock_ac.add_segment.assert_called_once()
        mock_online.update_status.assert_called()
        self.assertEqual(result, "Resposta mock")

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_rag_exception_doesnt_crash(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True
        mock_rag.retrieve.side_effect = Exception("RAG database error")

        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_with_tools.return_value = {
            "content": "Response despite RAG error",
            "tool_calls": None,
        }

        result = self.agent.process_message("O que é deep learning?")

        self.assertEqual(result, "Response despite RAG error")

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_rag_context_injected_into_messages(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True

        rag_result = MagicMock()
        rag_result.context = "Machine learning is a subset of AI"
        rag_result.cache_hit = False
        mock_rag.retrieve.return_value = rag_result

        mock_router.get_best_backend.return_value = "groq"
        captured_messages = []

        def capture_chat_with_tools(messages, **kwargs):
            captured_messages.extend(messages)
            return {"content": "RAG-informed response", "tool_calls": None}
        mock_router.chat_with_tools.side_effect = capture_chat_with_tools

        self.agent.process_message("O que é machine learning?")

        rag_msgs = [m for m in captured_messages
                    if "machine learning" in m.get("content", "").lower()
                    and m.get("role") == "system"]
        self.assertTrue(len(rag_msgs) > 0, "RAG context not found in messages")

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_rag_cache_hit_skips_injection(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True

        rag_result = MagicMock()
        rag_result.context = "Cached context"
        rag_result.cache_hit = True
        mock_rag.retrieve.return_value = rag_result

        mock_router.get_best_backend.return_value = "groq"
        captured_messages = []

        def capture_chat_with_tools(messages, **kwargs):
            captured_messages.extend(messages)
            return {"content": "Response", "tool_calls": None}
        mock_router.chat_with_tools.side_effect = capture_chat_with_tools

        self.agent.process_message("Explique Python")

        rag_msgs = [m for m in captured_messages
                    if "cached context" in m.get("content", "").lower()]
        self.assertEqual(len(rag_msgs), 0)

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_simple_query_uses_light_prompt(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True
        mock_rag.retrieve.return_value = MagicMock(context="", cache_hit=False)

        mock_router.get_best_backend.return_value = "groq"
        captured_messages = []

        def capture_chat_with_tools(messages, **kwargs):
            captured_messages.extend(messages)
            return {"content": "Short answer", "tool_calls": None}
        mock_router.chat_with_tools.side_effect = capture_chat_with_tools

        for i in range(20):
            self.agent.conversation.add_user_message(f"Msg {i}")
            self.agent.conversation.add_assistant_message(f"Reply {i}")

        self.agent.process_message("O que é Python?")

        user_msgs = [m for m in captured_messages if m["role"] == "user"]
        assistant_msgs = [m for m in captured_messages if m["role"] == "assistant"]
        self.assertTrue(len(captured_messages) > 0)
        self.assertEqual(captured_messages[0]["role"], "system")
        self.assertLessEqual(len(user_msgs) + len(assistant_msgs), 6)

    @patch("llm.engine.prompt_cache")
    @patch("llm.engine.online")
    @patch("llm.engine.adaptive_context")
    @patch("llm.engine.rag_pipeline")
    @patch("llm.engine.llm_router")
    def test_rag_timeout_doesnt_block(self, mock_router, mock_rag, mock_ac, mock_online, mock_cache):
        mock_cache.get_semantic.return_value = None
        mock_online.update_status.return_value = True

        def hanging_rag(*args, **kwargs):
            time.sleep(100)
            return MagicMock()
        mock_rag.retrieve.side_effect = hanging_rag

        mock_router.get_best_backend.return_value = "groq"
        mock_router.chat_with_tools.return_value = {
            "content": "Response despite RAG timeout",
            "tool_calls": None,
        }

        start = time.time()
        result = self.agent.process_message("Explique sobre IA")
        elapsed = time.time() - start

        self.assertLess(elapsed, 8.0)
        self.assertEqual(result, "Response despite RAG timeout")


if __name__ == "__main__":
    unittest.main()
