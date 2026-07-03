"""
Unit Tests for Engine (LLMEngine, ConversationManager, Tool Parser, AIAgent).

Tests cover:
- LLMEngine init and generate without model
- LLMEngine chat without model
- ConversationManager init, add messages, trim, save/load
- parse_tool_calls with 3 formats
- AIAgent initialization basics
"""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch


# ═══════════════════════════════════════════════════════════════
# TEST: LLMEngine
# ═══════════════════════════════════════════════════════════════

class TestLLMEngine(unittest.TestCase):

    def setUp(self):
        from llm.engine import LLMEngine
        self.engine = LLMEngine()

    def test_initialization(self):
        self.assertIsNone(self.engine.model)
        self.assertIsNone(self.engine.model_path)
        self.assertFalse(self.engine.loaded)

    def test_generate_without_model(self):
        result = self.engine.generate("Hello")
        self.assertIn("não carregado", result)

    def test_chat_without_model(self):
        result = self.engine.chat([{"role": "user", "content": "hi"}])
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0)

    def test_load_nonexistent_model(self):
        result = self.engine.load_model("/nonexistent/path.gguf")
        self.assertFalse(result)

    def test_strip_think_tags(self):
        from llm.engine import LLMEngine
        text = "Hello <think>internal thought</think> World"
        result = LLMEngine._strip_think(text)
        self.assertEqual(result, "Hello World")

    def test_strip_nested_think(self):
        from llm.engine import LLMEngine
        text = "<think>deep<think>nested</think></think>Final"
        result = LLMEngine._strip_think(text)
        self.assertEqual(result, "Final")

    def test_unload(self):
        self.engine.loaded = True
        self.engine.model_path = "/fake/path"
        self.engine.unload()
        self.assertFalse(self.engine.loaded)
        self.assertIsNone(self.engine.model_path)


# ═══════════════════════════════════════════════════════════════
# TEST: ConversationManager
# ═══════════════════════════════════════════════════════════════

class TestConversationManager(unittest.TestCase):

    def setUp(self):
        from llm.engine import ConversationManager
        self.conv = ConversationManager(max_history=50)

    def test_initialization(self):
        self.assertEqual(len(self.conv.messages), 0)
        self.assertEqual(self.conv.max_history, 50)

    def test_add_user_message(self):
        self.conv.add_user_message("Hello")
        self.assertEqual(len(self.conv.messages), 1)
        self.assertEqual(self.conv.messages[0].role, "user")
        self.assertEqual(self.conv.messages[0].content, "Hello")

    def test_add_assistant_message(self):
        self.conv.add_assistant_message("Hi there!")
        self.assertEqual(len(self.conv.messages), 1)
        self.assertEqual(self.conv.messages[0].role, "assistant")
        self.assertEqual(self.conv.messages[0].content, "Hi there!")

    def test_add_tool_result(self):
        self.conv.add_tool_result("execute_python", "Success")
        self.assertEqual(len(self.conv.messages), 1)
        self.assertEqual(self.conv.messages[0].role, "tool")
        self.assertEqual(self.conv.messages[0].tool_name, "execute_python")

    def test_trim_max_history(self):
        for i in range(100):
            self.conv.add_user_message(f"Message {i}")
        self.assertLessEqual(len(self.conv.messages), self.conv.max_history)

    def test_clear(self):
        self.conv.add_user_message("Hello")
        self.conv.add_assistant_message("Hi")
        self.conv.clear()
        self.assertEqual(len(self.conv.messages), 0)

    def test_get_chat_messages_contains_system(self):
        self.conv.add_user_message("Hello")
        msgs = self.conv.get_chat_messages()
        self.assertGreater(len(msgs), 0)
        self.assertEqual(msgs[0]["role"], "system")

    def test_get_chat_messages_contains_user_message(self):
        self.conv.add_user_message("Test message")
        msgs = self.conv.get_chat_messages()
        roles = [m["role"] for m in msgs]
        self.assertIn("user", roles)

    def test_system_prompt_has_required_sections(self):
        prompt = self.conv.system_prompt
        self.assertIsNotNone(prompt)
        self.assertGreater(len(prompt), 100)

    def test_save_and_load(self):
        self.conv.add_user_message("Save me")
        self.conv.add_assistant_message("Saved!")

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        try:
            self.conv.save(path)
            self.assertTrue(os.path.exists(path))

            from llm.engine import ConversationManager
            conv2 = ConversationManager()
            conv2.load(path)
            self.assertEqual(len(conv2.messages), 2)
            self.assertEqual(conv2.messages[0].content, "Save me")
            self.assertEqual(conv2.messages[1].content, "Saved!")
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_load_nonexistent_path(self):
        self.conv.load("/nonexistent/path.json")
        self.assertEqual(len(self.conv.messages), 0)

    def test_messages_have_timestamps(self):
        self.conv.add_user_message("Time test")
        self.assertGreater(self.conv.messages[0].timestamp, 0)

    def test_add_multiple_messages(self):
        self.conv.add_user_message("Q1")
        self.conv.add_assistant_message("A1")
        self.conv.add_user_message("Q2")
        self.conv.add_assistant_message("A2")
        self.assertEqual(len(self.conv.messages), 4)

    def test_estimate_tokens_short(self):
        tokens = self.conv._estimate_tokens("Hello, world!")
        self.assertGreater(tokens, 0)

    def test_estimate_tokens_empty(self):
        tokens = self.conv._estimate_tokens("")
        self.assertGreaterEqual(tokens, 1)


# ═══════════════════════════════════════════════════════════════
# TEST: parse_tool_calls
# ═══════════════════════════════════════════════════════════════

class TestParseToolCalls(unittest.TestCase):

    def test_fence_format(self):
        from llm.engine import parse_tool_calls
        text = 'I will execute:\n```run_python\n{"code": "print(1)"}\n```'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "run_python")
        self.assertEqual(calls[0]["params"]["code"], "print(1)")

    def test_xml_format(self):
        from llm.engine import parse_tool_calls
        text = '<tool name="run_python">{"code": "print(2)"}</tool>'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "run_python")
        self.assertEqual(calls[0]["params"]["code"], "print(2)")

    def test_bracket_format(self):
        from llm.engine import parse_tool_calls
        text = '[TOOL: run_python] {"code": "print(3)"}'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "run_python")

    def test_all_three_formats_together(self):
        from llm.engine import parse_tool_calls
        text = """
Fence:
```run_python
{"code": "print(1)"}
```
XML: <tool name="executar_comando">{"command": "echo 2"}</tool>
Bracket: [TOOL: pesquisar_web] {"query": "test"}
        """
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 3)

    def test_invalid_tool_name_ignored(self):
        from llm.engine import parse_tool_calls
        text = '```nonexistent_tool\n{"key": "value"}\n```'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 0)

    def test_invalid_json_ignored(self):
        from llm.engine import parse_tool_calls
        text = '```execute_python\n{invalid json}\n```'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 0)

    def test_no_tool_calls(self):
        from llm.engine import parse_tool_calls
        text = "Just a normal response without any tool calls."
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 0)

    def test_empty_text(self):
        from llm.engine import parse_tool_calls
        calls = parse_tool_calls("")
        self.assertEqual(len(calls), 0)


# ═══════════════════════════════════════════════════════════════
# TEST: AIAgent (lightweight - no heavy operations)
# ═══════════════════════════════════════════════════════════════

class TestAIAgent(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from llm.engine import AIAgent
        cls.agent = AIAgent()

    def test_initialization(self):
        self.assertIsNotNone(self.agent)
        self.assertIsNotNone(self.agent.llm)
        self.assertIsNotNone(self.agent.conversation)
        from core import config
        self.assertEqual(self.agent.max_tool_rounds, config.FUNCTION_CALLING_MAX_ROUNDS)
        self.assertIsInstance(self.agent.multi_agent_mode, bool)

    def test_llm_engine_initialized(self):
        self.assertIsNotNone(self.agent.llm)
        # Pode estar True se houver modelo local, False caso contrário
        self.assertIsInstance(self.agent.llm.loaded, bool)

    def test_conversation_initialized(self):
        self.assertIsNotNone(self.agent.conversation)
        self.assertEqual(len(self.agent.conversation.messages), 0)

    def test_get_status_has_fable5_section(self):
        status = self.agent.get_status()
        self.assertIn("fable5", status)
        fable5 = status["fable5"]
        required = ["function_calling_native", "self_verification",
                     "adversarial_agent", "sandbox", "safety_classifier"]
        for field in required:
            self.assertIn(field, fable5, f"Missing fable5 field: {field}")

    def test_get_status_has_required_fields(self):
        status = self.agent.get_status()
        required = ["model_loaded", "tools_mode", "conversation_length",
                     "tools_count", "multi_agent"]
        for field in required:
            self.assertIn(field, status, f"Missing field: {field}")

    def test_clear_conversation(self):
        self.agent.conversation.add_user_message("Test")
        self.assertEqual(len(self.agent.conversation.messages), 1)
        self.agent.clear_conversation()
        self.assertEqual(len(self.agent.conversation.messages), 0)

    def test_load_model_fails_with_nonexistent(self):
        result = self.agent.load_model("/nonexistent/model.gguf")
        self.assertFalse(result)

    def test_on_callbacks_can_be_set(self):
        calls = []
        self.agent.on_thinking = lambda txt: calls.append(("think", txt))
        self.agent.on_status = lambda txt: calls.append(("status", txt))
        self.assertIsNotNone(self.agent.on_thinking)
        self.assertIsNotNone(self.agent.on_status)

    def test_get_status_includes_ollm_backends(self):
        status = self.agent.get_status()
        self.assertIn("llm_backends", status)

    def test_get_status_includes_learning(self):
        status = self.agent.get_status()
        self.assertIn("learning", status)


# ═══════════════════════════════════════════════════════════════
# TEST: Message dataclass
# ═══════════════════════════════════════════════════════════════

class TestMessage(unittest.TestCase):

    def test_create_user_message(self):
        from llm.engine import Message
        msg = Message(role="user", content="Hello")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Hello")
        self.assertEqual(msg.tool_name, "")
        self.assertGreater(msg.timestamp, 0)

    def test_create_tool_message(self):
        from llm.engine import Message
        msg = Message(role="tool", content="Result", tool_name="execute_python", tool_result="Result")
        self.assertEqual(msg.role, "tool")
        self.assertEqual(msg.tool_name, "execute_python")
        self.assertEqual(msg.tool_result, "Result")

    def test_create_assistant_message(self):
        from llm.engine import Message
        msg = Message(role="assistant", content="Response")
        self.assertEqual(msg.role, "assistant")
        self.assertEqual(msg.content, "Response")


# ═══════════════════════════════════════════════════════════════
# TEST: AIAgent - _has_online_backend
# ═══════════════════════════════════════════════════════════════

class TestAIAgentOnlineBackend(unittest.TestCase):

    def test_no_online_backend_without_keys(self):
        from llm.engine import AIAgent
        agent = AIAgent()
        self.assertFalse(agent._has_online_backend())

    @patch.dict(os.environ, {"GROQ_API_KEY": "test_key"})
    def test_online_backend_available_with_key(self):
        from llm.engine import AIAgent
        agent = AIAgent()
        self.assertTrue(agent._has_online_backend())


# ═══════════════════════════════════════════════════════════════
# TEST: parse_tool_calls - OpenAI <tool_call> format
# ═══════════════════════════════════════════════════════════════

class TestParseToolCallsOpenAI(unittest.TestCase):

    def test_parse_tool_call_openai_format(self):
        from llm.engine import parse_tool_calls
        text = '<tool_call>{"name":"pesquisar_web","arguments":{"query":"ERP system"}}</tool_call>'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "pesquisar_web")
        self.assertEqual(calls[0]["params"]["query"], "ERP system")

    def test_parse_tool_call_openai_format_multiple(self):
        from llm.engine import parse_tool_calls
        text = (
            '<tool_call>{"name":"pesquisar_web","arguments":{"query":"ERP"}}</tool_call>\n'
            '<tool_call>{"name":"obter_wikipedia","arguments":{"query":"open source ERP"}}</tool_call>'
        )
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["tool"], "pesquisar_web")
        self.assertEqual(calls[1]["tool"], "obter_wikipedia")

    def test_parse_tool_call_mixed_formats(self):
        from llm.engine import parse_tool_calls
        text = (
            'Pensamento: vou pesquisar\n'
            '<tool_call>{"name":"pesquisar_web","arguments":{"query":"python erp"}}</tool_call>\n'
            'Depois uso o resultado'
        )
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "pesquisar_web")

    def test_parse_tool_call_invalid_json(self):
        from llm.engine import parse_tool_calls
        text = '<tool_call>{"name": invalid}</tool_call>'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 0)

    def test_parse_tool_call_no_matches(self):
        from llm.engine import parse_tool_calls
        text = 'Resposta normal sem tool calls'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 0)

    def test_process_message_without_model(self):
        from llm.engine import AIAgent
        agent = AIAgent()
        result = agent.process_message("teste")
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
