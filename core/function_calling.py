"""
╔══════════════════════════════════════════════════════════════╗
║         FUNCTION CALLING NATIVO - Fable 5 Style              ║
╚══════════════════════════════════════════════════════════════╝

Substitui o regex parser (parse_tool_calls) pelo function calling
nativo do llama-cpp-python. Usa o parâmetro `tools` do 
create_chat_completion + grammar para saída 100% confiável.
"""

import json
import logging
logger = logging.getLogger(__name__)
import time
from typing import Optional, Callable
from core import config
from tools.tools import TOOLS, call_tool, get_tools_schema


TOOL_SCHEMAS = get_tools_schema()
TOOL_NAMES = list(TOOLS.keys())


def call_function(tool_name: str, arguments: dict) -> dict:
    """Executa uma tool pelo nome, com registro de métricas."""
    start = time.time()
    result = call_tool(tool_name, **arguments)
    elapsed = time.time() - start
    result["_tool_name"] = tool_name
    result["_duration"] = round(elapsed, 3)
    return result


class FunctionCallingEngine:
    """Gerencia function calling nativo com suporte a grammar.

    O llama-cpp-python (>=0.3.1) suporta nativamente:
    - tools: lista de schemas OpenAI-compatível
    - tool_choice: "auto", "none", ou {"type": "function", "function": {"name": "..."}}
    - response_format: {"type": "json_object"} para structured output
    - grammar: LlamaGrammar para controle preciso de saída
    """

    def __init__(self, llm_engine=None) -> None:
        self.llm = llm_engine
        self._grammar_cache = {}
        self._stats = {
            "native_calls": 0,
            "regex_fallback": 0,
            "grammar_calls": 0,
            "tool_executions": 0,
            "errors": 0,
        }

    def set_llm(self, llm_engine):
        self.llm = llm_engine

    def process_with_tools(
        self,
        messages: list,
        tool_choice: str = "auto",
        max_tokens: int = None,
        temperature: float = None,
        stream: bool = False,
        on_token: Callable = None,
        on_tool_call: Callable = None,
        on_tool_result: Callable = None,
        max_tool_rounds: int = 5,
        force_json: bool = False,
        use_grammar: bool = True,
    ) -> str:
        """Processa mensagens com function calling nativo.

        Args:
            messages: Lista de mensagens no formato OpenAI
            tool_choice: "auto", "none", ou tool específica
            force_json: Se True, usa response_format json_object
            use_grammar: Se True, usa grammar para tool calls

        Returns:
            str: Resposta final processada
        """
        if not self.llm or not self.llm.loaded:
            return "❌ Modelo não carregado."

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature if temperature is not None else config.MODEL_TEMPERATURE

        final_response = ""
        tool_rounds = 0

        kwargs = dict(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.MODEL_TOP_P,
            top_k=config.MODEL_TOP_K,
            repeat_penalty=config.MODEL_REPEAT_PENALTY,
            stream=stream,
        )

        # response_format para JSON estruturado
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}

        while tool_rounds < max_tool_rounds:
            tool_rounds += 1

            # Tenta function calling nativo primeiro
            if config.FUNCTION_CALLING_NATIVE:
                try:
                    kwargs["tools"] = TOOL_SCHEMAS
                    kwargs["tool_choice"] = tool_choice

                    if stream:
                        response_text, tool_calls = self._chat_stream_with_tools(
                            messages, on_token, **kwargs
                        )
                    else:
                        response_text, tool_calls = self._chat_with_tools(
                            messages, **kwargs
                        )

                    self._stats["native_calls"] += 1

                except Exception as e:
                    self._stats["errors"] += 1
                    self._stats["regex_fallback"] += 1
                    # Fallback: regex parsing
                    if stream:
                        response_text = ""
                        for token in self.llm.chat_stream(messages, max_tokens, temperature):
                            response_text += token
                            if on_token:
                                on_token(token)
                    else:
                        response_text = self.llm.chat(messages, max_tokens, temperature)
                    from llm.engine import parse_tool_calls
                    tool_calls_list = parse_tool_calls(response_text)
                    tool_calls = []
                    for tc in tool_calls_list:
                        tool_calls.append({
                            "type": "function",
                            "function": {
                                "name": tc["tool"],
                                "arguments": json.dumps(tc["params"]),
                            },
                        })
            else:
                # Regex fallback
                self._stats["regex_fallback"] += 1
                if stream:
                    response_text = ""
                    for token in self.llm.chat_stream(messages, max_tokens, temperature):
                        response_text += token
                        if on_token:
                            on_token(token)
                else:
                    response_text = self.llm.chat(messages, max_tokens, temperature)

                from llm.engine import parse_tool_calls
                tool_calls_list = parse_tool_calls(response_text)
                tool_calls = []
                for tc in tool_calls_list:
                    tool_calls.append({
                        "type": "function",
                        "function": {
                            "name": tc["tool"],
                            "arguments": json.dumps(tc["params"]),
                        },
                    })

            if stream:
                final_response = response_text
            else:
                final_response = response_text

            if not tool_calls:
                break

            # Executa tools
            for tc in tool_calls:
                func = tc.get("function", tc)
                name = func.get("name", "")
                try:
                    args = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}

                if on_tool_call:
                    on_tool_call(name, args)

                result = call_function(name, args)
                result_str = json.dumps(result, ensure_ascii=False, indent=2)[:2000]

                if on_tool_result:
                    on_tool_result(name, result_str)

                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tc],
                })
                messages.append({
                    "role": "tool",
                    "content": result_str,
                    "name": name,
                    "tool_call_id": tc.get("id", name),
                })

                self._stats["tool_executions"] += 1

            # Remove tools/tool_choice para próximo round (já tem histórico tool)
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)

        else:
            # Esgotou rounds: gera resposta final sem tools
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            kwargs.pop("response_format", None)
            if stream:
                final_response = ""
                for token in self.llm.chat_stream(messages, max_tokens, temperature):
                    final_response += token
                    if on_token:
                        on_token(token)
            else:
                final_response = self.llm.chat(messages, max_tokens, temperature)

        return final_response

    def _safe_messages(self, messages: list) -> list:
        safe = []
        pending = ""
        for m in messages:
            if m.get("role") == "system":
                pending += f"[System]: {m['content']}\n"
            elif pending and m.get("role") == "user":
                safe.append({"role": "user", "content": pending + m["content"]})
                pending = ""
            else:
                safe.append(m)
        if pending and safe:
            safe[-1]["content"] += "\n" + pending
        return safe

    def _chat_with_tools(self, messages: list, **kwargs) -> tuple:
        """Chat completion nativo com tools, retorna (texto, tool_calls)."""
        response = self.llm.model.create_chat_completion(
            messages=self._safe_messages(messages),
            **{k: v for k, v in kwargs.items() if k != "stream"},
        )
        msg = response["choices"][0]["message"]
        text = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])
        return text or "", tool_calls or []

    def _chat_stream_with_tools(self, messages: list, on_token: Callable, **kwargs) -> tuple:
        """Streaming chat completion nativo com tools."""
        stream_kwargs = {k: v for k, v in kwargs.items()}
        stream_kwargs["stream"] = True
        full_text = ""
        tool_calls = []

        for chunk in self.llm.model.create_chat_completion(
            messages=self._safe_messages(messages), **stream_kwargs
        ):
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                full_text += content
                if on_token:
                    on_token(content)

            tc_delta = delta.get("tool_calls", [])
            if tc_delta:
                for tc in tc_delta:
                    idx = tc.get("index", 0)
                    while len(tool_calls) <= idx:
                        tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        tool_calls[idx]["id"] += tc["id"]
                    if tc.get("function", {}).get("name"):
                        tool_calls[idx]["function"]["name"] += tc["function"]["name"]
                    if tc.get("function", {}).get("arguments"):
                        tool_calls[idx]["function"]["arguments"] += tc["function"]["arguments"]

        return full_text, tool_calls

    def generate_json(self, messages: list, schema_description: str = None, **kwargs) -> dict:
        """Gera resposta JSON estruturada usando response_format.

        Equivalente ao structured output do Fable 5 / OpenAI.
        """
        kwargs["force_json"] = True
        kwargs["max_tool_rounds"] = 1
        kwargs["tool_choice"] = "none"
        text = self.process_with_tools(messages, **kwargs)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Tenta extrair JSON de resposta
            import re
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    logger.warning("except json.JSONDecodeError suppressed", exc_info=True)
            return {"error": "Failed to parse JSON", "raw": text[:500]}

    def get_stats(self) -> dict:
        return dict(self._stats)


# ─── Global Singleton ─────────────────────────────────────────
function_calling = FunctionCallingEngine()