"""
╔══════════════════════════════════════════════════════════════╗
║      CODEX LOOP - Agent Harness with Tool Orchestration     ║
╚══════════════════════════════════════════════════════════════╝

Clone do Agent Loop do OpenAI Codex:
- Turn-based loop: user input -> model inference -> tool calls -> result -> loop
- ToolOrchestrator: approval -> sandbox -> execution -> retry-with-escalation
- Stream de eventos (SSE-style) via callbacks
- Auto-compactacao de contexto
- Hooks em cada estagio do loop
"""

import time
import json
import logging
import uuid
from typing import Optional, Callable, Dict, List, Any
from dataclasses import dataclass, field

from core.codex_session import (
    codex_session, ThreadStore, Thread, Turn, Item
)
from core.codex_context import (
    context_compactor, prompt_cache, profile_router, ContextCompactor, PromptCache
)
from core.codex_hooks import (
    hooks_registry, HookRegistry, HookContext
)
from core.codex_policy import (
    exec_policy, ExecPolicy
)
from core.codex_orchestrator import (
    agent_spawner, AgentSpawner, SubAgent
)

logger = logging.getLogger("codex_loop")


@dataclass
class LoopConfig:
    auto_compact_limit: int = 10
    max_iterations_per_turn: int = 25
    tool_timeout: int = 30
    model_timeout: int = 60
    enable_prompt_cache: bool = True
    enable_auto_compact: bool = True
    default_profile: str = "standard"
    track_tokens: bool = True


class ToolOrchestrator:
    """
    Orquestrador de ferramentas (clone do ToolOrchestrator do Codex).
    Implementa: approval check -> sandbox -> execution -> retry-with-escalation.
    """

    def __init__(self, exec_policy: ExecPolicy = None):
        self.policy = exec_policy or exec_policy

    def execute(self, tool_name: str, params: Dict, tool_fn: Callable) -> Dict:
        from core.codex_hooks import HookContext

        ctx = HookContext(hook_name="pre_tool", tool_name=tool_name, tool_params=params)
        ctx = hooks_registry.execute("pre_tool", ctx)

        approval = self.policy.check(tool_name, params)

        if not approval.get("allowed"):
            return {"success": False, "error": approval.get("reason", "Bloqueado pela politica")}

        result = self._execute_with_retry(tool_fn, params, tool_name)

        ctx2 = HookContext(hook_name="post_tool", tool_name=tool_name, tool_result=result)
        hooks_registry.execute("post_tool", ctx2)

        return result

    def _execute_with_retry(self, fn: Callable, params: Dict, name: str) -> Dict:
        max_retries = 2
        for attempt in range(max_retries):
            try:
                result = fn(**params)
                if isinstance(result, dict):
                    return result
                return {"success": True, "result": str(result)}
            except TimeoutError:
                if attempt < max_retries - 1:
                    logger.warning(f"Tool '{name}' timeout, retrying...")
                    time.sleep(1)
                    continue
                return {"success": False, "error": f"Tool '{name}' timed out"}
            except Exception as e:
                if attempt < max_retries - 1 and "memory" in str(e).lower():
                    import gc
                    gc.collect()
                    continue
                return {"success": False, "error": str(e)}
        return {"success": False, "error": "Max retries exceeded"}


class AgentHarness:
    """
    Harness principal do agente (clone do Codex Harness).
    Gerencia o loop: input -> modelo -> ferramentas -> resultado.
    """

    def __init__(
        self,
        config: LoopConfig = None,
        session_store: ThreadStore = None,
        tool_orchestrator: ToolOrchestrator = None,
    ):
        self.config = config or LoopConfig()
        self.session = session_store or codex_session
        self.tool_orchestrator = tool_orchestrator or ToolOrchestrator()
        self._current_thread_id: Optional[str] = None
        self._current_turn_id: Optional[str] = None
        self._iteration_count = 0

        # Callbacks (clone do sistema de eventos do Codex App Server)
        self.on_item: Optional[Callable] = None
        self.on_turn_start: Optional[Callable] = None
        self.on_turn_end: Optional[Callable] = None
        self.on_thinking: Optional[Callable] = None
        self.on_tool_call: Optional[Callable] = None
        self.on_tool_result: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
        self.on_compaction: Optional[Callable] = None
        self.model_fn: Optional[Callable] = None

    def create_session(self, title: str = "Nova sessao Codex") -> str:
        thread = self.session.create_thread(title=title)
        self._current_thread_id = thread.id
        return thread.id

    def load_session(self, thread_id: str):
        self._current_thread_id = thread_id

    @property
    def thread_id(self) -> Optional[str]:
        return self._current_thread_id

    def process_turn(self, user_input: str, model_fn: Callable = None, tools: Dict = None) -> str:
        if model_fn:
            self.model_fn = model_fn
        if not self.model_fn:
            raise ValueError("model_fn nao configurado")

        if not self._current_thread_id:
            self.create_session()

        thread_id = self._current_thread_id
        turn = Turn(thread_id=thread_id, user_input=user_input)
        self._current_turn_id = turn.id
        self._iteration_count = 0

        # Evento de inicio de turn
        if self.on_turn_start:
            self.on_turn_start(turn)

        # Item: mensagem do usuario
        user_item = Item(
            turn_id=turn.id, thread_id=thread_id,
            type="message", role="user", content=user_input,
        )
        self.session.add_item(turn.id, thread_id, user_item)
        if self.on_item:
            self.on_item(user_item)

        # Contexto inicial
        messages = self._build_messages(user_input)

        # ─── Loop principal (iteracoes dentro do turn) ───
        while self._iteration_count < self.config.max_iterations_per_turn:
            self._iteration_count += 1

            # Check auto-compact
            if self.config.enable_auto_compact:
                ctx_tokens = self._estimate_tokens(messages)
                if context_compactor.should_compact(len(messages), ctx_tokens):
                    messages = self._compact_context(messages)

            # Model inference
            response = self._call_model(messages)
            if not response:
                break

            # Parse tool calls
            tool_calls = self._parse_tool_calls(response)
            if not tool_calls:
                # Resposta final do agente
                turn.assistant_response = response
                turn.finished_at = time.time()
                turn.status = "completed"

                resp_item = Item(
                    turn_id=turn.id, thread_id=thread_id,
                    type="message", role="agent", content=response,
                )
                self.session.add_item(turn.id, thread_id, resp_item)
                if self.on_item:
                    self.on_item(resp_item)

                self.session.add_turn(thread_id, turn)

                if self.on_turn_end:
                    self.on_turn_end(turn)

                return response

            # Execute tool calls
            for tc in tool_calls:
                tc_item = Item(
                    turn_id=turn.id, thread_id=thread_id,
                    type="tool_call", role="tool",
                    content=json.dumps(tc), metadata={"tool": tc["name"]},
                )
                self.session.add_item(turn.id, thread_id, tc_item)
                if self.on_item:
                    self.on_item(tc_item)

                if self.on_tool_call:
                    self.on_tool_call(tc["name"], tc.get("params", {}))

                result = self._execute_tool(tc, tools or {})
                tc_item.status = "completed"
                tc_item.content = json.dumps(result)

                tr_item = Item(
                    turn_id=turn.id, thread_id=thread_id,
                    type="tool_result", role="tool",
                    content=json.dumps(result),
                    metadata={"tool": tc["name"], "success": result.get("success", False)},
                    parent_id=tc_item.id,
                )
                self.session.add_item(turn.id, thread_id, tr_item)
                if self.on_item:
                    self.on_item(tr_item)

                if self.on_tool_result:
                    self.on_tool_result(tc["name"], result)

                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": json.dumps(result),
                })

        # Timeout / max iterations
        turn.finished_at = time.time()
        turn.status = "failed"
        turn.error = f"Max iterations ({self.config.max_iterations_per_turn}) reached"
        self.session.add_turn(thread_id, turn)

        fallback = "Nao foi possivel completar a requisicao dentro do limite de iteracoes."
        if self.on_error:
            self.on_error(turn.error)

        return fallback

    def _build_messages(self, user_input: str) -> List[Dict]:
        messages = []
        thread = self.session.get_thread(self._current_thread_id)
        if thread:
            for turn in thread.turns:
                if turn.user_input:
                    messages.append({"role": "user", "content": turn.user_input})
                if turn.assistant_response:
                    messages.append({"role": "assistant", "content": turn.assistant_response})
        messages.append({"role": "user", "content": user_input})
        return messages

    def _call_model(self, messages: List[Dict]) -> Optional[str]:
        if self.on_thinking:
            self.on_thinking("Processando...")

        # Check cache
        if self.config.enable_prompt_cache:
            cached = prompt_cache.get("", messages)
            if cached:
                return cached

        try:
            result = self.model_fn(messages)
            if result and self.config.enable_prompt_cache:
                prompt_cache.set("", messages, result)
            return result
        except Exception as e:
            logger.error(f"Model call failed: {e}")
            if self.on_error:
                self.on_error(f"Erro no modelo: {e}")
            return None

    def _parse_tool_calls(self, response: str) -> List[Dict]:
        """Parse tool calls da resposta do modelo."""
        tool_calls = []
        try:
            data = json.loads(response)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "tool" in item:
                        tool_calls.append({"name": item["tool"], "params": item.get("params", {})})
            elif isinstance(data, dict):
                if "tool" in data:
                    tool_calls.append({"name": data["tool"], "params": data.get("params", {})})
                elif "tools" in data:
                    for t in data["tools"]:
                        if isinstance(t, dict) and "name" in t:
                            tool_calls.append({"name": t["name"], "params": t.get("params", {})})
        except (json.JSONDecodeError, TypeError):
            logger.warning("except (json.JSONDecodeError, TypeError) suppressed", exc_info=True)
        return tool_calls

    def _execute_tool(self, tc: Dict, tools: Dict) -> Dict:
        name = tc.get("name", "")
        params = tc.get("params", {})
        tool_fn = tools.get(name)
        if not tool_fn:
            return {"success": False, "error": f"Tool '{name}' nao encontrada"}
        return self.tool_orchestrator.execute(name, params, tool_fn)

    def _compact_context(self, messages: List[Dict]) -> List[Dict]:
        turns_for_compact = [
            {"content": m.get("content", ""), "tokens": len(m.get("content", "")) // 4}
            for m in messages[:-1]
        ]
        kept, entries = context_compactor.compact(turns_for_compact)
        if entries:
            summary_text = "\n".join(
                f"[Contexto compactado: {e.summary}]" for e in entries
            )
            compacted = [{"role": "system", "content": summary_text}]
            if messages:
                compacted.append(messages[-1])
            if self.on_compaction:
                self.on_compaction({"original": len(messages), "compacted": len(compacted)})
            return compacted
        return messages

    def _estimate_tokens(self, messages: List[Dict]) -> int:
        return sum(len(m.get("content", "")) for m in messages) // 4

    def get_stats(self) -> Dict:
        thread_id = self._current_thread_id
        if thread_id:
            return self.session.get_thread_stats(thread_id)
        return {}

    def fork_session(self, title: str = None) -> Optional[str]:
        if not self._current_thread_id:
            return None
        forked = self.session.fork_thread(self._current_thread_id, title)
        if forked:
            self._current_thread_id = forked.id
            return forked.id
        return None