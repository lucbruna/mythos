"""
╔══════════════════════════════════════════════════════════════╗
║       CODEX HOOKS - Lifecycle Hook System (Clone)           ║
╚══════════════════════════════════════════════════════════════╝

Clone do sistema de hooks do OpenAI Codex:
- SessionStart, PreTool, PostToolUse, PostTaskComplete, UserPromptSubmit
- Permite injetar comportamento em cada estagio do loop
- Plugin-style: hooks podem ser registrados por modulos externos
"""

import time
import logging
from typing import Callable, Dict, List, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger("codex_hooks")


@dataclass
class HookContext:
    """Contexto passado para cada hook."""
    hook_name: str
    agent: Any = None
    turn_id: str = ""
    thread_id: str = ""
    user_input: str = ""
    tool_name: str = ""
    tool_params: Dict = field(default_factory=dict)
    tool_result: Any = None
    response: str = ""
    error: Optional[str] = None
    elapsed: float = 0.0
    metadata: Dict = field(default_factory=dict)


HookFn = Callable[[HookContext], Optional[HookContext]]


class HookRegistry:
    """Registry for lifecycle hooks (clone do sistema de hooks do Codex CLI)."""

    def __init__(self) -> None:
        self._hooks: Dict[str, List[HookFn]] = {
            "session_start": [],
            "session_end": [],
            "user_prompt_submit": [],
            "pre_tool": [],
            "post_tool": [],
            "pre_model": [],
            "post_model": [],
            "pre_turn": [],
            "post_turn": [],
            "post_task_complete": [],
            "on_error": [],
            "on_compaction": [],
        }

    def register(self, hook_name: str, fn: HookFn):
        if hook_name not in self._hooks:
            self._hooks[hook_name] = []
        self._hooks[hook_name].append(fn)

    def unregister(self, hook_name: str, fn: HookFn):
        if hook_name in self._hooks:
            self._hooks[hook_name] = [h for h in self._hooks[hook_name] if h != fn]

    def execute(self, hook_name: str, ctx: HookContext) -> HookContext:
        if hook_name not in self._hooks:
            return ctx
        for hook in self._hooks[hook_name]:
            try:
                result = hook(ctx)
                if result is not None:
                    ctx = result
            except Exception as e:
                logger.error(f"Hook '{hook_name}' error: {e}")
        return ctx

    def list_hooks(self) -> Dict[str, int]:
        return {name: len(fns) for name, fns in self._hooks.items()}


hooks_registry = HookRegistry()


# ─── Hooks utilitarios ──────────────────────────────────

def timing_hook(ctx: HookContext) -> HookContext:
    """Hook que mede tempo de execucao."""
    if ctx.hook_name == "pre_tool":
        ctx.metadata["_start"] = time.time()
    elif ctx.hook_name == "post_tool":
        start = ctx.metadata.pop("_start", None)
        if start:
            ctx.elapsed = time.time() - start
    return ctx


def logging_hook(ctx: HookContext) -> HookContext:
    """Hook que loga eventos importantes."""
    if ctx.hook_name == "pre_tool":
        logger.info(f"Tool call: {ctx.tool_name}")
    elif ctx.hook_name == "post_tool":
        logger.info(f"Tool result: {ctx.tool_name} ({len(str(ctx.tool_result))} chars)")
    elif ctx.hook_name == "on_error":
        logger.error(f"Error: {ctx.error}")
    return ctx


# Hooks de exemplo para integracao com o engine
hooks_registry.register("pre_tool", timing_hook)
hooks_registry.register("post_tool", timing_hook)
hooks_registry.register("pre_tool", logging_hook)
hooks_registry.register("post_tool", logging_hook)
hooks_registry.register("on_error", logging_hook)