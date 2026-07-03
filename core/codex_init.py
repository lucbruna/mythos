"""
╔══════════════════════════════════════════════════════════════╗
║      CODEX INIT - Integration Point for Codex Modules       ║
╚══════════════════════════════════════════════════════════════╝

Ponto de integracao central para todos os modulos inspirados no Codex.
Fornece uma API unificada para o resto do projeto.
"""

import logging
from typing import Dict, Optional, Any

from core.codex_session import codex_session, ThreadStore, Thread, Turn, Item
from core.codex_loop import AgentHarness, LoopConfig, ToolOrchestrator
from core.codex_context import context_compactor, prompt_cache, profile_router
from core.codex_hooks import hooks_registry, HookContext
from core.codex_policy import exec_policy
from core.codex_skills import skills_registry, Skill
from core.codex_orchestrator import agent_spawner, orchestrator_bridge

logger = logging.getLogger("codex_init")


class CodexEngine:
    """Interface unificada para todos os modulos Codex."""

    def __init__(self) -> None:
        self.harness = AgentHarness()
        self.active = True

    def start_session(self, title: str = "Sessao Codex") -> str:
        return self.harness.create_session(title)

    def process(self, user_input: str, model_fn=None, tools: Dict = None) -> str:
        return self.harness.process_turn(user_input, model_fn, tools)

    @property
    def current_thread_id(self):
        return self.harness.thread_id

    def get_session_stats(self) -> Dict:
        return self.harness.get_stats()

    def fork_session(self, title: str = None):
        return self.harness.fork_session(title)

    # ─── Skills ───
    def activate_skill(self, name: str) -> bool:
        return skills_registry.activate(name)

    def deactivate_skill(self, name: str):
        skills_registry.deactivate(name)

    def list_skills(self) -> list:
        return skills_registry.list_all()

    def get_active_instructions(self) -> list:
        return skills_registry.get_active_instructions()

    # ─── Policy ───
    def set_policy_mode(self, mode: str):
        exec_policy.set_mode(mode)

    def check_tool(self, tool_name: str, params: Dict = None) -> Dict:
        return exec_policy.check(tool_name, params)

    # ─── Profile ───
    def set_profile(self, profile: str):
        profile_router.set_profile(profile)

    def get_profile_config(self) -> Dict:
        return profile_router.get_config()

    # ─── Context ───
    def compact_context(self, messages: list) -> list:
        from core.codex_context import context_compactor
        turns = [{"content": m.get("content", ""), "tokens": len(m.get("content", "")) // 4} for m in messages]
        kept, entries = context_compactor.compact(turns)
        if entries:
            summary = "\n".join(f"[Compactado: {e.summary}]" for e in entries)
            return [{"role": "system", "content": summary}] + (messages[-1:] if messages else [])
        return messages

    def get_context_stats(self) -> Dict:
        return {
            "compaction": {
                "total_compacted": context_compactor.get_compaction_stats().get("total_compacted", 0),
                "auto_compact_limit": context_compactor.auto_compact_limit,
            },
            "cache": prompt_cache.stats(),
        }

    # ─── Hooks ───
    def register_hook(self, hook_name: str, fn):
        hooks_registry.register(hook_name, fn)

    # ─── Sub-agents ───
    def spawn_agent(self, name: str, task: str, profile: str = None, parent_id: str = None):
        tree_id = getattr(self, "_tree_id", None)
        if not tree_id:
            tree_id = agent_spawner.create_tree()
            self._tree_id = tree_id
        return agent_spawner.spawn_agent(
            parent_id or tree_id, tree_id, name, task, profile=profile
        )

    def wait_agent(self, agent_id: str, timeout: float = 120):
        tree_id = getattr(self, "_tree_id", None)
        if tree_id:
            return agent_spawner.wait_agent(agent_id, tree_id, timeout)
        return None

    def get_agent_tree_status(self) -> Dict:
        tree_id = getattr(self, "_tree_id", None)
        if tree_id:
            return agent_spawner.get_tree_status(tree_id)
        return {}

    # ─── Status geral ───
    def get_status(self) -> Dict:
        return {
            "session": self.harness.get_stats(),
            "profile": self.get_profile_config(),
            "policy": exec_policy.get_policy_summary(),
            "hooks": hooks_registry.list_hooks(),
            "skills": {
                "total": len(skills_registry.list_all()),
                "active": [s.name for s in skills_registry.get_active()],
            },
            "context": self.get_context_stats(),
            "agents": self.get_agent_tree_status(),
            "active": self.active,
        }


codex_engine = CodexEngine()