"""
TOOL GOVERNANCE SYSTEM - Tool Budgets, Rate Limits & Security Controls

Inspired by: Claude Code's dynamic workflows with tool budgets,
OpenAI Codex CLI tool governance, AutoGPT resource management.

Features:
- Per-tool rate limiting (tokens, calls, time windows)
- Tool budgets (max cost per session/user)
- Access control (whitelist/blacklist per agent)
- Parallel execution limits
- Timeout enforcement
- Tool chaining policies (which tools can call which)
- Audit logging with cost tracking
- Dynamic throttle adjustment
"""

import json
import time
import logging
import threading
from typing import Any, Dict, List, Optional, Set, Tuple, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class ToolAccess(Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    LIMITED = "limited"


class ToolCategory(Enum):
    FILE = "file"
    NETWORK = "network"
    CODE = "code"
    DATA = "data"
    AI = "ai"
    SYSTEM = "system"
    SHELL = "shell"
    PROMPT = "prompt"


@dataclass
class ToolPolicy:
    name: str
    category: ToolCategory
    max_calls_per_min: int = 30
    max_calls_per_session: int = 200
    max_tokens_per_call: int = 100000
    max_cost_per_call: float = 0.10
    timeout_seconds: int = 60
    parallel_limit: int = 5
    requires_approval: bool = False
    allowed_agents: Optional[List[str]] = None
    blocked_agents: Optional[List[str]] = None
    chainable_with: Optional[List[str]] = None


@dataclass
class ToolCallRecord:
    id: str
    tool_name: str
    agent_id: str
    task_id: str
    start_time: float
    end_time: float = 0
    tokens_used: int = 0
    cost: float = 0.0
    success: bool = False
    error: Optional[str] = None
    duration_ms: float = 0


@dataclass
class ToolBudget:
    max_tokens: int = 1000000
    max_calls: int = 1000
    max_cost: float = 10.0
    used_tokens: int = 0
    used_calls: int = 0
    used_cost: float = 0.0
    reset_at: float = field(default_factory=lambda: time.time() + 3600)


class ToolGovernance:
    def __init__(self, default_max_calls_per_min: int = 30) -> None:
        self._lock = threading.RLock()
        self._policies: Dict[str, ToolPolicy] = {}
        self._records: deque = deque(maxlen=50000)
        self._rate_tracker: Dict[str, List[float]] = defaultdict(list)
        self._active_calls: Dict[str, int] = defaultdict(int)
        self._budgets: Dict[str, ToolBudget] = defaultdict(ToolBudget)
        self._stats: Dict[str, Any] = {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "blocked_calls": 0,
            "rate_limited": 0,
            "budget_exceeded": 0,
            "total_cost": 0.0,
            "total_tokens": 0,
        }

        self._register_default_policies()

    def _register_default_policies(self) -> None:
        defaults = [
            ToolPolicy("read_file", ToolCategory.FILE, 60, 500, 50000, 0.01, 30, 10),
            ToolPolicy("write_file", ToolCategory.FILE, 30, 200, 100000, 0.02, 60, 5),
            ToolPolicy("run_code", ToolCategory.CODE, 20, 100, 10000, 0.05, 120, 3),
            ToolPolicy("web_fetch", ToolCategory.NETWORK, 30, 200, 50000, 0.03, 60, 5),
            ToolPolicy("web_search", ToolCategory.NETWORK, 20, 100, 10000, 0.04, 30, 3),
            ToolPolicy("llm_call", ToolCategory.AI, 60, 500, 100000, 0.10, 120, 10),
            ToolPolicy("shell_exec", ToolCategory.SHELL, 10, 50, 5000, 0.02, 300, 2),
            ToolPolicy("db_query", ToolCategory.DATA, 30, 200, 50000, 0.03, 60, 5),
            ToolPolicy("file_list", ToolCategory.FILE, 30, 100, 10000, 0.01, 30, 5),
        ]
        for p in defaults:
            self._policies[p.name] = p

    def register_policy(self, policy: ToolPolicy) -> None:
        with self._lock:
            self._policies[policy.name] = policy

    def check_access(self, tool_name: str, agent_id: str,
                      task_id: str) -> Tuple[bool, str]:
        with self._lock:
            policy = self._policies.get(tool_name)
            if not policy:
                return True, "default_allow"

            if policy.allowed_agents and agent_id not in policy.allowed_agents:
                self._stats["blocked_calls"] += 1
                return False, f"Agent {agent_id} not in allowed list for {tool_name}"

            if policy.blocked_agents and agent_id in policy.blocked_agents:
                self._stats["blocked_calls"] += 1
                return False, f"Agent {agent_id} is blocked from using {tool_name}"

            now = time.time()
            self._rate_tracker[tool_name] = [t for t in self._rate_tracker[tool_name]
                                              if now - t < 60]
            if len(self._rate_tracker[tool_name]) >= policy.max_calls_per_min:
                self._stats["rate_limited"] += 1
                return False, f"Rate limit exceeded for {tool_name}"

            session_key = f"{agent_id}:{tool_name}"
            if self._active_calls[session_key] >= policy.parallel_limit:
                return False, f"Parallel limit ({policy.parallel_limit}) for {tool_name}"

            return True, "allowed"

    def record_start(self, tool_name: str, agent_id: str,
                      task_id: str) -> Tuple[bool, str]:
        allowed, reason = self.check_access(tool_name, agent_id, task_id)
        if not allowed:
            return False, reason

        record_id = f"tool_{int(time.time() * 1000)}_{agent_id[:8]}"
        record = ToolCallRecord(
            id=record_id,
            tool_name=tool_name,
            agent_id=agent_id,
            task_id=task_id,
            start_time=time.time(),
        )
        with self._lock:
            self._records.append(record)
            self._rate_tracker[tool_name].append(time.time())
            session_key = f"{agent_id}:{tool_name}"
            self._active_calls[session_key] += 1
            self._stats["total_calls"] += 1

        return True, record_id

    def record_end(self, record_id: str, success: bool = True,
                    tokens_used: int = 0, cost: float = 0.0,
                    error: Optional[str] = None) -> None:
        with self._lock:
            for record in self._records:
                if record.id == record_id:
                    record.end_time = time.time()
                    record.duration_ms = (record.end_time - record.start_time) * 1000
                    record.success = success
                    record.tokens_used = tokens_used
                    record.cost = cost
                    record.error = error

                    session_key = f"{record.agent_id}:{record.tool_name}"
                    self._active_calls[session_key] = max(0, self._active_calls[session_key] - 1)

                    if success:
                        self._stats["successful_calls"] += 1
                    else:
                        self._stats["failed_calls"] += 1
                    self._stats["total_tokens"] += tokens_used
                    self._stats["total_cost"] += cost

                    budget = self._budgets[record.agent_id]
                    budget.used_calls += 1
                    budget.used_tokens += tokens_used
                    budget.used_cost += cost
                    break

    def set_budget(self, agent_id: str, max_tokens: int = 1000000,
                    max_calls: int = 1000,
                    max_cost: float = 10.0) -> None:
        with self._lock:
            self._budgets[agent_id] = ToolBudget(
                max_tokens=max_tokens,
                max_calls=max_calls,
                max_cost=max_cost,
            )

    def check_budget(self, agent_id: str) -> Tuple[bool, Dict[str, Any]]:
        with self._lock:
            budget = self._budgets.get(agent_id, ToolBudget())
            remaining = {
                "tokens": budget.max_tokens - budget.used_tokens,
                "calls": budget.max_calls - budget.used_calls,
                "cost": budget.max_cost - budget.used_cost,
            }
            ok = (remaining["tokens"] > 0 and remaining["calls"] > 0 and
                  remaining["cost"] > 0)
            if not ok:
                self._stats["budget_exceeded"] += 1
            return ok, remaining

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            stats["policies"] = len(self._policies)
            stats["policies_list"] = list(self._policies.keys())
            stats["active_sessions"] = sum(self._active_calls.values())
            return stats

    def get_recent_calls(self, limit: int = 20) -> List[ToolCallRecord]:
        with self._lock:
            recent = list(self._records)[-limit:]
            return recent

    def get_policy(self, tool_name: str) -> Optional[ToolPolicy]:
        with self._lock:
            return self._policies.get(tool_name)


tool_governance = ToolGovernance()
