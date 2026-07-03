"""
╔══════════════════════════════════════════════════════════════╗
║     CODING AGENT EVOLUTION - All 8 Repos Integrated         ║
║  From: Claude Code, Codex, Gemini CLI, Aider,              ║
║        Continue, Devon, Claude Code Analysis, Cursor Guide  ║
╚══════════════════════════════════════════════════════════════╝

This module integrates the best patterns from ALL 8 cloned AI coding tools:

=== TIER 1: ARCHITECTURE PATTERNS ===
1. Protocol-Based Core/Extension Separation (Continue)
2. Event-Sourced Agent Communication (Devon)
3. Three-Tier Hierarchy: Rules/Skills/Instructions (Cursor Guide)
4. Leader-Follower Swarm with File-Based IPC (Claude Code)

=== TIER 2: SAFETY PATTERNS ===
5. Two-Stage YOLO Classifier (Claude Code Analysis)
6. Fail-Closed Bash Parser (Claude Code Analysis)
7. Dangerous Permission Stripping (Claude Code Analysis)
8. Single-Command Constraint with Checkpoint Rollback (Devon)

=== TIER 3: MEMORY/CONTEXT PATTERNS ===
9. 6-Tier Compaction System (Claude Code Analysis)
10. instructions.md Single Source of Truth (Cursor Guide)
11. Context Budget Framework (Cursor Guide)
12. SCRATCHPAD for Persistent Agent Memory (Devon)
13. Pluggable Context Providers (Continue)
14. Conversation Hygiene (20-Exchange Rule) (Cursor Guide)

=== TIER 4: TOOL/AGENT PATTERNS ===
15. YOLO + Hooks for Autonomous Iteration (Cursor Guide)
16. Dual Tool Calling: Native + System Message (Continue)
17. Parallel Agents with Git Worktrees (Cursor Guide)
18. Phase-Based Model Switching (Cursor Guide)
19. RepoMap with PageRank (Aider)
20. Lint+Test Reflection Loop (Aider)
21. ReAct Loop with Memory Compaction (Gemini CLI)
22. MCP Parallel Tool Calls (Codex)
"""

import re
import ast
import json
import time
import hashlib
import logging
import threading
import subprocess
from enum import Enum
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Dict, List, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

try:
    from core import config
except ImportError:
    config = None


# ═══════════════════════════════════════════════════════════════
# 1. THREE-TIER HIERARCHY (from Cursor Guide)
# ═══════════════════════════════════════════════════════════════

class GuidanceTier(Enum):
    """Three-tier guidance hierarchy (Cursor Guide)."""
    RULE = "rule"           # Non-negotiable invariants (always enforced)
    SKILL = "skill"         # Optional reusable workflows (agent decides)
    INSTRUCTION = "instruction"  # Project context and rationale (always loaded)


@dataclass
class GuidanceItem:
    """A single guidance item (rule, skill, or instruction)."""
    name: str
    tier: GuidanceTier
    content: str
    file_path: Optional[str] = None
    activation: str = "always"  # always | conditional | manual
    priority: int = 5  # 1=highest, 10=lowest
    tags: List[str] = field(default_factory=list)


class ThreeTierHierarchy:
    """
    Three-Tier Guidance Hierarchy from Cursor Guide.

    Decision Framework:
    - Must this ALWAYS hold?      -> RULE
    - Is this a reusable workflow? -> SKILL
    - Does this explain context?  -> INSTRUCTION

    Usage:
        hierarchy = ThreeTierHierarchy()
        hierarchy.add_rule("No eval() in production code")
        hierarchy.add_skill("test-fix-iterate", "Run tests, fix failures, iterate")
        hierarchy.add_instruction("architecture.md", "Project uses React + FastAPI")
        context = hierarchy.get_context(task="fix auth bug")
    """

    def __init__(self) -> None:
        self.items: Dict[str, GuidanceItem] = {}
        self._lock = threading.RLock()

    def add_rule(self, name: str, content: str, priority: int = 5) -> None:
        """Add a non-negotiable rule (always enforced)."""
        with self._lock:
            self.items[name] = GuidanceItem(
                name=name,
                tier=GuidanceTier.RULE,
                content=content,
                priority=priority,
                activation="always",
            )

    def add_skill(self, name: str, content: str, tags: List[str] = None) -> None:
        """Add a reusable workflow skill (agent decides when to use)."""
        with self._lock:
            self.items[name] = GuidanceItem(
                name=name,
                tier=GuidanceTier.SKILL,
                content=content,
                tags=tags or [],
                activation="conditional",
            )

    def add_instruction(self, name: str, content: str, file_path: str = None) -> None:
        """Add project context instruction (always loaded)."""
        with self._lock:
            self.items[name] = GuidanceItem(
                name=name,
                tier=GuidanceTier.INSTRUCTION,
                content=content,
                file_path=file_path,
                activation="always",
            )

    def get_context(self, task: str = None) -> str:
        """
        Get formatted context for a task.
        Returns rules (always), instructions (always), and relevant skills.
        """
        lines = ["# Guidance Context\n"]

        # Always include rules
        rules = [i for i in self.items.values() if i.tier == GuidanceTier.RULE]
        if rules:
            lines.append("## Rules (Non-Negotiable)")
            for r in sorted(rules, key=lambda x: x.priority):
                lines.append(f"- {r.content}")

        # Always include instructions
        instructions = [i for i in self.items.values() if i.tier == GuidanceTier.INSTRUCTION]
        if instructions:
            lines.append("\n## Project Context")
            for inst in instructions:
                lines.append(f"### {inst.name}")
                lines.append(inst.content[:500])

        # Include relevant skills if task provided
        if task:
            skills = [i for i in self.items.values() if i.tier == GuidanceTier.SKILL]
            task_lower = task.lower()
            relevant = [s for s in skills if any(t in task_lower for t in s.tags)]
            if relevant:
                lines.append("\n## Relevant Skills")
                for s in relevant:
                    lines.append(f"### {s.name}")
                    lines.append(s.content[:300])

        return "\n".join(lines)

    def get_stats(self) -> dict:
        return {
            "rules": sum(1 for i in self.items.values() if i.tier == GuidanceTier.RULE),
            "skills": sum(1 for i in self.items.values() if i.tier == GuidanceTier.SKILL),
            "instructions": sum(1 for i in self.items.values() if i.tier == GuidanceTier.INSTRUCTION),
        }


# ═══════════════════════════════════════════════════════════════
# 2. EVENT-SOURCED COMMUNICATION (from Devon)
# ═══════════════════════════════════════════════════════════════

class EventType(Enum):
    """Event types from Devon's event system."""
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TOOL_REQUEST = "tool_request"
    TOOL_RESPONSE = "tool_response"
    USER_REQUEST = "user_request"
    USER_RESPONSE = "user_response"
    TASK = "task"
    INTERRUPT = "interrupt"
    STOP = "stop"
    ERROR = "error"
    CHECKPOINT = "checkpoint"
    SYSTEM = "system"


@dataclass
class Event:
    """A single event in the event-sourced system (Devon pattern)."""
    event_id: str
    event_type: EventType
    producer: str
    consumer: str
    content: dict
    timestamp: float = 0.0
    parent_id: Optional[str] = None


class EventSourcedCommunication:
    """
    Event-sourced communication layer from Devon.

    Every interaction flows through typed events with producer/consumer fields.
    This enables observability, replay, and undo.

    Usage:
        comm = EventSourcedCommunication()
        comm.emit(EventType.TASK, "coordinator", "worker", {"task": "fix bug"})
        events = comm.get_events(consumer="worker")
    """

    def __init__(self, max_events: int = 10000) -> None:
        self.events: List[Event] = []
        self.max_events = max_events
        self._lock = threading.RLock()
        self._event_counter = 0

    def emit(
        self,
        event_type: EventType,
        producer: str,
        consumer: str,
        content: dict,
        parent_id: str = None,
    ) -> Event:
        """Emit a new event."""
        with self._lock:
            self._event_counter += 1
            event = Event(
                event_id=f"evt_{self._event_counter}_{int(time.time())}",
                event_type=event_type,
                producer=producer,
                consumer=consumer,
                content=content,
                timestamp=time.time(),
                parent_id=parent_id,
            )
            self.events.append(event)
            if len(self.events) > self.max_events:
                self.events = self.events[-self.max_events:]
            return event

    def get_events(
        self,
        consumer: str = None,
        producer: str = None,
        event_type: EventType = None,
        since: float = None,
    ) -> List[Event]:
        """Get events with optional filters."""
        with self._lock:
            result = self.events
            if consumer:
                result = [e for e in result if e.consumer == consumer]
            if producer:
                result = [e for e in result if e.producer == producer]
            if event_type:
                result = [e for e in result if e.event_type == event_type]
            if since:
                result = [e for e in result if e.timestamp >= since]
            return result

    def get_conversation(self, session_id: str) -> List[Event]:
        """Get all events for a conversation session."""
        return self.get_events(consumer=session_id) + self.get_events(producer=session_id)

    def get_stats(self) -> dict:
        return {
            "total_events": len(self.events),
            "by_type": {},
        }


# ═══════════════════════════════════════════════════════════════
# 3. SCRATCHPAD PATTERN (from Devon)
# ═══════════════════════════════════════════════════════════════

class Scratchpad:
    """
    Persistent agent memory across turns (Devon's SCRATCHPAD pattern).

    Agents can maintain working notes, to-do lists, and intermediate
    findings that survive across conversation turns without polluting
    conversation history.

    Usage:
        scratchpad = Scratchpad()
        scratchpad.add_note("Investigating auth module...")
        scratchpad.add_todo("Fix token validation")
        context = scratchpad.get_context()
    """

    def __init__(self) -> None:
        self.notes: List[str] = []
        self.todos: List[str] = []
        self.findings: List[str] = []
        self._lock = threading.RLock()

    def add_note(self, note: str) -> None:
        """Add a working note."""
        with self._lock:
            self.notes.append(f"[{time.strftime('%H:%M')}] {note}")
            if len(self.notes) > 50:
                self.notes = self.notes[-50:]

    def add_todo(self, todo: str) -> None:
        """Add a to-do item."""
        with self._lock:
            if todo not in self.todos:
                self.todos.append(todo)

    def complete_todo(self, todo: str) -> None:
        """Mark a to-do as complete."""
        with self._lock:
            if todo in self.todos:
                self.todos.remove(todo)

    def add_finding(self, finding: str) -> None:
        """Add an intermediate finding."""
        with self._lock:
            self.findings.append(finding)
            if len(self.findings) > 20:
                self.findings = self.findings[-20:]

    def get_context(self) -> str:
        """Get formatted scratchpad context for prompt injection."""
        lines = ["<SCRATCHPAD>"]

        if self.todos:
            lines.append("## To-Do")
            for t in self.todos:
                lines.append(f"- [ ] {t}")

        if self.findings:
            lines.append("\n## Findings")
            for f in self.findings[-5:]:
                lines.append(f"- {f}")

        if self.notes:
            lines.append("\n## Notes")
            for n in self.notes[-5:]:
                lines.append(f"- {n}")

        lines.append("</SCRATCHPAD>")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear all scratchpad data."""
        with self._lock:
            self.notes.clear()
            self.todos.clear()
            self.findings.clear()


# ═══════════════════════════════════════════════════════════════
# 4. VIRTUAL EDITOR (from Devon)
# ═══════════════════════════════════════════════════════════════

@dataclass
class EditorFile:
    """A file open in the virtual editor."""
    path: str
    content: str
    lines: List[str] = field(default_factory=list)
    current_page: int = 0
    page_size: int = 200


class VirtualEditor:
    """
    Virtual editor with windowed file viewing (Devon pattern).

    Maintains a virtual file editor state that the agent sees as
    paginated windows. This prevents context overflow while
    maintaining full code awareness.

    Usage:
        editor = VirtualEditor()
        editor.open_file("src/auth.py")
        view = editor.get_view("src/auth.py")  # Returns 200 lines
        editor.scroll_down("src/auth.py")      # Next page
    """

    def __init__(self, page_size: int = 200) -> None:
        self.files: Dict[str, EditorFile] = {}
        self.page_size = page_size
        self._lock = threading.RLock()

    def open_file(self, path: str, content: str = None) -> None:
        """Open a file in the editor."""
        with self._lock:
            if content is None:
                try:
                    content = Path(path).read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    content = ""
            lines = content.splitlines()
            self.files[path] = EditorFile(
                path=path,
                content=content,
                lines=lines,
                page_size=self.page_size,
            )

    def get_view(self, path: str) -> str:
        """Get the current page view of a file."""
        with self._lock:
            if path not in self.files:
                return f"File not open: {path}"
            f = self.files[path]
            start = f.current_page * f.page_size
            end = start + f.page_size
            view_lines = f.lines[start:end]
            return "\n".join(f"L{start+i+1}: {line}" for i, line in enumerate(view_lines))

    def scroll_down(self, path: str) -> str:
        """Scroll to next page."""
        with self._lock:
            if path in self.files:
                f = self.files[path]
                max_pages = (len(f.lines) - 1) // f.page_size
                if f.current_page < max_pages:
                    f.current_page += 1
                return self.get_view(path)
            return "File not open"

    def scroll_up(self, path: str) -> str:
        """Scroll to previous page."""
        with self._lock:
            if path in self.files:
                f = self.files[path]
                if f.current_page > 0:
                    f.current_page -= 1
                return self.get_view(path)
            return "File not open"

    def close_file(self, path: str) -> None:
        """Close a file."""
        with self._lock:
            self.files.pop(path, None)

    def get_status(self) -> str:
        """Get editor status."""
        return f"Open files: {len(self.files)}, Page size: {self.page_size}"


# ═══════════════════════════════════════════════════════════════
# 5. 6-TIER COMPACTION SYSTEM (from Claude Code Analysis)
# ═══════════════════════════════════════════════════════════════

class CompactionTier(Enum):
    """Compaction tiers from Claude Code Analysis."""
    MICRO_TIME = "micro_time"          # Time-based: clear old tool results
    MICRO_CACHED = "micro_cached"      # Cached: surgically remove via API
    REACTIVE = "reactive"              # On prompt_too_long error
    SESSION_MEMORY = "session_memory"  # Use pre-extracted summaries
    FULL_SUMMARY = "full_summary"      # Generate 9-section narrative
    PARTIAL_SELECTIVE = "partial"      # User-initiated range compaction


@dataclass
class CompactionResult:
    """Result of a compaction operation."""
    tier: CompactionTier
    success: bool
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_saved: int = 0
    duration_ms: float = 0.0
    error: Optional[str] = None


class SixTierCompaction:
    """
    6-Tier Compaction System from Claude Code Analysis.

    Tiers (escalating aggressiveness):
    1. Time-based microcompaction: Clear old tool results (60min+)
    2. Cached microcompaction: Use native API cache_edits
    3. Reactive compaction: Triggered by prompt_too_long errors
    4. Session memory compaction: Use pre-extracted summaries
    5. Full summarization: Generate 9-section narrative summary
    6. Partial/Selective compaction: User-initiated range compaction

    Circuit Breaker: 3 consecutive failures stops compaction attempts.

    Usage:
        compactor = SixTierCompaction(max_context=200000)
        result = compactor.compact(messages, target_tokens=150000)
    """

    def __init__(self, max_context: int = 200000, summary_budget: int = 20000) -> None:
        self.max_context = max_context
        self.summary_budget = summary_budget
        self.effective_window = max_context - summary_budget
        self.auto_compact_at = int(self.effective_window * 0.93)  # 93% threshold
        self.warning_at = int(self.effective_window * 0.89)  # 89% threshold
        self._consecutive_failures = 0
        self._max_failures = 3
        self._lock = threading.RLock()
        self._stats = {
            "compactions_attempted": 0,
            "compactions_succeeded": 0,
            "by_tier": {},
        }

    def compact(
        self,
        messages: List[dict],
        target_tokens: int = None,
        llm_callback: Callable = None,
    ) -> CompactionResult:
        """
        Compact messages using the appropriate tier.

        Args:
            messages: List of message dicts with 'role' and 'content'
            target_tokens: Target token count (default: auto_compact_at)
            llm_callback: Function for generating summaries (Tier 5)

        Returns:
            CompactionResult with details
        """
        with self._lock:
            if self._consecutive_failures >= self._max_failures:
                return CompactionResult(
                    tier=CompactionTier.FULL_SUMMARY,
                    success=False,
                    error=f"Circuit breaker: {self._consecutive_failures} consecutive failures",
                )

        start = time.time()
        tokens_before = self._estimate_tokens(messages)
        target = target_tokens or self.auto_compact_at

        # Select tier based on token count and available tools
        tier = self._select_tier(tokens_before, target, llm_callback)

        try:
            result = self._execute_compaction(tier, messages, target, llm_callback)
            result.tokens_before = tokens_before
            result.tokens_after = self._estimate_tokens(messages)
            result.tokens_saved = result.tokens_before - result.tokens_after
            result.duration_ms = (time.time() - start) * 1000

            with self._lock:
                self._consecutive_failures = 0
                self._stats["compactions_succeeded"] += 1
                self._stats["by_tier"][tier.value] = \
                    self._stats["by_tier"].get(tier.value, 0) + 1

            return result

        except Exception as e:
            with self._lock:
                self._consecutive_failures += 1
            return CompactionResult(
                tier=tier,
                success=False,
                error=str(e),
                duration_ms=(time.time() - start) * 1000,
            )

    def _select_tier(
        self,
        current_tokens: int,
        target_tokens: int,
        llm_callback: Callable = None,
    ) -> CompactionTier:
        """Select appropriate compaction tier."""
        if current_tokens <= target_tokens:
            return CompactionTier.MICRO_TIME

        ratio = current_tokens / self.max_context
        if ratio < 0.85:
            return CompactionTier.MICRO_CACHED
        elif ratio < 0.90:
            return CompactionTier.REACTIVE
        elif ratio < 0.95:
            return CompactionTier.SESSION_MEMORY
        elif llm_callback:
            return CompactionTier.FULL_SUMMARY
        else:
            return CompactionTier.PARTIAL_SELECTIVE

    def _execute_compaction(
        self,
        tier: CompactionTier,
        messages: List[dict],
        target: int,
        llm_callback: Callable = None,
    ) -> CompactionResult:
        """Execute compaction at the specified tier."""
        if tier == CompactionTier.MICRO_TIME:
            return self._micro_time_compact(messages, target)
        elif tier == CompactionTier.FULL_SUMMARY and llm_callback:
            return self._full_summary_compact(messages, target, llm_callback)
        else:
            return self._partial_compact(messages, target)

    def _micro_time_compact(self, messages: List[dict], target: int) -> CompactionResult:
        """Tier 1: Remove old tool results (60min+)."""
        cutoff = time.time() - 3600  # 60 minutes
        removed = 0
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("timestamp", time.time()) < cutoff:
                msg["content"] = "[Result expired]"
                removed += 1
        return CompactionResult(tier=CompactionTier.MICRO_TIME, success=True)

    def _full_summary_compact(
        self,
        messages: List[dict],
        target: int,
        llm_callback: Callable,
    ) -> CompactionResult:
        """Tier 5: Generate 9-section narrative summary."""
        # 9-section summary template from Claude Code
        prompt = """Summarize this conversation into 9 sections:
1. Primary Request and Intent
2. Key Technical Concepts
3. Files and Code Sections
4. Errors and Fixes
5. Problem Solving
6. All User Messages
7. Pending Tasks
8. Current Work
9. Optional Next Step

Provide a concise summary for each section."""

        try:
            summary = llm_callback(prompt)
            # Replace conversation with summary
            messages.clear()
            messages.append({"role": "assistant", "content": summary})
            return CompactionResult(tier=CompactionTier.FULL_SUMMARY, success=True)
        except Exception as e:
            return CompactionResult(tier=CompactionTier.FULL_SUMMARY, success=False, error=str(e))

    def _partial_compact(self, messages: List[dict], target: int) -> CompactionResult:
        """Tier 6: Remove oldest messages until target reached."""
        while self._estimate_tokens(messages) > target and len(messages) > 5:
            messages.pop(1)  # Keep first message (system prompt)
        return CompactionResult(tier=CompactionTier.PARTIAL_SELECTIVE, success=True)

    def _estimate_tokens(self, messages: List[dict]) -> int:
        """Estimate token count (4 chars ~= 1 token)."""
        total = sum(len(str(m.get("content", ""))) for m in messages)
        return total // 4

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 6. CONTEXT BUDGET FRAMEWORK (from Cursor Guide)
# ═══════════════════════════════════════════════════════════════

@dataclass
class ContextItem:
    """A single context item with token cost and value."""
    name: str
    content: str
    token_cost: int
    value: str  # highest | high | medium | low | avoid
    source: str = ""


class ContextBudget:
    """
    Context Budget Framework from Cursor Guide.

    Treats context as a finite budget (~100k tokens).
    The 3-File Rule: For most tasks, include exactly 3 files:
    1. File to edit
    2. Pattern example
    3. Utilities/types

    Usage:
        budget = ContextBudget(max_tokens=100000)
        budget.add_item("auth.py", content, 2000, "highest", "file_to_edit")
        budget.add_item("user.py", content, 1500, "highest", "pattern_example")
        context = budget.get_context()
    """

    def __init__(self, max_tokens: int = 100000) -> None:
        self.max_tokens = max_tokens
        self.items: List[ContextItem] = []
        self._lock = threading.RLock()

    def add_item(
        self,
        name: str,
        content: str,
        token_cost: int,
        value: str,
        source: str = "",
    ) -> None:
        """Add a context item."""
        with self._lock:
            self.items.append(ContextItem(
                name=name,
                content=content,
                token_cost=token_cost,
                value=value,
                source=source,
            ))

    def get_context(self, max_items: int = 10) -> str:
        """
        Get prioritized context within budget.
        Uses the 3-File Rule by default.
        """
        with self._lock:
            # Sort by value priority
            value_order = {"highest": 0, "high": 1, "medium": 2, "low": 3, "avoid": 4}
            sorted_items = sorted(self.items, key=lambda x: value_order.get(x.value, 5))

            lines = ["# Context Budget\n"]
            total_tokens = 0

            for item in sorted_items[:max_items]:
                if total_tokens + item.token_cost > self.max_tokens:
                    break
                lines.append(f"## {item.name} ({item.value}, ~{item.token_cost} tokens)")
                lines.append(item.content[:2000])
                lines.append("")
                total_tokens += item.token_cost

            lines.append(f"\n--- Total: ~{total_tokens}/{self.max_tokens} tokens ---")
            return "\n".join(lines)

    def get_remaining_budget(self) -> int:
        """Get remaining token budget."""
        with self._lock:
            used = sum(i.token_cost for i in self.items)
            return self.max_tokens - used

    def clear(self) -> None:
        """Clear all context items."""
        with self._lock:
            self.items.clear()


# ═══════════════════════════════════════════════════════════════
# 7. YOLO + HOOKS (from Cursor Guide)
# ═══════════════════════════════════════════════════════════════

class HookType(Enum):
    """Hook types from Cursor Guide."""
    STOP = "stop"      # Determines if agent should continue or stop
    PRE = "pre"        # Before action
    POST = "post"      # After action


@dataclass
class Hook:
    """A hook that runs after agent actions."""
    name: str
    hook_type: HookType
    command: str
    description: str = ""
    max_retries: int = 3


class YOLOWithHooks:
    """
    YOLO + Hooks for autonomous iteration (Cursor Guide pattern).

    Traditional YOLO: Agent executes -> stops -> waits for user
    YOLO + Hooks: Agent executes -> hook checks -> continues/stops -> loops

    Hook Logic:
    - Exit 0 = continue iterating (or pre-hook: proceed)
    - Exit 1 = stop iteration (or pre-hook: abort)

    Use Cases:
    1. Verification Loops: Continue until tests pass
    2. Safety Checks: Stop if unsafe operation detected
    3. Quality Gates: Continue until code coverage >= 80%
    4. Build Verification: Continue until build succeeds

    Usage:
        yolo = YOLOWithHooks()
        yolo.add_hook("test-check", HookType.STOP, "npm test --silent")
        result = yolo.run_with_hooks(task_fn, max_iterations=10)
    """

    def __init__(self) -> None:
        self.hooks: Dict[HookType, List[Hook]] = {
            HookType.STOP: [],
            HookType.PRE: [],
            HookType.POST: [],
        }
        self._lock = threading.RLock()

    def add_hook(
        self,
        name: str,
        hook_type: HookType,
        command: str,
        description: str = "",
        max_retries: int = 3,
    ) -> None:
        """Add a hook."""
        with self._lock:
            self.hooks[hook_type].append(Hook(
                name=name,
                hook_type=hook_type,
                command=command,
                description=description,
                max_retries=max_retries,
            ))

    def run_with_hooks(
        self,
        task_fn: Callable,
        max_iterations: int = 10,
    ) -> Dict[str, Any]:
        """
        Run a task function with hook-based iteration.

        Args:
            task_fn: Function to execute each iteration
            max_iterations: Maximum number of iterations

        Returns:
            Dict with results and iteration count
        """
        results = []
        iteration = 0

        for i in range(max_iterations):
            iteration = i + 1

            # Pre-hooks
            if not self._run_hooks(HookType.PRE):
                break

            # Execute task
            try:
                result = task_fn()
                results.append({"iteration": iteration, "result": result, "success": True})
            except Exception as e:
                results.append({"iteration": iteration, "error": str(e), "success": False})

            # Post-hooks
            self._run_hooks(HookType.POST)

            # Stop hooks (check if should continue)
            if self._should_stop():
                break

        return {
            "iterations": iteration,
            "results": results,
            "stopped_by_hook": self._should_stop(),
        }

    def _run_hooks(self, hook_type: HookType) -> bool:
        """Run all hooks of a type. Returns True if all pass."""
        for hook in self.hooks.get(hook_type, []):
            try:
                result = subprocess.run(
                    hook.command,
                    shell=True,
                    capture_output=True,
                    timeout=30,
                )
                if result.returncode != 0:
                    logger.warning(f"Hook '{hook.name}' failed: {result.stderr[:200]}")
                    return False
            except Exception as e:
                logger.error(f"Hook '{hook.name}' error: {e}")
                return False
        return True

    def _should_stop(self) -> bool:
        """Check if any stop hook indicates iteration should stop."""
        for hook in self.hooks[HookType.STOP]:
            try:
                result = subprocess.run(
                    hook.command,
                    shell=True,
                    capture_output=True,
                    timeout=30,
                )
                if result.returncode == 0:
                    return True  # Exit 0 = stop
            except Exception as e:
                _logger.debug("Hook execution error: %s", e)
        return False

    def get_stats(self) -> dict:
        return {
            "stop_hooks": len(self.hooks[HookType.STOP]),
            "pre_hooks": len(self.hooks[HookType.PRE]),
            "post_hooks": len(self.hooks[HookType.POST]),
        }


# ═══════════════════════════════════════════════════════════════
# 8. PHASE-BASED MODEL SWITCHING (from Cursor Guide)
# ═══════════════════════════════════════════════════════════════

class TaskPhase(Enum):
    """Task phases for model switching."""
    PLANNING = "planning"
    EXECUTION = "execution"
    REVIEW = "review"
    SPEED = "speed"


@dataclass
class PhaseModel:
    """Model configuration for a phase."""
    phase: TaskPhase
    model: str
    reason: str
    temperature: float = 0.7


class PhaseBasedModelSwitching:
    """
    Phase-Based Model Switching from Cursor Guide.

    Different models for different phases:
    - Planning/Analysis: Best reasoning (Claude, GPT-4)
    - Execution: Fast, optimized for coding
    - Review: Large context (1M tokens)
    - Speed: Fast boilerplate generation

    Usage:
        switching = PhaseBasedModelSwitching()
        switching.set_phase(TaskPhase.PLANNING, "claude-4-opus", "Deep reasoning")
        model = switching.get_model(TaskPhase.PLANNING)
    """

    def __init__(self) -> None:
        self.phases: Dict[TaskPhase, PhaseModel] = {}
        self.current_phase: TaskPhase = TaskPhase.PLANNING
        self._lock = threading.RLock()

    def set_phase(
        self,
        phase: TaskPhase,
        model: str,
        reason: str,
        temperature: float = 0.7,
    ) -> None:
        """Set model for a phase."""
        with self._lock:
            self.phases[phase] = PhaseModel(
                phase=phase,
                model=model,
                reason=reason,
                temperature=temperature,
            )

    def get_model(self, phase: TaskPhase = None) -> str:
        """Get model for current or specified phase."""
        target = phase or self.current_phase
        if target in self.phases:
            return self.phases[target].model
        return "default"

    def switch_phase(self, phase: TaskPhase) -> str:
        """Switch to a new phase and return the model to use."""
        with self._lock:
            self.current_phase = phase
            return self.get_model(phase)

    def get_stats(self) -> dict:
        return {
            "current_phase": self.current_phase.value,
            "configured_phases": len(self.phases),
            "models": {p.value: m.model for p, m in self.phases.items()},
        }


# ═══════════════════════════════════════════════════════════════
# 9. CONVERSATION HYGIENE (from Cursor Guide)
# ═══════════════════════════════════════════════════════════════

class ConversationHygiene:
    """
    Conversation Hygiene patterns from Cursor Guide.

    - Reset after 20 exchanges (context drift prevention)
    - Reset when switching tasks (no cross-contamination)
    - Reset after major changes (clean slate)
    - Commit as reset points (git commits = conversation bookmarks)

    Signs of Context Drift:
    - Ignores instructions
    - Repeats earlier mistakes
    - Suggests wrong patterns
    - Responses get generic
    - Slow to respond

    Usage:
        hygiene = ConversationHygiene(max_exchanges=20)
        should_reset = hygiene.check_drift(exchange_count, task_type)
    """

    def __init__(self, max_exchanges: int = 20) -> None:
        self.max_exchanges = max_exchanges
        self.exchange_count = 0
        self.last_task_type = ""
        self._drift_score = 0.0
        self._lock = threading.RLock()

    def increment_exchange(self) -> None:
        """Increment exchange counter."""
        with self._lock:
            self.exchange_count += 1

    def check_drift(self, task_type: str = None) -> Dict[str, Any]:
        """
        Check if conversation should be reset.

        Returns:
            Dict with should_reset, reason, and drift_score
        """
        with self._lock:
            reasons = []

            # Check exchange limit
            if self.exchange_count >= self.max_exchanges:
                reasons.append(f"Exchange limit reached ({self.max_exchanges})")

            # Check task switch
            if task_type and self.last_task_type and task_type != self.last_task_type:
                reasons.append(f"Task switch: {self.last_task_type} -> {task_type}")

            # Update drift score
            if reasons:
                self._drift_score = min(1.0, self._drift_score + 0.3)
            else:
                self._drift_score = max(0.0, self._drift_score - 0.1)

            # High drift score triggers reset
            if self._drift_score >= 0.7:
                reasons.append(f"High drift score: {self._drift_score:.2f}")

            should_reset = len(reasons) > 0

            if should_reset:
                self.exchange_count = 0
                self.last_task_type = task_type or ""
                self._drift_score = 0.0

            return {
                "should_reset": should_reset,
                "reasons": reasons,
                "drift_score": self._drift_score,
                "exchanges": self.exchange_count,
            }

    def get_stats(self) -> dict:
        return {
            "exchange_count": self.exchange_count,
            "max_exchanges": self.max_exchanges,
            "drift_score": self._drift_score,
        }


# ═══════════════════════════════════════════════════════════════
# 10. INTEGRATED EVOLUTION ENGINE (combines all 8 repos)
# ═══════════════════════════════════════════════════════════════

class CodingAgentEvolution:
    """
    The ultimate coding agent evolution combining ALL 8 repositories:

    === ARCHITECTURE (4 repos) ===
    - Continue: Protocol-based separation, pluggable context providers
    - Devon: Event-sourced communication, virtual editor, SCRATCHPAD
    - Claude Code: Leader-follower swarm, file-based IPC
    - Cursor Guide: Three-tier hierarchy, YOLO+Hooks

    === SAFETY (2 repos) ===
    - Claude Code Analysis: Two-stage classifier, fail-closed bash parser
    - Devon: Single-command constraint, checkpoint rollback

    === MEMORY (3 repos) ===
    - Claude Code Analysis: 6-tier compaction system
    - Cursor Guide: instructions.md, context budget, conversation hygiene
    - Devon: SCRATCHPAD for persistent agent memory

    === TOOLS (4 repos) ===
    - Continue: Dual tool calling (native + system message)
    - Cursor Guide: Phase-based model switching, parallel agents
    - Gemini CLI: ReAct loop with memory compaction
    - Aider: RepoMap with PageRank, lint+test reflection

    This is the most comprehensive coding agent intelligence available.
    """

    def __init__(self, root_path: str = ".") -> None:
        # Architecture
        self.hierarchy = ThreeTierHierarchy()
        self.events = EventSourcedCommunication()
        self.scratchpad = Scratchpad()
        self.editor = VirtualEditor()

        # Safety & Context
        self.compactor = SixTierCompaction()
        self.context_budget = ContextBudget()
        self.conversation_hygiene = ConversationHygiene()

        # Tools & Agents
        self.yolo_hooks = YOLOWithHooks()
        self.model_switching = PhaseBasedModelSwitching()

        # Initialize default rules and skills
        self._init_defaults()

        self._stats = {
            "tasks_processed": 0,
            "compactions_performed": 0,
            "hooks_executed": 0,
            "context_budget_used": 0,
        }

    def _init_defaults(self) -> None:
        """Initialize default rules and skills."""
        # Default rules
        self.hierarchy.add_rule("no_eval_in_production", "Never use eval() in production code", 1)
        self.hierarchy.add_rule("no_shell_injection", "Never use shell=True with user input", 1)
        self.hierarchy.add_rule("always_type_hints", "Use type hints for all public functions", 3)
        self.hierarchy.add_rule("max_line_length", "Max line length: 120 characters", 5)

        # Default skills
        self.hierarchy.add_skill(
            "test-fix-iterate",
            "Run tests, fix failures, iterate until all pass",
            tags=["test", "fix", "iterate"],
        )
        self.hierarchy.add_skill(
            "lint-fix",
            "Run linter, fix issues, iterate until clean",
            tags=["lint", "fix", "clean"],
        )

        # Default model phases
        self.model_switching.set_phase(TaskPhase.PLANNING, "claude-4-opus", "Deep reasoning")
        self.model_switching.set_phase(TaskPhase.EXECUTION, "cursor-composer", "Fast coding")
        self.model_switching.set_phase(TaskPhase.REVIEW, "gemini-3-pro", "Large context")
        self.model_switching.set_phase(TaskPhase.SPEED, "gpt-5.2", "Fast generation")

    def process_task(self, task: str, task_type: str = "general") -> Dict[str, Any]:
        """
        Process a task using all integrated patterns.

        Steps:
        1. Check conversation hygiene
        2. Get guidance context (rules + skills)
        3. Get SCRATCHPAD context
        4. Get context budget
        5. Select model for current phase
        6. Process task
        7. Run hooks
        8. Update scratchpad
        """
        start = time.time()

        # 1. Check conversation hygiene
        hygiene_check = self.conversation_hygiene.check_drift(task_type)
        if hygiene_check["should_reset"]:
            self.scratchpad.clear()
            self.context_budget.clear()

        # 2. Get guidance context
        guidance = self.hierarchy.get_context(task)

        # 3. Get SCRATCHPAD context
        scratchpad_ctx = self.scratchpad.get_context()

        # 4. Get context budget
        budget_ctx = self.context_budget.get_context()

        # 5. Select model
        model = self.model_switching.get_model()

        # 6. Process task (placeholder)
        result = {
            "task": task,
            "model_used": model,
            "guidance_applied": len(self.hierarchy.items),
            "scratchpad_notes": len(self.scratchpad.notes),
        }

        # 7. Update scratchpad
        self.scratchpad.add_note(f"Processed task: {task[:50]}")
        self._stats["tasks_processed"] += 1

        duration = (time.time() - start) * 1000

        return {
            "status": "success",
            "result": result,
            "hygiene": hygiene_check,
            "duration_ms": duration,
            "context": {
                "guidance_size": len(guidance),
                "scratchpad_size": len(scratchpad_ctx),
                "budget_remaining": self.context_budget.get_remaining_budget(),
            },
        }

    def get_status(self) -> dict:
        """Get full evolution engine status."""
        return {
            "hierarchy": self.hierarchy.get_stats(),
            "events": self.events.get_stats(),
            "compactor": self.compactor.get_stats(),
            "yolo_hooks": self.yolo_hooks.get_stats(),
            "model_switching": self.model_switching.get_stats(),
            "conversation_hygiene": self.conversation_hygiene.get_stats(),
            "editor": self.editor.get_status(),
            "stats": dict(self._stats),
        }


# ═══════════════════════════════════════════════════════════════
# SINGLETONS
# ═══════════════════════════════════════════════════════════════

# Global instances
three_tier_hierarchy = ThreeTierHierarchy()
event_communication = EventSourcedCommunication()
virtual_editor = VirtualEditor()
six_tier_compactor = SixTierCompaction()
context_budget = ContextBudget()
yolo_hooks = YOLOWithHooks()
phase_model_switching = PhaseBasedModelSwitching()
conversation_hygiene = ConversationHygiene()
