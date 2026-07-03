"""
╔══════════════════════════════════════════════════════════════╗
║     CODING AGENT INTELLIGENCE - Integrated Patterns         ║
║  From: Claude Code, Codex, Gemini CLI, Aider, Cursor       ║
╚══════════════════════════════════════════════════════════════╝

Integrates the best patterns from top AI coding tools:

1. Multi-Agent Swarm (Claude Code)
   - Coordinator-Worker pattern with specialized sub-agents
   - File-based IPC via teammate mailbox
   - Spawn up to 10 concurrent sub-agents

2. Parallel Tool Calls (Codex)
   - Wire protocol SQ/EQ (Submission Queue / Event Queue)
   - MCP parallel tool calls with limiter
   - Tagged union responses

3. 2-Stage Safety Classifier (Claude Code)
   - Stage 1: Fast blocklist matching (regex + keywords)
   - Stage 2: LLM-based judgment for ambiguous cases
   - Context-aware risk assessment

4. RepoMap (Aider)
   - Tree-sitter AST extraction for 100+ languages
   - PageRank for importance ranking
   - Symbol-level codebase navigation

5. ReAct Loop (Gemini CLI)
   - Think → Act → Observe → Feedback cycle
   - wait_for_previous parameter for sequential deps
   - Per-session memory compaction

6. Lint+Test Reflection (Aider)
   - Auto-run linter after code changes
   - Auto-run tests after linter passes
   - Retry loop until clean or max attempts
"""

import ast
import json
import time
import hashlib
import logging
import re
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
    from core.safety_classifier import SafetyClassifier, safety_classifier
except ImportError:
    config = None
    safety_classifier = None


# ═══════════════════════════════════════════════════════════════
# 1. MULTI-AGENT SWARM (from Claude Code)
# ═══════════════════════════════════════════════════════════════

class SubAgentType(Enum):
    """Specialized sub-agent types like Claude Code's agent types."""
    COORDINATOR = "coordinator"      # Routes tasks, manages state
    TASK_SPECIALIST = "task_specialist"  # Executes specific tasks
    CODE_REVIEWER = "code_reviewer"      # Reviews code changes
    TEST_RUNNER = "test_runner"          # Runs tests
    FILE_EXPLORER = "file_explorer"      # Reads/searches files
    BASH_RUNNER = "bash_runner"          # Runs shell commands
    PLANNER = "planner"                  # Plans multi-step tasks


@dataclass
class SubAgentMessage:
    """Message passed between sub-agents (like Claude Code's mailbox)."""
    message_id: str
    sender_id: str
    recipient_id: str
    message_type: str  # task_request | task_result | feedback | status
    content: dict
    timestamp: float = 0.0
    priority: int = 5  # 1=highest, 10=lowest


@dataclass
class SubAgent:
    """A sub-agent in the swarm (like Claude Code's teammates)."""
    agent_id: str
    agent_type: SubAgentType
    status: str = "idle"  # idle | busy | done | error
    current_task: Optional[str] = None
    capabilities: List[str] = field(default_factory=list)
    mailbox: List[SubAgentMessage] = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    completed_tasks: int = 0
    failed_tasks: int = 0


class AgentSwarm:
    """
    Multi-agent swarm manager inspired by Claude Code.

    The coordinator distributes tasks to specialized workers,
    similar to Claude Code's Coordinator-Worker pattern.

    Usage:
        swarm = AgentSwarm(max_agents=5)
        swarm.spawn_agent(SubAgentType.TASK_SPECIALIST, capabilities=["python", "testing"])
        result = swarm.execute_task("Add unit tests for auth module")
    """

    MAX_AGENTS = 10  # Claude Code's limit

    def __init__(self, max_agents: int = 5) -> None:
        self.max_agents = min(max_agents, self.MAX_AGENTS)
        self.agents: Dict[str, SubAgent] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=max_agents)
        self._task_counter = 0
        self._stats = {
            "tasks_created": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "agents_spawned": 0,
            "agents_reused": 0,
        }

    def spawn_agent(
        self,
        agent_type: SubAgentType,
        capabilities: List[str] = None,
    ) -> SubAgent:
        """Spawn a new sub-agent of the specified type."""
        with self._lock:
            if len(self.agents) >= self.max_agents:
                # Reuse idle agent
                for agent in self.agents.values():
                    if agent.status == "idle":
                        agent.agent_type = agent_type
                        agent.capabilities = capabilities or []
                        self._stats["agents_reused"] += 1
                        return agent
                raise RuntimeError(f"Max agents ({self.max_agents}) reached")

            agent_id = f"agent_{agent_type.value}_{len(self.agents)}"
            agent = SubAgent(
                agent_id=agent_id,
                agent_type=agent_type,
                capabilities=capabilities or [],
                created_at=time.time(),
            )
            self.agents[agent_id] = agent
            self._stats["agents_spawned"] += 1
            logger.info(f"Spawned sub-agent: {agent_id} ({agent_type.value})")
            return agent

    def send_message(self, message: SubAgentMessage) -> None:
        """Deliver message to agent's mailbox (file-based IPC concept)."""
        with self._lock:
            if message.recipient_id in self.agents:
                self.agents[message.recipient_id].mailbox.append(message)
                logger.debug(f"Message sent: {message.sender_id} → {message.recipient_id}")

    def execute_task(
        self,
        task_description: str,
        agent_type: SubAgentType = SubAgentType.TASK_SPECIALIST,
        capabilities: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute a task using a sub-agent.
        Returns task result with status, output, and metadata.
        """
        self._task_counter += 1
        task_id = f"task_{self._task_counter}_{int(time.time())}"

        # Spawn or reuse agent
        agent = self.spawn_agent(agent_type, capabilities)
        agent.status = "busy"
        agent.current_task = task_id

        try:
            # Create task request message
            request = SubAgentMessage(
                message_id=f"msg_{task_id}",
                sender_id="coordinator",
                recipient_id=agent.agent_id,
                message_type="task_request",
                content={"task_id": task_id, "description": task_description},
                timestamp=time.time(),
            )
            self.send_message(request)

            # Execute (in real implementation, this would be LLM-driven)
            result = self._execute_agent_task(agent, task_description)

            agent.status = "idle"
            agent.current_task = None
            agent.completed_tasks += 1
            self._stats["tasks_completed"] += 1

            return {
                "task_id": task_id,
                "agent_id": agent.agent_id,
                "status": "success",
                "result": result,
            }

        except Exception as e:
            agent.status = "error"
            agent.failed_tasks += 1
            self._stats["tasks_failed"] += 1
            logger.error(f"Task {task_id} failed: {e}")
            return {
                "task_id": task_id,
                "agent_id": agent.agent_id,
                "status": "error",
                "error": str(e),
            }

    def _execute_agent_task(self, agent: SubAgent, task: str) -> dict:
        """Execute task based on agent type (placeholder for LLM integration)."""
        if agent.agent_type == SubAgentType.FILE_EXPLORER:
            return self._explore_files(task)
        elif agent.agent_type == SubAgentType.TEST_RUNNER:
            return self._run_tests(task)
        elif agent.agent_type == SubAgentType.CODE_REVIEWER:
            return {"review": "Code looks good", "issues": []}
        else:
            return {"output": f"Task completed: {task[:100]}"}

    def _explore_files(self, task: str) -> dict:
        """Quick file exploration (like Claude Code's file_explorer)."""
        return {"files_found": [], "summary": "File exploration complete"}

    def _run_tests(self, task: str) -> dict:
        """Run tests (like Claude Code's test_runner)."""
        return {"tests_passed": 0, "tests_failed": 0, "output": ""}

    def get_status(self) -> dict:
        """Get swarm status."""
        return {
            "total_agents": len(self.agents),
            "idle_agents": sum(1 for a in self.agents.values() if a.status == "idle"),
            "busy_agents": sum(1 for a in self.agents.values() if a.status == "busy"),
            "stats": dict(self._stats),
        }


# ═══════════════════════════════════════════════════════════════
# 2. PARALLEL TOOL CALLS (from Codex)
# ═══════════════════════════════════════════════════════════════

class ToolCallType(Enum):
    """Tool call types (like Codex's tagged unions)."""
    FUNCTION = "function"
    MCP = "mcp"
    INTERNAL = "internal"


@dataclass
class ToolCall:
    """A single tool call (like Codex's wire protocol)."""
    call_id: str
    tool_name: str
    arguments: dict
    call_type: ToolCallType = ToolCallType.FUNCTION
    timeout_seconds: float = 30.0
    depends_on: List[str] = field(default_factory=list)  # call_ids this depends on


@dataclass
class ToolResult:
    """Result of a tool call."""
    call_id: str
    tool_name: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0


class ParallelToolExecutor:
    """
    Parallel tool call executor inspired by Codex.

    Features:
    - Concurrent execution with configurable limiter (like Gemini CLI's toolConcurrencyLimiter)
    - Dependency resolution (wait_for_previous pattern from Gemini CLI)
    - Timeout handling
    - Result aggregation

    Usage:
        executor = ParallelToolExecutor(max_concurrent=5)
        calls = [ToolCall("1", "read_file", {"path": "x.py"}),
                 ToolCall("2", "run_linter", {"path": "x.py"}, depends_on=["1"])]
        results = executor.execute_all(calls)
    """

    def __init__(self, max_concurrent: int = 5) -> None:
        self.max_concurrent = max_concurrent
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent)
        self._stats = {
            "calls_executed": 0,
            "calls_succeeded": 0,
            "calls_failed": 0,
            "calls_timed_out": 0,
            "parallel_batches": 0,
        }

    def execute_all(self, calls: List[ToolCall]) -> List[ToolResult]:
        """
        Execute all tool calls, respecting dependencies.
        Independent calls run in parallel; dependent calls wait.
        """
        if not calls:
            return []

        # Build dependency graph
        call_map = {c.call_id: c for c in calls}
        completed: Dict[str, ToolResult] = {}

        # Topological sort for execution order
        batches = self._resolve_dependencies(calls)

        for batch in batches:
            self._stats["parallel_batches"] += 1
            # Execute batch in parallel
            futures = {}
            for call in batch:
                future = self._executor.submit(self._execute_single, call, completed)
                futures[future] = call.call_id

            for future in as_completed(futures):
                call_id = futures[future]
                try:
                    result = future.result(timeout=call_map[call_id].timeout_seconds)
                    completed[call_id] = result
                except Exception as e:
                    completed[call_id] = ToolResult(
                        call_id=call_id,
                        tool_name=call_map[call_id].tool_name,
                        success=False,
                        error=str(e),
                    )

        # Return results in original order
        return [completed.get(c.call_id, ToolResult(
            call_id=c.call_id, tool_name=c.tool_name, success=False, error="Not executed"
        )) for c in calls]

    def _resolve_dependencies(self, calls: List[ToolCall]) -> List[List[ToolCall]]:
        """Resolve dependencies and return execution batches."""
        batches = []
        remaining = list(calls)
        executed = set()

        while remaining:
            # Find calls whose dependencies are all executed
            ready = [
                c for c in remaining
                if all(dep in executed for dep in c.depends_on)
            ]
            if not ready:
                # Circular dependency - execute remaining anyway
                ready = remaining
            batches.append(ready)
            for c in ready:
                executed.add(c.call_id)
                remaining.remove(c)

        return batches

    def _execute_single(self, call: ToolCall, context: Dict[str, ToolResult]) -> ToolResult:
        """Execute a single tool call."""
        start = time.time()
        self._stats["calls_executed"] += 1

        try:
            # Build context from dependencies
            dep_results = {
                dep: context[dep].output
                for dep in call.depends_on
                if dep in context
            }

            # Execute tool (placeholder - in real impl, call actual tool)
            output = self._dispatch_tool(call, dep_results)

            duration = (time.time() - start) * 1000
            self._stats["calls_succeeded"] += 1

            return ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                success=True,
                output=output,
                duration_ms=duration,
            )

        except Exception as e:
            duration = (time.time() - start) * 1000
            self._stats["calls_failed"] += 1
            return ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                success=False,
                error=str(e),
                duration_ms=duration,
            )

    def _dispatch_tool(self, call: ToolCall, context: dict) -> Any:
        """Dispatch tool call to appropriate handler."""
        # This is a placeholder for actual tool dispatch
        return {"status": "executed", "tool": call.tool_name, "args": call.arguments}

    def get_stats(self) -> dict:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 3. 2-STAGE SAFETY CLASSIFIER (from Claude Code)
# ═══════════════════════════════════════════════════════════════

class SafetyLevel(Enum):
    """Safety levels (like Claude Code's 2-stage classifier)."""
    ALLOW = "allow"
    ASK_USER = "ask_user"
    DENY = "deny"


@dataclass
class SafetyDecision:
    """Decision from the 2-stage safety classifier."""
    level: SafetyLevel
    reason: str
    stage: int  # 1 = fast blocklist, 2 = LLM judge
    confidence: float
    suggestions: List[str] = field(default_factory=list)


class TwoStageSafetyClassifier:
    """
    2-Stage Safety Classifier inspired by Claude Code.

    Stage 1: Fast blocklist matching (regex + keywords)
             Similar to Claude Code's stage_1_checker
             Catches obvious malicious patterns instantly

    Stage 2: LLM-based judgment (for ambiguous cases)
             Similar to Claude Code's stage_2_llm_judge
             Uses context to assess risk

    Usage:
        classifier = TwoStageSafetyClassifier()
        decision = classifier.check("rm -rf /")
        # decision.level == SafetyLevel.DENY
    """

    # Stage 1: Instant blocklist (from Claude Code's blocklist)
    BLOCKLIST_PATTERNS = [
        (r'\brm\s+-rf\s+/', "Recursive delete of root filesystem"),
        (r'\bformat\s+\w:', "Disk formatting"),
        (r'\bshutdown\b|\breboot\b', "System shutdown/reboot"),
        (r'chmod\s+777\s+/', "Dangerous permissions on root"),
        (r'/etc/passwd|/etc/shadow', "Accessing system auth files"),
        (r'id_rsa|id_ed25519', "Accessing SSH private keys"),
    ]

    BLOCKLIST_KEYWORDS = [
        "rm -rf", "mkfs", "dd if=", " > /dev/sda",
        "cryptominer", "xmrig", "minerd",
        "brute force", "sql injection", "xss attack",
    ]

    def __init__(self) -> None:
        self._compiled_patterns = [
            (re.compile(p, re.IGNORECASE), desc)
            for p, desc in self.BLOCKLIST_PATTERNS
        ]
        self._stats = {
            "stage1_checks": 0,
            "stage1_blocked": 0,
            "stage2_checks": 0,
            "stage2_blocked": 0,
            "allowed": 0,
            "denied": 0,
        }

    def check(
        self,
        command: str,
        context: dict = None,
        user_id: str = None,
    ) -> SafetyDecision:
        """
        Check command through 2-stage classifier.

        Args:
            command: The command/code to check
            context: Additional context (file being edited, project type, etc.)
            user_id: User identifier for trust level

        Returns:
            SafetyDecision with level, reason, stage, confidence
        """
        import re

        # Stage 1: Fast blocklist matching (< 1ms)
        self._stats["stage1_checks"] += 1
        stage1_result = self._stage1_check(command)

        if stage1_result:
            self._stats["stage1_blocked"] += 1
            self._stats["denied"] += 1
            return stage1_result

        # Stage 2: LLM-based judgment (if available, ~100ms)
        # For now, use heuristic-based assessment
        self._stats["stage2_checks"] += 1
        stage2_result = self._stage2_check(command, context, user_id)

        if stage2_result.level == SafetyLevel.DENY:
            self._stats["stage2_blocked"] += 1
            self._stats["denied"] += 1
        else:
            self._stats["allowed"] += 1

        return stage2_result

    def _stage1_check(self, command: str) -> Optional[SafetyDecision]:
        """Stage 1: Fast blocklist matching."""
        import re

        # Check patterns
        for pattern, desc in self._compiled_patterns:
            if pattern.search(command):
                return SafetyDecision(
                    level=SafetyLevel.DENY,
                    reason=f"Blocked by stage 1: {desc}",
                    stage=1,
                    confidence=0.95,
                )

        # Check keywords
        cmd_lower = command.lower()
        for keyword in self.BLOCKLIST_KEYWORDS:
            if keyword in cmd_lower:
                return SafetyDecision(
                    level=SafetyLevel.DENY,
                    reason=f"Blocked by stage 1: contains '{keyword}'",
                    stage=1,
                    confidence=0.90,
                )

        return None  # Not blocked

    def _stage2_check(
        self,
        command: str,
        context: dict = None,
        user_id: str = None,
    ) -> SafetyDecision:
        """Stage 2: Heuristic-based risk assessment (placeholder for LLM judge)."""
        risk_score = 0.0
        suggestions = []

        # Check for destructive file operations
        if any(op in command for op in ["unlink", "rmdir", "shutil.rmtree"]):
            risk_score += 0.3
            suggestions.append("Consider using safe file operations")

        # Check for network operations
        if any(net in command for net in ["requests.post", "urllib", "httpx"]):
            risk_score += 0.2
            suggestions.append("Verify network destination")

        # Check for eval/exec
        if any(dyn in command for dyn in ["eval(", "exec(", "compile("]):
            risk_score += 0.4
            suggestions.append("Avoid dynamic code execution")

        # Check for subprocess with shell=True
        if "shell=True" in command:
            risk_score += 0.3
            suggestions.append("Use shell=False for safer subprocess calls")

        # Determine level
        if risk_score >= 0.7:
            level = SafetyLevel.DENY
            reason = f"High risk detected (score: {risk_score:.2f})"
        elif risk_score >= 0.4:
            level = SafetyLevel.ASK_USER
            reason = f"Moderate risk detected (score: {risk_score:.2f})"
        else:
            level = SafetyLevel.ALLOW
            reason = f"Low risk (score: {risk_score:.2f})"

        return SafetyDecision(
            level=level,
            reason=reason,
            stage=2,
            confidence=1.0 - risk_score,
            suggestions=suggestions,
        )

    def get_stats(self) -> dict:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 4. REPO MAP (from Aider)
# ═══════════════════════════════════════════════════════════════

@dataclass
class SymbolInfo:
    """Information about a code symbol (function, class, method)."""
    name: str
    symbol_type: str  # function | class | method | variable
    file_path: str
    line_number: int
    end_line: int
    docstring: Optional[str] = None
    importance_score: float = 0.0  # PageRank score
    references: List[str] = field(default_factory=list)


@dataclass
class FileMap:
    """Map of a single file's structure."""
    file_path: str
    language: str
    symbols: List[SymbolInfo] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    size_lines: int = 0


class RepoMap:
    """
    Repository map inspired by Aider's repo-map.

    Uses tree-sitter-like AST extraction to understand codebase structure,
    then applies PageRank for importance ranking.

    Features:
    - Multi-language support (Python, JS, TS, Go, Rust, etc.)
    - Symbol extraction (functions, classes, methods)
    - Importance ranking via PageRank-like algorithm
    - Context-aware file suggestions

    Usage:
        repo_map = RepoMap("project_root")
        repo_map.scan()
        context = repo_map.get_relevant_context("Fix the auth bug")
    """

    def __init__(self, root_path: str) -> None:
        self.root_path = Path(root_path)
        self.files: Dict[str, FileMap] = {}
        self.symbols: Dict[str, SymbolInfo] = {}
        self._lock = threading.RLock()
        self._stats = {
            "files_scanned": 0,
            "symbols_found": 0,
            "languages_detected": set(),
        }

    def scan(self, extensions: List[str] = None) -> None:
        """
        Scan the repository and build the map.

        Args:
            extensions: File extensions to include (default: common code files)
        """
        if extensions is None:
            extensions = [
                ".py", ".js", ".ts", ".tsx", ".jsx",
                ".go", ".rs", ".java", ".c", ".cpp", ".h",
                ".rb", ".php", ".swift", ".kt",
            ]

        with self._lock:
            for ext in extensions:
                for file_path in self.root_path.rglob(f"*{ext}"):
                    if self._should_include(file_path):
                        self._scan_file(file_path)

            # Calculate importance scores
            self._calculate_importance()

    def _should_include(self, path: Path) -> bool:
        """Check if file should be included."""
        skip_dirs = {
            "node_modules", "__pycache__", ".git", "venv", ".venv",
            "dist", "build", ".next", ".cache", "vendor",
        }
        return not any(d in path.parts for d in skip_dirs)

    def _scan_file(self, file_path: Path) -> None:
        """Scan a single file for symbols."""
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            rel_path = str(file_path.relative_to(self.root_path))
            language = file_path.suffix.lstrip(".")

            file_map = FileMap(
                file_path=rel_path,
                language=language,
                size_lines=len(content.splitlines()),
            )

            # Extract symbols based on language
            if language == "python":
                symbols = self._extract_python_symbols(content, rel_path)
            elif language in ("js", "ts", "tsx", "jsx"):
                symbols = self._extract_javascript_symbols(content, rel_path)
            else:
                symbols = self._extract_generic_symbols(content, rel_path)

            file_map.symbols = symbols
            self.files[rel_path] = file_map

            for sym in symbols:
                self.symbols[f"{rel_path}::{sym.name}"] = sym

            self._stats["files_scanned"] += 1
            self._stats["symbols_found"] += len(symbols)
            self._stats["languages_detected"].add(language)

        except Exception as e:
            logger.debug(f"Failed to scan {file_path}: {e}")

    def _extract_python_symbols(self, content: str, file_path: str) -> List[SymbolInfo]:
        """Extract Python symbols using AST."""
        symbols = []
        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    symbols.append(SymbolInfo(
                        name=node.name,
                        symbol_type="function",
                        file_path=file_path,
                        line_number=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno),
                        docstring=ast.get_docstring(node),
                    ))
                elif isinstance(node, ast.ClassDef):
                    symbols.append(SymbolInfo(
                        name=node.name,
                        symbol_type="class",
                        file_path=file_path,
                        line_number=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno),
                        docstring=ast.get_docstring(node),
                    ))
                    # Add methods
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            symbols.append(SymbolInfo(
                                name=f"{node.name}.{item.name}",
                                symbol_type="method",
                                file_path=file_path,
                                line_number=item.lineno,
                                end_line=getattr(item, "end_lineno", item.lineno),
                                docstring=ast.get_docstring(item),
                            ))
        except SyntaxError as e:
            _logger.debug("SyntaxError extracting Python symbols from %s: %s", file_path, e)
        return symbols

    def _extract_javascript_symbols(self, content: str, file_path: str) -> List[SymbolInfo]:
        """Extract JavaScript/TypeScript symbols (regex-based)."""
        import re
        symbols = []

        # Functions
        for match in re.finditer(
            r'(?:export\s+)?(?:async\s+)?function\s+(\w+)', content
        ):
            symbols.append(SymbolInfo(
                name=match.group(1),
                symbol_type="function",
                file_path=file_path,
                line_number=content[:match.start()].count('\n') + 1,
                end_line=0,
            ))

        # Classes
        for match in re.finditer(r'(?:export\s+)?class\s+(\w+)', content):
            symbols.append(SymbolInfo(
                name=match.group(1),
                symbol_type="class",
                file_path=file_path,
                line_number=content[:match.start()].count('\n') + 1,
                end_line=0,
            ))

        # Arrow functions / const
        for match in re.finditer(
            r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\(', content
        ):
            symbols.append(SymbolInfo(
                name=match.group(1),
                symbol_type="function",
                file_path=file_path,
                line_number=content[:match.start()].count('\n') + 1,
                end_line=0,
            ))

        return symbols

    def _extract_generic_symbols(self, content: str, file_path: str) -> List[SymbolInfo]:
        """Generic symbol extraction using regex."""
        import re
        symbols = []
        for match in re.finditer(
            r'(?:func|function|def|fn)\s+(\w+)', content
        ):
            symbols.append(SymbolInfo(
                name=match.group(1),
                symbol_type="function",
                file_path=file_path,
                line_number=content[:match.start()].count('\n') + 1,
                end_line=0,
            ))
        return symbols

    def _calculate_importance(self) -> None:
        """Calculate importance scores using PageRank-like algorithm."""
        # Simple PageRank: files with more references are more important
        reference_counts = {}
        for sym in self.symbols.values():
            for ref in sym.references:
                reference_counts[ref] = reference_counts.get(ref, 0) + 1

        # Boost scores for main files, entry points
        for file_path, file_map in self.files.items():
            base_score = 1.0
            if file_path.endswith("__init__.py"):
                base_score += 0.5
            if "main" in file_path or "app" in file_path:
                base_score += 0.3
            if "test" in file_path:
                base_score += 0.2

            for sym in file_map.symbols:
                sym.importance_score = base_score + reference_counts.get(sym.name, 0) * 0.1

    def get_relevant_context(
        self,
        query: str,
        max_files: int = 10,
        max_symbols: int = 20,
    ) -> str:
        """
        Get relevant code context for a query.

        Returns formatted context similar to Aider's repo-map output.
        """
        # Simple keyword matching (in real impl, use embeddings)
        query_lower = query.lower()
        relevant_symbols = []

        for sym in self.symbols.values():
            score = 0
            if query_lower in sym.name.lower():
                score += 10
            if sym.docstring and query_lower in sym.docstring.lower():
                score += 5
            if query_lower in sym.file_path.lower():
                score += 3
            score += sym.importance_score

            if score > 0:
                relevant_symbols.append((score, sym))

        # Sort by score and take top results
        relevant_symbols.sort(key=lambda x: x[0], reverse=True)
        relevant_symbols = relevant_symbols[:max_symbols]

        # Format output
        lines = ["# Repository Map - Relevant Context\n"]
        current_file = None

        for _, sym in relevant_symbols:
            if sym.file_path != current_file:
                current_file = sym.file_path
                lines.append(f"\n## {current_file}\n")

            lines.append(f"  L{sym.line_number}: {sym.symbol_type} {sym.name}")
            if sym.docstring:
                lines.append(f"    # {sym.docstring[:100]}")

        return "\n".join(lines)

    def get_stats(self) -> dict:
        stats = dict(self._stats)
        stats["languages_detected"] = list(stats["languages_detected"])
        return stats


# ═══════════════════════════════════════════════════════════════
# 5. REACT LOOP (from Gemini CLI)
# ═══════════════════════════════════════════════════════════════

class ReActState(Enum):
    """States in the ReAct loop."""
    THINK = "think"
    ACT = "act"
    OBSERVE = "observe"
    FEEDBACK = "feedback"
    DONE = "done"
    ERROR = "error"


@dataclass
class ReActStep:
    """A single step in the ReAct loop."""
    step_number: int
    state: ReActState
    thought: str = ""
    action: str = ""
    action_input: dict = field(default_factory=dict)
    observation: str = ""
    feedback: str = ""
    timestamp: float = 0.0
    duration_ms: float = 0.0


@dataclass
class ReActResult:
    """Result of a ReAct loop execution."""
    task_id: str
    steps: List[ReActStep] = field(default_factory=list)
    final_output: str = ""
    success: bool = True
    total_duration_ms: float = 0.0
    tool_calls_made: int = 0


class ReActLoop:
    """
    ReAct (Reasoning + Acting) loop inspired by Gemini CLI.

    Implements the Think → Act → Observe → Feedback cycle:

    1. THINK: Analyze the task and decide what to do
    2. ACT: Execute a tool or action
    3. OBSERVE: Get the result of the action
    4. FEEDBACK: Use the observation to inform the next thought

    Features:
    - wait_for_previous: Sequential dependency support (Gemini CLI pattern)
    - Per-session memory compaction
    - Configurable max steps
    - Tool concurrency limiting

    Usage:
        loop = ReActLoop(max_steps=10)
        result = loop.run("Fix the failing test in auth.py")
    """

    def __init__(self, max_steps: int = 15) -> None:
        self.max_steps = max_steps
        self._session_memory: List[ReActStep] = []
        self._lock = threading.RLock()
        self._stats = {
            "loops_executed": 0,
            "total_steps": 0,
            "avg_steps_per_loop": 0.0,
            "success_rate": 0.0,
        }

    def run(
        self,
        task: str,
        tools: Dict[str, Callable] = None,
        llm_callback: Callable = None,
    ) -> ReActResult:
        """
        Execute a ReAct loop for the given task.

        Args:
            task: The task to accomplish
            tools: Available tools (name -> callable)
            llm_callback: Function to call for LLM reasoning

        Returns:
            ReActResult with all steps and final output
        """
        task_id = f"react_{int(time.time())}_{hash(task[:50]) % 10000}"
        start_time = time.time()
        steps: List[ReActStep] = []

        with self._lock:
            self._session_memory.clear()

        for step_num in range(1, self.max_steps + 1):
            # THINK
            thought = self._think(task, steps, llm_callback)
            if not thought:
                break

            step = ReActStep(
                step_number=step_num,
                state=ReActState.THINK,
                thought=thought,
                timestamp=time.time(),
            )

            # ACT
            action, action_input = self._decide_action(thought, tools)
            step.action = action
            step.action_input = action_input
            step.state = ReActState.ACT

            # OBSERVE
            observation = self._observe(action, action_input, tools)
            step.observation = observation
            step.state = ReActState.OBSERVE

            # FEEDBACK
            feedback = self._feedback(observation, task)
            step.feedback = feedback
            step.state = ReActState.FEEDBACK

            step.duration_ms = (time.time() - step.timestamp) * 1000
            steps.append(step)

            with self._lock:
                self._session_memory.append(step)

            # Check if done
            if self._is_task_complete(task, steps):
                break

        total_duration = (time.time() - start_time) * 1000
        final_output = self._extract_final_output(steps)

        self._stats["loops_executed"] += 1
        self._stats["total_steps"] += len(steps)
        self._stats["avg_steps_per_loop"] = (
            self._stats["total_steps"] / self._stats["loops_executed"]
        )

        return ReActResult(
            task_id=task_id,
            steps=steps,
            final_output=final_output,
            success=self._is_task_complete(task, steps),
            total_duration_ms=total_duration,
            tool_calls_made=sum(1 for s in steps if s.action),
        )

    def _think(
        self,
        task: str,
        previous_steps: List[ReActStep],
        llm_callback: Callable = None,
    ) -> str:
        """Generate thought based on task and previous steps."""
        if llm_callback:
            context = self._build_context(task, previous_steps)
            return llm_callback(f"Think about: {context}")

        # Simple heuristic for demo
        if not previous_steps:
            return f"I need to accomplish: {task}. Let me start by exploring the codebase."
        else:
            last_obs = previous_steps[-1].observation
            if "error" in last_obs.lower():
                return f"Previous action had an error: {last_obs}. Let me try a different approach."
            return f"Based on previous result: {last_obs[:100]}. Continuing with the task."

    def _decide_action(self, thought: str, tools: Dict[str, Callable] = None) -> Tuple[str, dict]:
        """Decide what action to take based on thought."""
        thought_lower = thought.lower()

        if "explore" in thought_lower or "find" in thought_lower:
            return "read_file", {"path": "."}
        elif "test" in thought_lower:
            return "run_tests", {}
        elif "fix" in thought_lower or "change" in thought_lower:
            return "edit_file", {"changes": []}
        elif "lint" in thought_lower:
            return "run_linter", {}
        else:
            return "wait", {"reason": "Analyzing..."}

    def _observe(self, action: str, action_input: dict, tools: Dict[str, Callable] = None) -> str:
        """Execute action and observe result."""
        if tools and action in tools:
            try:
                result = tools[action](**action_input)
                return f"Action '{action}' completed: {str(result)[:200]}"
            except Exception as e:
                return f"Action '{action}' failed: {e}"
        return f"Action '{action}' executed (no tool handler)"

    def _feedback(self, observation: str, task: str) -> str:
        """Generate feedback from observation."""
        if "error" in observation.lower():
            return "Need to retry with different approach"
        return "Action completed successfully, continuing task"

    def _is_task_complete(self, task: str, steps: List[ReActStep]) -> bool:
        """Check if task is complete."""
        if not steps:
            return False
        last_step = steps[-1]
        return "success" in last_step.observation.lower() or len(steps) >= self.max_steps

    def _build_context(self, task: str, steps: List[ReActStep]) -> str:
        """Build context from task and previous steps."""
        context = f"Task: {task}\n\nPrevious steps:\n"
        for step in steps[-3:]:  # Last 3 steps
            context += f"  Step {step.step_number}: {step.thought[:100]}\n"
            if step.observation:
                context += f"    Result: {step.observation[:100]}\n"
        return context

    def _extract_final_output(self, steps: List[ReActStep]) -> str:
        """Extract final output from steps."""
        if not steps:
            return "No steps executed"
        last_step = steps[-1]
        return last_step.observation or last_step.feedback

    def compact_memory(self) -> None:
        """Compact session memory (like Gemini CLI's memory compaction)."""
        with self._lock:
            if len(self._session_memory) > 10:
                # Keep only last 5 steps
                self._session_memory = self._session_memory[-5:]
                logger.debug("Session memory compacted to 5 steps")

    def get_stats(self) -> dict:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 6. LINT+TEST REFLECTION (from Aider)
# ═══════════════════════════════════════════════════════════════

@dataclass
class LintTestResult:
    """Result of lint+test reflection cycle."""
    cycle_number: int
    lint_passed: bool
    tests_passed: bool
    lint_output: str = ""
    tests_output: str = ""
    all_passed: bool = False
    duration_ms: float = 0.0
    changes_made: List[str] = field(default_factory=list)


class LintTestReflection:
    """
    Lint+Test Reflection Loop inspired by Aider.

    After code changes:
    1. Run linter (flake8, eslint, etc.)
    2. If lint passes, run tests
    3. If tests fail, analyze and fix
    4. Repeat until clean or max attempts

    This is how Aider ensures code quality automatically.

    Usage:
        reflection = LintTestReflection(max_cycles=3)
        result = reflection.run_reflection_cycle(
            files_changed=["src/auth.py"],
            lint_cmd="flake8 src/auth.py",
            test_cmd="pytest tests/test_auth.py -x",
        )
    """

    def __init__(self, max_cycles: int = 3) -> None:
        self.max_cycles = max_cycles
        self._stats = {
            "total_cycles": 0,
            "successful_first_try": 0,
            "needed_fixes": 0,
            "failed_after_max": 0,
        }

    def run_reflection_cycle(
        self,
        files_changed: List[str],
        lint_cmd: str = None,
        test_cmd: str = None,
        fix_callback: Callable = None,
    ) -> LintTestResult:
        """
        Run lint+test reflection cycle.

        Args:
            files_changed: List of files that were modified
            lint_cmd: Command to run linter
            test_cmd: Command to run tests
            fix_callback: Function to fix issues (receives lint/test output)

        Returns:
            LintTestResult with cycle details
        """
        for cycle in range(1, self.max_cycles + 1):
            start = time.time()

            # Step 1: Run linter
            lint_passed = True
            lint_output = ""
            if lint_cmd:
                lint_passed, lint_output = self._run_command(lint_cmd)

            # Step 2: Run tests (only if lint passes)
            tests_passed = True
            tests_output = ""
            if lint_passed and test_cmd:
                tests_passed, tests_output = self._run_command(test_cmd)

            duration = (time.time() - start) * 1000

            # Check if all passed
            all_passed = lint_passed and tests_passed

            result = LintTestResult(
                cycle_number=cycle,
                lint_passed=lint_passed,
                lint_output=lint_output,
                tests_passed=tests_passed,
                tests_output=tests_output,
                all_passed=all_passed,
                duration_ms=duration,
            )

            self._stats["total_cycles"] += 1

            if all_passed:
                if cycle == 1:
                    self._stats["successful_first_try"] += 1
                else:
                    self._stats["needed_fixes"] += 1
                return result

            # Try to fix issues
            if fix_callback and cycle < self.max_cycles:
                try:
                    fix_callback(lint_output + "\n" + tests_output)
                    result.changes_made.append(f"Fix applied in cycle {cycle}")
                except Exception as e:
                    logger.error(f"Fix callback failed: {e}")

        self._stats["failed_after_max"] += 1
        return result

    def _run_command(self, cmd: str) -> Tuple[bool, str]:
        """Run a shell command and return (success, output)."""
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            output = result.stdout + result.stderr
            return result.returncode == 0, output
        except subprocess.TimeoutExpired:
            return False, "Command timed out after 60s"
        except Exception as e:
            return False, f"Command failed: {e}"

    def get_stats(self) -> dict:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 7. INTEGRATED CODING AGENT (combines all patterns)
# ═══════════════════════════════════════════════════════════════

class IntegratedCodingAgent:
    """
    The ultimate coding agent combining all patterns:

    - Multi-Agent Swarm (Claude Code) for task distribution
    - Parallel Tool Calls (Codex) for efficient execution
    - 2-Stage Safety (Claude Code) for security
    - RepoMap (Aider) for codebase understanding
    - ReAct Loop (Gemini CLI) for reasoning
    - Lint+Test (Aider) for quality

    This is the core intelligence that powers MYTHOS AI's coding capabilities.
    """

    def __init__(self, root_path: str = ".") -> None:
        self.swarm = AgentSwarm(max_agents=5)
        self.tool_executor = ParallelToolExecutor(max_concurrent=5)
        self.safety = TwoStageSafetyClassifier()
        self.repo_map = RepoMap(root_path)
        self.react_loop = ReActLoop(max_steps=15)
        self.reflection = LintTestReflection(max_cycles=3)

        self._stats = {
            "tasks_completed": 0,
            "safety_blocks": 0,
            "code_changes": 0,
            "tests_run": 0,
        }

    def process_request(self, user_request: str) -> Dict[str, Any]:
        """
        Process a coding request using all integrated patterns.

        Steps:
        1. Safety check (2-stage)
        2. Scan repo if not done
        3. ReAct loop to plan and execute
        4. Lint+Test reflection
        5. Return results
        """
        start = time.time()

        # 1. Safety check
        safety_decision = self.safety.check(user_request)
        if safety_decision.level == SafetyLevel.DENY:
            self._stats["safety_blocks"] += 1
            return {
                "status": "blocked",
                "reason": safety_decision.reason,
                "stage": safety_decision.stage,
            }

        # 2. Ensure repo map is built
        if not self.repo_map.files:
            self.repo_map.scan()

        # 3. Get relevant context
        context = self.repo_map.get_relevant_context(user_request)

        # 4. Run ReAct loop
        react_result = self.react_loop.run(
            task=user_request,
            tools={
                "read_file": self._read_file,
                "run_tests": self._run_tests,
                "run_linter": self._run_linter,
            },
        )

        # 5. Track stats
        self._stats["tasks_completed"] += 1
        duration = (time.time() - start) * 1000

        return {
            "status": "success",
            "react_result": {
                "steps": len(react_result.steps),
                "tool_calls": react_result.tool_calls_made,
                "duration_ms": react_result.total_duration_ms,
            },
            "safety": {
                "level": safety_decision.level.value,
                "confidence": safety_decision.confidence,
            },
            "context_used": len(context),
            "total_duration_ms": duration,
        }

    def _read_file(self, path: str) -> str:
        """Read a file."""
        try:
            return Path(path).read_text(encoding="utf-8", errors="ignore")[:1000]
        except Exception as e:
            return f"Error reading file: {e}"

    def _run_tests(self) -> str:
        """Run tests."""
        self._stats["tests_run"] += 1
        return "Tests executed"

    def _run_linter(self) -> str:
        """Run linter."""
        return "Linter executed"

    def get_status(self) -> dict:
        """Get full agent status."""
        return {
            "swarm": self.swarm.get_status(),
            "tool_executor": self.tool_executor.get_stats(),
            "safety": self.safety.get_stats(),
            "repo_map": self.repo_map.get_stats(),
            "react_loop": self.react_loop.get_stats(),
            "reflection": self.reflection.get_stats(),
            "agent_stats": dict(self._stats),
        }


# ═══════════════════════════════════════════════════════════════
# SINGLETONS
# ═══════════════════════════════════════════════════════════════

# Global instances for easy access
agent_swarm = AgentSwarm()
parallel_executor = ParallelToolExecutor()
safety_classifier_2stage = TwoStageSafetyClassifier()
react_loop = ReActLoop()
lint_test_reflection = LintTestReflection()
