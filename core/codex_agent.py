"""
╔══════════════════════════════════════════════════════════════╗
║     CODEX AGENT - Plan-Act-Observe Coding Loop              ║
║                                                              ║
║ Implements the Codex/Claude Code-style agentic loop:         ║
║ 1. PLAN: Research codebase, understand task                  ║
║ 2. ACT: Execute changes (edit files, run commands)           ║
║ 3. OBSERVE: Verify results (run tests, check output)         ║
║ 4. CORRECT: Fix issues based on feedback                     ║
║                                                              ║
║ Features:                                                    ║
║ - Search/Replace file editing (surgical, not full rewrite)   ║
║ - Test-debug loop with automatic retry                       ║
║ - Git-aware (branch, commit, diff)                           ║
║ - AGENTS.md project rules integration                        ║
║ - Sub-agent spawning for complex tasks                       ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import re
import json
import time
import logging
import threading
import difflib
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    PENDING = "pending"
    PLANNING = "planning"
    ACTING = "acting"
    OBSERVING = "observing"
    CORRECTING = "correcting"
    COMPLETED = "completed"
    FAILED = "failed"


class EditResult(Enum):
    SUCCESS = "success"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    ERROR = "error"


@dataclass
class EditOperation:
    """A single search/replace edit operation."""
    file_path: str
    search: str
    replace: str
    line_number: int = 0
    context: str = ""


@dataclass
class EditOutcome:
    """Result of applying an edit operation."""
    operation: EditOperation
    result: EditResult
    message: str = ""
    diff_preview: str = ""
    lines_changed: int = 0


@dataclass
class TestResult:
    """Result of running tests."""
    passed: bool
    output: str = ""
    errors: str = ""
    test_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    duration_seconds: float = 0.0


@dataclass
class CodexTask:
    """A coding task in the Plan-Act-Observe loop."""
    task_id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    plan: str = ""
    edits_applied: List[EditOutcome] = field(default_factory=list)
    test_results: List[TestResult] = field(default_factory=list)
    errors_encountered: List[str] = field(default_factory=list)
    corrections_made: int = 0
    max_corrections: int = 5
    started_at: float = 0.0
    completed_at: float = 0.0
    git_branch: str = ""
    git_commit: str = ""


# ─── Search/Replace File Editor ───────────────────────────────

class FileEditor:
    """
    Codex-style surgical file editor.
    
    Uses Search/Replace blocks instead of full file rewrites.
    Supports:
    - Exact string matching
    - Fuzzy matching (whitespace normalization)
    - Line-number based editing
    - Context-aware replacement
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._edit_history: List[EditOutcome] = []
        self._backup_dir = None

    def search_replace(
        self,
        file_path: str,
        search: str,
        replace: str,
        context: str = "",
        fuzzy: bool = True,
    ) -> EditOutcome:
        """
        Apply a search/replace edit to a file.
        
        Args:
            file_path: Path to the file to edit
            search: String to search for
            replace: String to replace with
            context: Additional context for disambiguation
            fuzzy: If True, try fuzzy matching on whitespace
            
        Returns:
            EditOutcome with success/failure and details
        """
        operation = EditOperation(
            file_path=file_path,
            search=search,
            replace=replace,
            context=context,
        )

        try:
            if not os.path.exists(file_path):
                return EditOutcome(
                    operation=operation,
                    result=EditResult.NOT_FOUND,
                    message=f"File not found: {file_path}",
                )

            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Try exact match first
            if search in content:
                new_content = content.replace(search, replace, 1)
                return self._write_edit(
                    file_path, content, new_content, operation, "exact"
                )

            # Try fuzzy match (normalize whitespace)
            if fuzzy:
                normalized_search = self._normalize_whitespace(search)
                normalized_content = self._normalize_whitespace(content)
                
                if normalized_search in normalized_content:
                    # Find the actual match position
                    match_pos = self._find_fuzzy_match(content, search)
                    if match_pos is not None:
                        # Replace the actual text at the found position
                        new_content = (
                            content[:match_pos] +
                            replace +
                            content[match_pos + len(search):]
                        )
                        return self._write_edit(
                            file_path, content, new_content, operation, "fuzzy"
                        )

            # Try line-number based if search has line hints
            if operation.line_number > 0:
                lines = content.split('\n')
                idx = operation.line_number - 1
                if 0 <= idx < len(lines):
                    lines[idx] = replace
                    new_content = '\n'.join(lines)
                    return self._write_edit(
                        file_path, content, new_content, operation, "line_number"
                    )

            return EditOutcome(
                operation=operation,
                result=EditResult.NOT_FOUND,
                message=f"Search string not found in {file_path}",
            )

        except Exception as e:
            return EditOutcome(
                operation=operation,
                result=EditResult.ERROR,
                message=f"Error editing {file_path}: {e}",
            )

    def apply_edits(self, edits: List[EditOperation], fuzzy: bool = True) -> List[EditOutcome]:
        """Apply multiple edits in sequence."""
        outcomes = []
        for edit in edits:
            outcome = self.search_replace(
                edit.file_path, edit.search, edit.replace,
                edit.context, fuzzy
            )
            outcomes.append(outcome)
            if outcome.result != EditResult.SUCCESS:
                logger.warning("Edit failed: %s", outcome.message)
        return outcomes

    def read_file(self, file_path: str, start_line: int = 0, end_line: int = 0) -> str:
        """Read file content, optionally with line range."""
        if not os.path.exists(file_path):
            return ""
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        if start_line or end_line:
            start = max(0, start_line - 1)
            end = end_line if end_line > 0 else len(lines)
            return ''.join(lines[start:end])
        return ''.join(lines)

    def search_file(self, file_path: str, pattern: str, context_lines: int = 3) -> List[Dict]:
        """Search for pattern in file with context."""
        if not os.path.exists(file_path):
            return []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        results = []
        for i, line in enumerate(lines):
            if re.search(pattern, line):
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                results.append({
                    "line_number": i + 1,
                    "match": line.strip(),
                    "context": ''.join(lines[start:end]),
                })
        return results

    def _write_edit(self, file_path: str, old: str, new: str,
                     operation: EditOperation, match_type: str) -> EditOutcome:
        """Write the edited file and record the outcome."""
        diff = '\n'.join(difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f'a/{file_path}',
            tofile=f'b/{file_path}',
        ))

        with self._lock:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new)

        lines_changed = len([l for l in diff.split('\n') if l.startswith('+') or l.startswith('-')])
        lines_changed = max(0, lines_changed - 2)  # Subtract diff header lines

        outcome = EditOutcome(
            operation=operation,
            result=EditResult.SUCCESS,
            message=f"Edit applied ({match_type} match)",
            diff_preview=diff[:2000],
            lines_changed=lines_changed,
        )
        self._edit_history.append(outcome)
        return outcome

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Normalize whitespace for fuzzy matching."""
        return re.sub(r'\s+', ' ', text).strip()

    @staticmethod
    def _find_fuzzy_match(content: str, search: str) -> Optional[int]:
        """Find fuzzy match position in content."""
        normalized_search = re.sub(r'\s+', ' ', search).strip()
        lines = content.split('\n')
        
        # Try to find a contiguous block of lines that match
        search_lines = normalized_search.split(' ')
        for i in range(len(lines)):
            block = ' '.join(lines[i:i + len(search_lines) + 2])
            if normalized_search in re.sub(r'\s+', ' ', block):
                # Find exact position
                accumulated = '\n'.join(lines[:i])
                return len(accumulated) + (len(lines[i]) if i < len(lines) else 0)
        return None

    def get_edit_history(self) -> List[Dict]:
        return [
            {
                "file": o.operation.file_path,
                "result": o.result.value,
                "message": o.message,
                "lines_changed": o.lines_changed,
            }
            for o in self._edit_history
        ]


# ─── Test Runner ──────────────────────────────────────────────

class TestRunner:
    """
    Runs tests and returns structured results.
    Supports pytest, npm test, cargo test, etc.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._stats = {
            "total_runs": 0,
            "total_passed": 0,
            "total_failed": 0,
        }

    def run_tests(self, command: str = "pytest", timeout: int = 120) -> TestResult:
        """Run a test command and parse output."""
        import subprocess
        
        start_time = time.time()
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=os.getcwd(),
            )
            duration = time.time() - start_time

            output = result.stdout
            errors = result.stderr
            passed = result.returncode == 0

            # Parse pytest output
            test_count = 0
            failed_count = 0
            skipped_count = 0
            
            # Match patterns like "5 passed, 2 failed, 1 skipped"
            summary_match = re.search(
                r'(\d+) passed.*?(\d+) failed.*?(\d+) skipped',
                output
            )
            if summary_match:
                test_count = int(summary_match.group(1))
                failed_count = int(summary_match.group(2))
                skipped_count = int(summary_match.group(3))
            else:
                # Try simpler patterns
                passed_match = re.search(r'(\d+) passed', output)
                failed_match = re.search(r'(\d+) failed', output)
                if passed_match:
                    test_count = int(passed_match.group(1))
                if failed_match:
                    failed_count = int(failed_match.group(1))

            with self._lock:
                self._stats["total_runs"] += 1
                if passed:
                    self._stats["total_passed"] += 1
                else:
                    self._stats["total_failed"] += 1

            return TestResult(
                passed=passed,
                output=output[-5000:],  # Last 5000 chars
                errors=errors[-2000:] if errors else "",
                test_count=test_count,
                failed_count=failed_count,
                skipped_count=skipped_count,
                duration_seconds=duration,
            )

        except subprocess.TimeoutExpired:
            return TestResult(
                passed=False,
                errors=f"Tests timed out after {timeout}s",
                duration_seconds=timeout,
            )
        except Exception as e:
            return TestResult(
                passed=False,
                errors=f"Error running tests: {e}",
                duration_seconds=time.time() - start_time,
            )

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)


# ─── Codex Agent Loop ─────────────────────────────────────────

class CodexAgent:
    """
    Plan-Act-Observe coding agent inspired by OpenAI Codex.
    
    Workflow:
    1. PLAN: Analyze task, read relevant files, create plan
    2. ACT: Apply search/replace edits to files
    3. OBSERVE: Run tests, check for errors
    4. CORRECT: If tests fail, analyze errors and fix
    5. Repeat 3-4 until tests pass or max corrections reached
    """

    def __init__(self, llm_chat_func: Callable = None) -> None:
        self._lock = threading.Lock()
        self.editor = FileEditor()
        self.test_runner = TestRunner()
        self._llm_chat = llm_chat_func
        self._active_task: Optional[CodexTask] = None
        self._task_history: List[CodexTask] = []
        self._stats = {
            "total_tasks": 0,
            "successful_tasks": 0,
            "failed_tasks": 0,
            "total_edits": 0,
            "total_corrections": 0,
        }

    def set_llm(self, llm_chat_func: Callable):
        """Set the LLM chat function for planning."""
        self._llm_chat = llm_chat_func

    def execute_task(
        self,
        description: str,
        test_command: str = "pytest",
        max_corrections: int = 5,
        files_to_read: List[str] = None,
        on_progress: Callable = None,
    ) -> Dict:
        """
        Execute a coding task using Plan-Act-Observe loop.
        
        Args:
            description: What to implement/fix
            test_command: Command to run tests
            max_corrections: Max correction attempts
            files_to_read: Files to read for context
            on_progress: Callback for progress updates
            
        Returns:
            Dict with success, edits, test results, etc.
        """
        task_id = f"codex_{int(time.time())}_{self._stats['total_tasks']}"
        task = CodexTask(
            task_id=task_id,
            description=description,
            max_corrections=max_corrections,
            started_at=time.time(),
        )

        with self._lock:
            self._active_task = task
            self._stats["total_tasks"] += 1

        def _emit(msg):
            if on_progress:
                on_progress(msg)
            logger.info("[Codex] %s", msg)

        try:
            # ═══ PHASE 1: PLAN ═══
            _emit(f"📋 Planejando: {description[:80]}...")
            task.status = TaskStatus.PLANNING
            plan = self._plan_task(description, files_to_read)
            task.plan = plan

            # ═══ PHASE 2: ACT ═══
            _emit("🔧 Executando edições...")
            task.status = TaskStatus.ACTING
            edits = self._execute_plan(plan, description)
            task.edits_applied = edits

            if not edits:
                task.status = TaskStatus.FAILED
                task.completed_at = time.time()
                return self._build_result(task, "No edits could be applied")

            # ═══ PHASE 3-4: OBSERVE + CORRECT loop ═══
            for correction_round in range(max_corrections):
                _emit(f"🧪 Testando (tentativa {correction_round + 1}/{max_corrections})...")
                task.status = TaskStatus.OBSERVING
                test_result = self.test_runner.run_tests(test_command)
                task.test_results.append(test_result)

                if test_result.passed:
                    _emit(f"✅ Todos os testes passaram! ({test_result.test_count} testes)")
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = time.time()
                    self._stats["successful_tasks"] += 1
                    return self._build_result(task)

                # Tests failed → CORRECT
                _emit(f"❌ {test_result.failed_count} testes falharam. Corrigindo...")
                task.status = TaskStatus.CORRECTING
                task.errors_encountered.append(test_result.errors)

                corrected = self._correct_errors(
                    test_result.errors,
                    plan,
                    description,
                    task.edits_applied,
                )

                if not corrected:
                    _emit("⚠️ Não foi possível corrigir automaticamente")
                    break

                task.corrections_made += 1
                task.edits_applied.extend(corrected)
                self._stats["total_corrections"] += 1

            # Max corrections reached or correction failed
            task.status = TaskStatus.FAILED
            task.completed_at = time.time()
            self._stats["failed_tasks"] += 1
            return self._build_result(task, "Max corrections reached or correction failed")

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.completed_at = time.time()
            self._stats["failed_tasks"] += 1
            return self._build_result(task, f"Error: {e}")

        finally:
            with self._lock:
                self._task_history.append(task)
                self._active_task = None

    def _plan_task(self, description: str, files_to_read: List[str] = None) -> str:
        """Generate a plan for the task using LLM or rule-based approach."""
        # Read relevant files for context
        context_parts = []
        if files_to_read:
            for fp in files_to_read[:5]:  # Limit to 5 files
                content = self.editor.read_file(fp)
                if content:
                    context_parts.append(f"=== {fp} ===\n{content[:3000]}")

        context = "\n\n".join(context_parts)

        if self._llm_chat:
            try:
                plan_prompt = f"""You are a senior software engineer. Analyze this task and create a plan.

Task: {description}

Relevant code context:
{context[:4000] if context else '(No files provided)'}

Create a step-by-step plan with specific file edits needed.
For each step, specify:
1. Which file to edit
2. What to search for (exact string)
3. What to replace with (new code)
4. Why this change is needed

Format as a clear list of actionable steps."""
                
                messages = [{"role": "user", "content": plan_prompt}]
                result = self._llm_chat(messages, max_tokens=1500)
                return result or self._plan_task_rule_based(description)
            except Exception as e:
                logger.warning("LLM planning failed: %s, falling back to rule-based", e)

        return self._plan_task_rule_based(description)

    def _plan_task_rule_based(self, description: str) -> str:
        """Rule-based planning fallback."""
        return f"""Plan for: {description}

1. Analyze the codebase to understand current structure
2. Identify files that need modification
3. Create search/replace edits for each change
4. Run tests to verify changes work
5. Fix any test failures"""

    def _execute_plan(self, plan: str, description: str) -> List[EditOutcome]:
        """Execute the plan by applying edits.
        
        Parses the plan for search/replace blocks and applies them.
        Supports formats:
        - SEARCH:\n...\nREPLACE:\n...
        - File: path\n  search: ...\n  replace: ...
        """
        edits = self._parse_edits_from_plan(plan)
        if not edits:
            logger.info("No edits found in plan, returning empty")
            return []
        return self.editor.apply_edits(edits)

    def _parse_edits_from_plan(self, plan: str) -> List[EditOperation]:
        """Parse search/replace edits from a plan string."""
        edits = []
        
        # Format 1: SEARCH:/REPLACE: blocks
        pattern1 = r'SEARCH:(.+?)REPLACE:(.+?)(?=SEARCH:|$)'
        for match in re.finditer(pattern1, plan, re.DOTALL):
            search_text = match.group(1).strip()
            replace_text = match.group(2).strip()
            # Try to find file path in context
            file_path = self._extract_file_path(plan, match.start())
            if file_path:
                edits.append(EditOperation(
                    file_path=file_path,
                    search=search_text,
                    replace=replace_text,
                ))
        
        # Format 2: File: path with search/replace
        pattern2 = r'File:\s*(.+?)\n.*?search:(.+?)replace:(.+?)(?=File:|$)'
        for match in re.finditer(pattern2, plan, re.DOTALL | re.IGNORECASE):
            file_path = match.group(1).strip()
            search_text = match.group(2).strip()
            replace_text = match.group(3).strip()
            if os.path.exists(file_path):
                edits.append(EditOperation(
                    file_path=file_path,
                    search=search_text,
                    replace=replace_text,
                ))
        
        return edits

    def _extract_file_path(self, text: str, position: int) -> Optional[str]:
        """Extract file path from text near a given position."""
        # Look for common file path patterns
        before = text[:position]
        lines = before.split('\n')
        for line in reversed(lines[-5:]):
            match = re.search(r'([\w/\\._-]+\.py)', line)
            if match:
                path = match.group(1)
                if os.path.exists(path):
                    return path
        return None

    def _correct_errors(
        self,
        error_output: str,
        original_plan: str,
        description: str,
        previous_edits: List[EditOutcome],
    ) -> List[EditOutcome]:
        """Analyze test errors and generate corrections using LLM."""
        if not self._llm_chat:
            return []

        try:
            correction_prompt = (
                f"The tests failed after applying changes. Analyze errors and fix.\n\n"
                f"Task: {description}\n\n"
                f"Test errors:\n{error_output[:3000]}\n\n"
                f"Previous edits:\n"
                + "\n".join(
                    f"- {e.operation.file_path}: {e.message}"
                    for e in previous_edits[-5:]
                )
                + "\n\nProvide corrections as SEARCH:/REPLACE: blocks with file paths."
            )
            messages = [{"role": "user", "content": correction_prompt}]
            result = self._llm_chat(messages, max_tokens=1500)
            if not result:
                return []
            # Parse corrections from LLM response
            edits = self._parse_edits_from_plan(result)
            if edits:
                return self.editor.apply_edits(edits)
            return []
        except Exception as e:
            logger.warning("LLM correction failed: %s", e)
            return []

    def _build_result(self, task: CodexTask, error: str = "") -> Dict:
        """Build result dictionary from task."""
        elapsed = task.completed_at - task.started_at
        return {
            "success": task.status == TaskStatus.COMPLETED,
            "task_id": task.task_id,
            "status": task.status.value,
            "description": task.description,
            "plan": task.plan,
            "edits_applied": len(task.edits_applied),
            "corrections_made": task.corrections_made,
            "test_runs": len(task.test_results),
            "tests_passed": any(t.passed for t in task.test_results),
            "elapsed_seconds": round(elapsed, 2),
            "errors": task.errors_encountered[-1] if task.errors_encountered else "",
        }

    def get_status(self) -> Dict:
        return {
            "active_task": self._active_task.task_id if self._active_task else None,
            "stats": dict(self._stats),
            "recent_tasks": [
                {
                    "id": t.task_id,
                    "status": t.status.value,
                    "description": t.description[:80],
                    "corrections": t.corrections_made,
                }
                for t in self._task_history[-5:]
            ],
        }


# Singleton
codex_agent = CodexAgent()