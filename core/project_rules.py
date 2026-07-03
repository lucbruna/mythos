"""
╔══════════════════════════════════════════════════════════════╗
║       PROJECT RULES - AGENTS.md System (Codex-style)        ║
║                                                              ║
║ Loads project-specific rules from AGENTS.md files that       ║
║ guide agent behavior, coding standards, and validation.      ║
╚══════════════════════════════════════════════════════════════╝

Inspired by OpenAI Codex's AGENTS.md system:
- Files placed in directory tree guide agent behavior
- Nested AGENTS.md files override parent rules
- Rules include coding standards, test commands, architecture
"""

import os
import re
import time
import json
import logging
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ProjectRule:
    """A single project rule loaded from AGENTS.md."""
    key: str
    value: str
    source_file: str
    priority: int = 0  # Higher = more important
    category: str = "general"  # general, coding, testing, architecture


@dataclass
class ProjectRuleset:
    """Complete set of rules loaded from AGENTS.md hierarchy."""
    rules: Dict[str, ProjectRule] = field(default_factory=dict)
    root_dir: str = ""
    files_loaded: List[str] = field(default_factory=list)
    loaded_at: float = 0.0

    def get(self, key: str, default: str = "") -> str:
        rule = self.rules.get(key)
        return rule.value if rule else default

    def get_by_category(self, category: str) -> Dict[str, str]:
        return {
            k: v.value for k, v in self.rules.items()
            if v.category == category
        }

    def get_coding_standards(self) -> str:
        parts = []
        for k, v in sorted(self.rules.items()):
            if v.category in ("coding", "architecture"):
                parts.append(f"- {k}: {v.value}")
        return "\n".join(parts) if parts else ""

    def get_test_commands(self) -> List[str]:
        test_rule = self.rules.get("test_commands")
        if test_rule:
            return [cmd.strip() for cmd in test_rule.value.split(",")]
        return []

    def get_validation_commands(self) -> List[str]:
        val_rule = self.rules.get("validation_commands")
        if val_rule:
            return [cmd.strip() for cmd in val_rule.value.split(",")]
        return []


class ProjectRulesManager:
    """
    Loads and manages AGENTS.md files from the project tree.
    
    AGENTS.md format (simple key-value):
    ```markdown
    # Project Rules
    
    ## Coding Standards
    - coding_style: Use snake_case for Python, camelCase for JS
    - max_line_length: 120
    - lint_command: flake8 --max-line-length 120
    
    ## Testing
    - test_commands: pytest, npm test
    - validation_commands: mypy, ruff check
    - require_tests: true
    
    ## Architecture
    - prefer_composition: true
    - max_function_length: 50
    - max_file_length: 500
    
    ## Security
    - no_eval: true
    - no_exec: false
    - sandbox_required: true
    ```
    """

    def __init__(self, base_dir: str = None) -> None:
        self._lock = threading.Lock()
        self._base_dir = base_dir or os.getcwd()
        self._ruleset: Optional[ProjectRuleset] = None
        self._last_load = 0
        self._cache_ttl = 60  # Reload every 60 seconds

    def load_rules(self, force: bool = False) -> ProjectRuleset:
        """Load AGENTS.md files from project tree."""
        now = time.time()
        if not force and self._ruleset and (now - self._last_load) < self._cache_ttl:
            return self._ruleset

        ruleset = ProjectRuleset(root_dir=self._base_dir)

        # Walk directory tree to find AGENTS.md files
        agents_files = []
        for root, dirs, files in os.walk(self._base_dir):
            # Skip hidden dirs and common non-project dirs
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in
                      ('node_modules', '__pycache__', 'venv', 'models', 'downloads')]
            
            if 'AGENTS.md' in files:
                agents_files.append(os.path.join(root, 'AGENTS.md'))

        # Sort by depth (deepest first = highest priority)
        agents_files.sort(key=lambda p: p.count(os.sep), reverse=True)

        # Parse and merge rules (deepest files override parent)
        for agents_file in agents_files:
            try:
                rules = self._parse_agents_md(agents_file)
                for key, rule in rules.items():
                    # Deeper files get higher priority
                    depth = agents_file.count(os.sep)
                    rule.priority = depth
                    # Override if higher priority
                    existing = ruleset.rules.get(key)
                    if not existing or rule.priority >= existing.priority:
                        ruleset.rules[key] = rule
                ruleset.files_loaded.append(agents_file)
            except Exception as e:
                logger.warning("Error loading %s: %s", agents_file, e)

        ruleset.loaded_at = now

        with self._lock:
            self._ruleset = ruleset
            self._last_load = now

        logger.info("Loaded %d rules from %d AGENTS.md files",
                    len(ruleset.rules), len(ruleset.files_loaded))
        return ruleset

    def _parse_agents_md(self, filepath: str) -> Dict[str, ProjectRule]:
        """Parse AGENTS.md file into rules."""
        rules = {}
        current_category = "general"

        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        for line in content.split('\n'):
            line = line.strip()

            # Category headers (## Testing, ## Coding, etc.)
            if line.startswith('## '):
                current_category = line[3:].strip().lower()
                continue

            # Skip comments and empty lines
            if not line or line.startswith('#') or line.startswith('<!--'):
                continue

            # Parse key: value or - key: value
            match = re.match(r'^[-*]?\s*(\w[\w_]*)\s*[:=]\s*(.+)$', line)
            if match:
                key = match.group(1).strip()
                value = match.group(2).strip()
                rules[key] = ProjectRule(
                    key=key,
                    value=value,
                    source_file=filepath,
                    category=current_category,
                )

            # Also parse bullet points as single rules
            elif line.startswith('- ') and ': ' not in line:
                # Simple bullet → store as list item
                key = f"notes_{len(rules)}"
                rules[key] = ProjectRule(
                    key=key,
                    value=line[2:],
                    source_file=filepath,
                    category=current_category,
                )

        return rules

    def get_ruleset(self) -> ProjectRuleset:
        """Get current ruleset, loading if needed."""
        if not self._ruleset:
            return self.load_rules()
        return self._ruleset

    def inject_rules_into_prompt(self, base_prompt: str) -> str:
        """Inject project rules into a system prompt."""
        ruleset = self.get_ruleset()
        if not ruleset.rules:
            return base_prompt

        parts = [base_prompt]

        coding = ruleset.get_coding_standards()
        if coding:
            parts.append(f"\n## Project Coding Standards:\n{coding}")

        notes = ruleset.get("notes")
        if notes:
            parts.append(f"\n## Project Notes:\n{notes}")

        return "\n".join(parts)

    def get_stats(self) -> dict:
        ruleset = self.get_ruleset()
        return {
            "total_rules": len(ruleset.rules),
            "files_loaded": len(ruleset.files_loaded),
            "categories": list(set(r.category for r in ruleset.rules.values())),
        }


# Singleton
project_rules = ProjectRulesManager()