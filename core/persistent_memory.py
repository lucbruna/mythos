"""
╔══════════════════════════════════════════════════════════════╗
║     PERSISTENT MEMORY - MEMORY.md System (Codex-style)      ║
║                                                              ║
║ Cross-session memory that survives restarts.                 ║
║ Stores project insights, build commands, debugging history,  ║
║ coding patterns, and architectural decisions.                ║
╚══════════════════════════════════════════════════════════════╝

Inspired by Claude Code's MEMORY.md:
- Auto-captures project-specific insights
- Persists across sessions
- Injected into system prompt for continuity
"""

import os
import json
import time
import logging
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    key: str
    value: str
    category: str  # build, debug, architecture, pattern, preference
    created_at: float = 0.0
    updated_at: float = 0.0
    access_count: int = 0
    importance: float = 0.5  # 0.0 to 1.0


class PersistentMemory:
    """
    Cross-session memory that persists project insights.
    
    Categories:
    - build: Build commands, dependencies, setup steps
    - debug: Common errors and their fixes
    - architecture: Architectural decisions and patterns
    - pattern: Coding patterns and conventions
    - preference: User preferences and settings
    """

    def __init__(self, memory_dir: str = None) -> None:
        self._lock = threading.Lock()
        self._memory_dir = memory_dir or os.path.join(
            os.getcwd(), "data", "memory"
        )
        os.makedirs(self._memory_dir, exist_ok=True)
        self._entries: Dict[str, MemoryEntry] = {}
        self._file = os.path.join(self._memory_dir, "memory.md")
        self._json_file = os.path.join(self._memory_dir, "memory.json")
        self._load()

    def _load(self):
        """Load memory from disk (thread-safe)."""
        with self._lock:
            # Try JSON first (structured)
            if os.path.exists(self._json_file):
                try:
                    with open(self._json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    for item in data.get("entries", []):
                        entry = MemoryEntry(**item)
                        self._entries[entry.key] = entry
                    return
                except Exception as e:
                    logger.warning("Error loading memory.json: %s", e)

            # Fallback to MEMORY.md (text format)
            if os.path.exists(self._file):
                try:
                    with open(self._file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self._parse_markdown(content)
                except Exception as e:
                    logger.warning("Error loading MEMORY.md: %s", e)

    def _save(self):
        """Save memory to disk."""
        with self._lock:
            # Save as JSON (structured)
            try:
                data = {
                    "entries": [
                        {
                            "key": e.key,
                            "value": e.value,
                            "category": e.category,
                            "created_at": e.created_at,
                            "updated_at": e.updated_at,
                            "access_count": e.access_count,
                            "importance": e.importance,
                        }
                        for e in self._entries.values()
                    ],
                    "last_updated": time.time(),
                }
                with open(self._json_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.error("Error saving memory.json: %s", e)

            # Also save as MEMORY.md (human-readable)
            try:
                content = self._to_markdown()
                with open(self._file, 'w', encoding='utf-8') as f:
                    f.write(content)
            except Exception as e:
                logger.error("Error saving MEMORY.md: %s", e)

    def _parse_markdown(self, content: str):
        """Parse MEMORY.md format."""
        current_category = "general"
        for line in content.split('\n'):
            if line.startswith('## '):
                current_category = line[3:].strip().lower()
            elif line.startswith('- ') and ':' in line:
                parts = line[2:].split(':', 1)
                if len(parts) == 2:
                    key = parts[0].strip()
                    value = parts[1].strip()
                    self._entries[key] = MemoryEntry(
                        key=key,
                        value=value,
                        category=current_category,
                        created_at=time.time(),
                        updated_at=time.time(),
                    )

    def _to_markdown(self) -> str:
        """Convert memory to MEMORY.md format."""
        lines = ["# Project Memory", ""]
        
        categories = {}
        for entry in self._entries.values():
            cat = entry.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(entry)

        for cat, entries in sorted(categories.items()):
            lines.append(f"## {cat.title()}")
            for entry in sorted(entries, key=lambda e: -e.importance):
                lines.append(f"- {entry.key}: {entry.value}")
            lines.append("")

        return "\n".join(lines)

    def remember(self, key: str, value: str, category: str = "pattern",
                 importance: float = 0.5):
        """Store a memory entry."""
        now = time.time()
        with self._lock:
            if key in self._entries:
                self._entries[key].value = value
                self._entries[key].updated_at = now
                self._entries[key].importance = max(
                    self._entries[key].importance, importance
                )
            else:
                self._entries[key] = MemoryEntry(
                    key=key,
                    value=value,
                    category=category,
                    created_at=now,
                    updated_at=now,
                    importance=importance,
                )
        self._save()

    def recall(self, key: str) -> Optional[str]:
        """Recall a memory by key."""
        with self._lock:
            entry = self._entries.get(key)
            if entry:
                entry.access_count += 1
                entry.updated_at = time.time()
                return entry.value
        return None

    def search(self, query: str, category: str = None) -> List[Dict]:
        """Search memory entries by query."""
        results = []
        query_lower = query.lower()
        with self._lock:
            for entry in self._entries.values():
                if category and entry.category != category:
                    continue
                if (query_lower in entry.key.lower() or
                    query_lower in entry.value.lower()):
                    results.append({
                        "key": entry.key,
                        "value": entry.value,
                        "category": entry.category,
                        "importance": entry.importance,
                    })
        return sorted(results, key=lambda r: -r["importance"])

    def get_by_category(self, category: str) -> List[Dict]:
        """Get all entries in a category."""
        with self._lock:
            return [
                {"key": e.key, "value": e.value, "importance": e.importance}
                for e in self._entries.values()
                if e.category == category
            ]

    def forget(self, key: str) -> bool:
        """Remove a memory entry."""
        with self._lock:
            if key in self._entries:
                del self._entries[key]
                self._save()
                return True
        return False

    def build_context(self) -> str:
        """Build context string for injection into prompts."""
        if not self._entries:
            return ""
        
        parts = ["## Project Memory (persistent across sessions):"]
        
        # Group by category, sort by importance
        categories = {}
        for entry in self._entries.values():
            cat = entry.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(entry)

        for cat in ["build", "debug", "architecture", "pattern", "preference"]:
            entries = categories.get(cat, [])
            if not entries:
                continue
            sorted_entries = sorted(entries, key=lambda e: -e.importance)[:5]
            for entry in sorted_entries:
                parts.append(f"- [{cat}] {entry.key}: {entry.value[:200]}")

        return "\n".join(parts)

    def get_stats(self) -> dict:
        with self._lock:
            categories = {}
            for e in self._entries.values():
                categories[e.category] = categories.get(e.category, 0) + 1
            return {
                "total_entries": len(self._entries),
                "by_category": categories,
            }


# Singleton
persistent_memory = PersistentMemory()