"""
╔══════════════════════════════════════════════════════════════╗
║     GIT INTEGRATION - Codex-style Git Workflow              ║
║                                                              ║
║ Git-aware module that provides:                              ║
║ - Auto-detect branch status on startup                       ║
║ - Create branches for tasks                                  ║
║ - Commit changes with descriptive messages                   ║
║ - Diff and status inspection                                 ║
║ - Worktree management for parallel tasks                     ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import subprocess
import logging
import threading
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class GitStatus:
    branch: str = ""
    is_clean: bool = True
    modified_files: List[str] = field(default_factory=list)
    staged_files: List[str] = field(default_factory=list)
    untracked_files: List[str] = field(default_factory=list)
    ahead: int = 0
    behind: int = 0
    last_commit: str = ""
    last_commit_msg: str = ""
    is_git_repo: bool = False


class GitIntegration:
    """
    Git-aware module for Codex-style workflows.
    
    Provides safe Git operations:
    - Status inspection
    - Branch management
    - Commit creation
    - Diff generation
    """

    def __init__(self, repo_dir: str = None) -> None:
        self._lock = threading.Lock()
        self._repo_dir = repo_dir or os.getcwd()
        self._stats = {
            "total_commits": 0,
            "total_branches_created": 0,
            "total_diffs": 0,
        }

    def _run(self, args: List[str], timeout: int = 30) -> Tuple[bool, str]:
        """Run a git command and return (success, output)."""
        try:
            result = subprocess.run(
                ["git"] + args,
                cwd=self._repo_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.returncode == 0, result.stdout.strip()
        except FileNotFoundError:
            return False, "git not found"
        except subprocess.TimeoutExpired:
            return False, "git command timed out"
        except Exception as e:
            return False, str(e)

    def get_status(self) -> GitStatus:
        """Get current Git repository status."""
        status = GitStatus()

        # Check if in a git repo
        ok, _ = self._run(["rev-parse", "--git-dir"])
        if not ok:
            return status

        status.is_git_repo = True

        # Get branch name
        ok, branch = self._run(["rev-parse", "--abbrev-ref", "HEAD"])
        if ok:
            status.branch = branch

        # Get status
        ok, output = self._run(["status", "--porcelain"])
        if ok:
            for line in output.split('\n'):
                if not line.strip():
                    continue
                flag = line[:2]
                filepath = line[3:]
                if flag[0] in ('M', 'A', 'D', 'R', 'C'):
                    status.staged_files.append(filepath)
                if flag[1] == 'M':
                    status.modified_files.append(filepath)
                if flag == '??':
                    status.untracked_files.append(filepath)
            status.is_clean = len(status.staged_files) == 0 and len(status.modified_files) == 0

        # Get ahead/behind
        ok, output = self._run(["rev-list", "--left-right", "--count", "HEAD...@{upstream}"])
        if ok:
            parts = output.split('\t')
            if len(parts) == 2:
                status.ahead = int(parts[0])
                status.behind = int(parts[1])

        # Get last commit
        ok, commit_hash = self._run(["rev-parse", "--short", "HEAD"])
        if ok:
            status.last_commit = commit_hash

        ok, commit_msg = self._run(["log", "-1", "--pretty=%s"])
        if ok:
            status.last_commit_msg = commit_msg

        return status

    def create_branch(self, branch_name: str) -> bool:
        """Create and checkout a new branch."""
        ok, _ = self._run(["checkout", "-b", branch_name])
        if ok:
            with self._lock:
                self._stats["total_branches_created"] += 1
            logger.info("Created branch: %s", branch_name)
        return ok

    def commit(self, message: str, add_all: bool = True) -> Tuple[bool, str]:
        """Create a commit with the given message."""
        if add_all:
            self._run(["add", "-A"])

        ok, output = self._run(["commit", "-m", message])
        if ok:
            with self._lock:
                self._stats["total_commits"] += 1
            # Extract commit hash
            _, hash_output = self._run(["rev-parse", "--short", "HEAD"])
            logger.info("Committed: %s (%s)", message[:50], hash_output)
            return True, hash_output
        return False, output

    def diff(self, file_path: str = None, staged: bool = False) -> str:
        """Get diff of changes."""
        args = ["diff"]
        if staged:
            args.append("--staged")
        if file_path:
            args.append(file_path)
        
        ok, output = self._run(args)
        with self._lock:
            self._stats["total_diffs"] += 1
        return output if ok else ""

    def get_recent_commits(self, count: int = 10) -> List[Dict]:
        """Get recent commit history."""
        ok, output = self._run([
            "log", f"-{count}", "--pretty=format:%h|%s|%an|%ai"
        ])
        if not ok:
            return []

        commits = []
        for line in output.split('\n'):
            if '|' in line:
                parts = line.split('|', 3)
                if len(parts) == 4:
                    commits.append({
                        "hash": parts[0],
                        "message": parts[1],
                        "author": parts[2],
                        "date": parts[3],
                    })
        return commits

    def stage_files(self, files: List[str]) -> bool:
        """Stage specific files."""
        ok, _ = self._run(["add"] + files)
        return ok

    def stash(self, message: str = "") -> bool:
        """Stash current changes."""
        args = ["stash"]
        if message:
            args.extend(["push", "-m", message])
        ok, _ = self._run(args)
        return ok

    def stash_pop(self) -> bool:
        """Pop the most recent stash."""
        ok, _ = self._run(["stash", "pop"])
        return ok

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)


# Singleton
git_integration = GitIntegration()