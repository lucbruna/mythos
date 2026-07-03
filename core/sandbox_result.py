"""
╔══════════════════════════════════════════════════════════════╗
║           SANDBOX RESULT - Execution Output Types            ║
╚══════════════════════════════════════════════════════════════╝

Data models for the Sandboxed Code Execution Environment.
Defines the result of sandboxed execution and configuration options.
"""

import time
from typing import Optional, List, Dict
from dataclasses import dataclass, field


class SandboxBackendType:
    """Supported sandbox backends in priority order."""
    E2B = "e2b"           # Cloud microVM (production)
    DOCKER = "docker"     # Local Docker container (dev)
    SUBPROCESS = "subprocess"  # Restricted subprocess (fallback)

    @classmethod
    def all(cls) -> List[str]:
        return [cls.E2B, cls.DOCKER, cls.SUBPROCESS]


@dataclass
class SandboxConfig:
    """Configuration for a sandbox execution."""
    timeout: int = 30                    # Max execution time in seconds
    memory_mb: int = 512                 # Memory limit in MB
    network_enabled: bool = False        # Allow network access
    write_fs_enabled: bool = False       # Allow writing to filesystem
    env_vars: Dict[str, str] = field(default_factory=dict)
    language: str = "python"             # python | javascript | shell
    preferred_backend: str = "auto"      # auto | e2b | docker | subprocess
    sandbox_dir: str = "/tmp/sandbox"    # Working directory inside sandbox
    max_output_chars: int = 100_000      # Max output characters
    strip_sensitive: bool = True         # Strip env vars from output

    def to_dict(self) -> dict:
        return {
            "timeout": self.timeout,
            "memory_mb": self.memory_mb,
            "network_enabled": self.network_enabled,
            "write_fs_enabled": self.write_fs_enabled,
            "language": self.language,
            "preferred_backend": self.preferred_backend,
        }


@dataclass
class SandboxResult:
    """Result of a sandboxed code execution."""
    success: bool = False
    output: str = ""
    error: str = ""
    exit_code: int = -1
    execution_time_ms: float = 0.0
    memory_used_mb: float = 0.0
    backend_used: str = ""
    timed_out: bool = False
    blocked_by: str = ""           # Which safety check blocked it
    blocked_reason: str = ""       # Why it was blocked
    classification: str = ""       # safety_classifier result
    language: str = "python"

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "output": self.output[:self._max_out()],
            "error": self.error[:self._max_out()],
            "exit_code": self.exit_code,
            "execution_time_ms": round(self.execution_time_ms, 1),
            "memory_used_mb": round(self.memory_used_mb, 1),
            "backend_used": self.backend_used,
            "timed_out": self.timed_out,
            "blocked": bool(self.blocked_by),
            "blocked_by": self.blocked_by,
            "blocked_reason": self.blocked_reason,
            "classification": self.classification,
        }

    def _max_out(self) -> int:
        return 50_000

    @property
    def summary(self) -> str:
        if self.blocked_by:
            return f"🚫 Blocked by {self.blocked_by}: {self.blocked_reason}"
        if self.timed_out:
            return f"⏰ Timeout after {self.execution_time_ms:.0f}ms"
        if self.success:
            return f"✅ OK ({self.execution_time_ms:.0f}ms, {len(self.output)} chars)"
        return f"❌ Failed (exit={self.exit_code}, {self.error[:100]})"


@dataclass
class SandboxStats:
    """Aggregated statistics for the sandbox system."""
    total_executions: int = 0
    successful: int = 0
    failed: int = 0
    blocked: int = 0
    timed_out: int = 0
    avg_execution_time_ms: float = 0.0
    by_backend: Dict[str, int] = field(default_factory=dict)
    by_language: Dict[str, int] = field(default_factory=dict)
    backends_available: Dict[str, bool] = field(default_factory=dict)
