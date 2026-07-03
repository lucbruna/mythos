"""
╔══════════════════════════════════════════════════════════════╗
║         SANDBOX MANAGER - Orchestrated Code Execution        ║
╚══════════════════════════════════════════════════════════════╝

Main entry point for sandboxed code execution.
Orchestrates:
1. Safety classification (pre-execution)
2. Backend selection (auto or manual)
3. Execution with resource limits
4. Result sanitization and statistics

Fable 5-style safety:
- Pre-execution safety classifiers check code before running
- Post-execution adversarial review checks output
- Automatic fallback between backends
"""

import time
import logging
import threading
from typing import Optional, Dict, List, Callable
from dataclasses import dataclass, field

from core.sandbox_result import (
    SandboxResult, SandboxConfig, SandboxStats,
    SandboxBackendType,
)
from core.sandbox_backends import (
    auto_select_backend, get_backend, get_available_backends,
    get_all_backends, SandboxBackend,
)

logger = logging.getLogger("sandbox.manager")


class SandboxManager:
    """
    Central manager for sandboxed code execution.
    
    Features:
    - Automatic backend selection (E2B > Docker > Subprocess)
    - Pre-execution safety classification
    - Per-language configuration
    - Statistics and monitoring
    - Callback hooks for events
    """
    
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = SandboxStats()
        self._callbacks: Dict[str, Optional[Callable]] = {
            "on_execution_start": None,
            "on_execution_complete": None,
            "on_blocked": None,
        }
        # Refresh backend availability
        self._refresh_backends()
    
    def _refresh_backends(self):
        """Refresh the availability of all backends."""
        with self._lock:
            backends = get_all_backends()
            for name, backend in backends.items():
                self._stats.backends_available[name] = backend.available
    
    def set_callback(self, name: str, callback: Optional[Callable]):
        """Set a callback for sandbox events."""
        if name in self._callbacks:
            self._callbacks[name] = callback
    
    # ─── Main Entry Points ──────────────────────────────────
    
    def execute_python(self, code: str, timeout: int = 30,
                       memory_mb: int = 512,
                       network: bool = False,
                       preferred_backend: str = "auto",
                       persistent: bool = False,
                       kernel_id: str = "default") -> SandboxResult:
        """
        Execute Python code in a sandbox.
        
        Args:
            code: Python code to execute
            timeout: Max execution time in seconds
            memory_mb: Memory limit in MB
            network: Allow network access
            preferred_backend: auto | e2b | docker | subprocess
            persistent: Se True, mantém estado entre execuções (kernel REPL)
            kernel_id: ID do kernel para sessões paralelas
        
        Returns:
            SandboxResult with output, error, and metadata
        """
        cfg = SandboxConfig(
            timeout=timeout,
            memory_mb=memory_mb,
            network_enabled=network,
            language="python",
            preferred_backend=preferred_backend,
        )
        result = self._execute(code, cfg)
        if persistent and preferred_backend in ("auto", "subprocess"):
            from core.sandbox_backends import get_backend
            sub_backend = get_backend("subprocess")
            if sub_backend:
                result = sub_backend.execute(code, cfg, persistent=True, kernel_id=kernel_id)
        return result

    def kill_kernel(self, kernel_id: str = "default"):
        """Mata um kernel persistente específico."""
        from core.sandbox_backends import get_backend
        sub_backend = get_backend("subprocess")
        if sub_backend:
            sub_backend.kill_kernel(kernel_id)

    def kill_all_kernels(self):
        """Mata todos os kernels persistentes."""
        from core.sandbox_backends import get_backend
        sub_backend = get_backend("subprocess")
        if sub_backend:
            sub_backend.kill_all_kernels()

    def list_kernels(self) -> list:
        """Lista kernels persistentes ativos."""
        from core.sandbox_backends import get_backend
        sub_backend = get_backend("subprocess")
        if sub_backend:
            return sub_backend.list_kernels()
        return []
    
    def execute_javascript(self, code: str, timeout: int = 30,
                           memory_mb: int = 512,
                           preferred_backend: str = "auto") -> SandboxResult:
        """Execute JavaScript code in a sandbox."""
        cfg = SandboxConfig(
            timeout=timeout,
            memory_mb=memory_mb,
            language="javascript",
            preferred_backend=preferred_backend,
        )
        return self._execute(code, cfg)
    
    def execute_shell(self, command: str, timeout: int = 30,
                      preferred_backend: str = "subprocess") -> SandboxResult:
        """
        Execute a shell command.
        
        NOTE: Shell commands run in the subprocess backend only by default.
        Docker/E2B are not used for shell for security reasons.
        """
        cfg = SandboxConfig(
            timeout=timeout,
            language="shell",
            preferred_backend=preferred_backend,
        )
        return self._execute(command, cfg)
    
    # ─── Internal Execution ─────────────────────────────────
    
    def _execute(self, code: str, cfg: SandboxConfig) -> SandboxResult:
        """Internal execution with safety checks and backend selection."""
        
        # Notify start
        if self._callbacks["on_execution_start"]:
            self._callbacks["on_execution_start"](cfg.language, len(code))
        
        # Step 1: Pre-execution safety classification (static + adversarial)
        classification = self._classify_code(code, cfg.language)
        if classification.get("blocked"):
            # Determine which layer blocked it
            blocked_by = "SafetyClassifier"
            if classification.get("review"):
                blocked_by = "AdversarialAgent"
            result = SandboxResult(
                success=False,
                blocked_by=blocked_by,
                blocked_reason=classification.get("reason", "Blocked by safety classifier"),
                classification=classification.get("label", "malicious"),
                language=cfg.language,
            )
            with self._lock:
                self._stats.blocked += 1
                self._stats.total_executions += 1
            if self._callbacks["on_blocked"]:
                self._callbacks["on_blocked"](result)
            return result
        
        # Step 2: Backend selection
        backend = auto_select_backend(cfg.preferred_backend)
        if backend is None:
            result = SandboxResult(
                success=False,
                error="No sandbox backend available. "
                      "Install Docker or configure E2B_API_KEY.",
                language=cfg.language,
            )
            self._record_result(result, cfg.language, "")
            return result
        
        # Step 3: Execute
        result = backend.execute(code, cfg)
        result.classification = classification.get("label", "benign")
        
        # Step 4: Record stats
        self._record_result(result, cfg.language, backend.name)
        
        # Notify complete
        if self._callbacks["on_execution_complete"]:
            self._callbacks["on_execution_complete"](result)
        
        return result
    
    def _classify_code(self, code: str, language: str) -> dict:
        """
        Pre-execution safety classification.
        
        Two-layer approach (Fable 5-style):
        Layer 1: SafetyClassifier (static pattern matching) - always runs
        Layer 2: AdversarialAgent (LLM-based deep review) - only for suspicious code
        
        Returns:
            dict with keys: blocked (bool), reason (str), label (str), review (dict)
        """
        result = {"blocked": False, "label": "unknown", "reason": "", "review": None}
        
        # Layer 1: Static Safety Classification
        try:
            from core.safety_classifier import safety_classifier
            static = safety_classifier.classify(code, language)
            result["static_result"] = static
            result["label"] = static.get("label", "unknown")
            
            if static.get("blocked"):
                result["blocked"] = True
                result["reason"] = static.get("reason", "Blocked by static safety classifier")
                return result
                
        except ImportError:
            logger.debug("except ImportError (optional dep missing)")
        except Exception as e:
            logger.warning("[Sandbox] Static classifier error: %s", e)
        
        # Layer 2: Adversarial deep review (for suspicious/unknown code)
        if result.get("label") in ("suspicious", "unknown"):
            try:
                from core.adversarial_agent import adversarial_agent
                review = adversarial_agent.review_code_safety(
                    code=code,
                    language=language,
                    task_context="Code execution in sandbox",
                )
                result["review"] = review
                
                if not review.get("safe", True):
                    result["blocked"] = True
                    result["reason"] = review.get("summary", "Blocked by adversarial safety review")
                    result["label"] = "malicious"
                    logger.info("[Sandbox] Adversarial review blocked suspicious code")
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
            except Exception as e:
                logger.warning("[Sandbox] Adversarial review error: %s", e)
        
        return result
    
    def _record_result(self, result: SandboxResult, language: str, backend: str):
        """Record execution statistics."""
        with self._lock:
            self._stats.total_executions += 1
            if result.blocked_by:
                self._stats.blocked += 1
            elif result.timed_out:
                self._stats.timed_out += 1
            elif result.success:
                self._stats.successful += 1
            else:
                self._stats.failed += 1
            
            if backend:
                self._stats.by_backend[backend] = self._stats.by_backend.get(backend, 0) + 1
            self._stats.by_language[language] = self._stats.by_language.get(language, 0) + 1
            
            # Running average
            n = self._stats.total_executions
            self._stats.avg_execution_time_ms = (
                (self._stats.avg_execution_time_ms * (n - 1) + result.execution_time_ms) / n
            )
    
    # ─── Utility ────────────────────────────────────────────
    
    def check_backends(self) -> Dict[str, bool]:
        """Check all backends and return availability."""
        self._refresh_backends()
        return dict(self._stats.backends_available)
    
    def get_available_backends(self) -> List[Dict]:
        """Get list of available backends with info."""
        backends = get_available_backends()
        return [
            {
                "name": name,
                "info": backend.get_info(),
            }
            for name, backend in backends.items()
        ]
    
    def get_stats(self) -> dict:
        with self._lock:
            return {
                "total_executions": self._stats.total_executions,
                "successful": self._stats.successful,
                "failed": self._stats.failed,
                "blocked": self._stats.blocked,
                "timed_out": self._stats.timed_out,
                "avg_execution_time_ms": round(self._stats.avg_execution_time_ms, 1),
                "by_backend": dict(self._stats.by_backend),
                "by_language": dict(self._stats.by_language),
                "backends_available": dict(self._stats.backends_available),
            }
    
    def get_status(self) -> dict:
        return {
            "sandbox": self.get_stats(),
            "backends": self.get_available_backends(),
        }


# ─── Singleton ───────────────────────────────────────────────

sandbox_manager = SandboxManager()