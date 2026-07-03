"""
╔══════════════════════════════════════════════════════════════╗
║        E2B BACKEND - Cloud MicroVM Sandbox Execution         ║
╚══════════════════════════════════════════════════════════════╝

E2B (Execution Environment for Building) provides cloud-based
microVM sandboxes for secure code execution.

Features:
- Kernel-level isolation via Firecracker microVMs
- Persistent sandboxes (reusable across executions)
- Pre-installed packages (NumPy, Pandas, etc.)
- Filesystem snapshots
- Network access control
- Resource limits (CPU, memory, disk)

Requires E2B_API_KEY env var.
Install: pip install e2b
"""

import os
import time
import logging

from core.sandbox_result import SandboxResult, SandboxConfig, SandboxBackendType
from core.sandbox_backends import SandboxBackend, register_backend

logger = logging.getLogger("sandbox.e2b")


class E2BSandbox(SandboxBackend):
    """E2B cloud microVM sandbox backend.
    
    Provides kernel-level isolation for production use.
    Falls back gracefully if E2B is not installed or configured.
    Uses e2b_code_interpreter.CodeInterpreter for sandboxed execution.
    """
    
    name = SandboxBackendType.E2B
    available = False
    _Sandbox = None
    
    def __init__(self):
        self.api_key = os.environ.get("E2B_API_KEY", "")
        self._check_e2b()
    
    def _check_e2b(self):
        """Check if E2B CodeInterpreter is available and configured."""
        if not self.api_key:
            logger.info("[E2B] No E2B_API_KEY configured")
            return
        
        try:
            from e2b_code_interpreter import Sandbox
            self._Sandbox = Sandbox
            self.available = True
            logger.info("[E2B] Sandbox SDK available")
        except ImportError:
            logger.info("[E2B] e2b_code_interpreter not installed. Install: pip install e2b_code_interpreter")
    
    def check_available(self) -> bool:
        if not self.available:
            # Refresh key from env in case it was set after init
            if not self.api_key:
                self.api_key = os.environ.get("E2B_API_KEY", "")
            if self.api_key:
                try:
                    from e2b_code_interpreter import Sandbox
                    self._Sandbox = Sandbox
                    self.available = True
                except ImportError:
                    logger.debug("except ImportError (optional dep missing)")
        return self.available
    
    def execute(self, code: str, cfg: SandboxConfig) -> SandboxResult:
        result = SandboxResult(
            backend_used=self.name,
            language=cfg.language,
            error="E2B is not available",
        )
        
        if not self.available or self._Sandbox is None:
            return result
        
        start = time.time()
        
        try:
            # Use Sandbox.create() to get a fresh sandbox, then auto-kill
            sandbox = self._Sandbox.create(timeout=cfg.timeout)
            try:
                # Execute code in the sandbox
                exec_result = sandbox.run.code(
                    code,
                    language=cfg.language,
                )
                
                # Parse results
                result.success = not exec_result.error
                if exec_result.text:
                    result.output = exec_result.text
                if exec_result.error:
                    result.error = str(exec_result.error) if exec_result.error else ""
                result.exit_code = 0 if result.success else 1
                
                # Try to get stdout/stderr from logs
                if hasattr(exec_result, 'logs') and exec_result.logs:
                    for log in exec_result.logs:
                        if hasattr(log, 'type'):
                            if log.type == "stdout":
                                result.output += "\n" + (log.text or "")
                            elif log.type == "stderr":
                                result.error += "\n" + (log.text or "")
            finally:
                sandbox.kill()
            
        except Exception as e:
            result.error = f"E2B execution error: {str(e)}"
            if "Invalid API key" in str(e) or "AuthenticationException" in str(e):
                self.available = False
        finally:
            result.execution_time_ms = (time.time() - start) * 1000
        
        return result
    
    def get_info(self) -> dict:
        return {
            "name": self.name,
            "available": self.available,
            "type": "e2b_microvm",
            "api_key_configured": bool(self.api_key),
        }


# Register the backend
e2b_sandbox = E2BSandbox()
register_backend(e2b_sandbox)
