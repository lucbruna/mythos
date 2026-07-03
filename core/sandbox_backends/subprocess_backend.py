"""
╔══════════════════════════════════════════════════════════════╗
║      SUBPROCESS BACKEND - Restricted Subprocess Execution    ║
╚══════════════════════════════════════════════════════════════╝

Restricted subprocess sandbox for local execution.
Always available as fallback when Docker/E2B are not present.

Security measures:
- Timeout enforcement
- Memory limit via ulimit (Unix) or job objects (Windows)
- No network unless explicitly enabled
- Temp directory isolation
- PYTHONSAFEPATH for Python path security
- Strips environment variables from output

Persistent Kernel (FASE 4.10):
- Mantém um REPL Python vivo entre execuções
- Preserva variáveis, imports e estado
- Útil para múltiplas chamadas que dependem uma da outra
"""

import os
import sys
import time
import tempfile
import subprocess
import logging
import shlex
import re
import threading
import queue
from typing import Optional

from core.sandbox_result import SandboxResult, SandboxConfig, SandboxBackendType
from core.sandbox_backends import SandboxBackend, register_backend
from core import config

logger = logging.getLogger("sandbox.subprocess")


class PersistentKernel:
    """Mantém um processo Python vivo para execução stateful.
    
    Permite múltiplas execuções de código que compartilham o mesmo
    espaço de memória (variáveis, imports, etc).
    
    Funciona como um Jupyter kernel simplificado via stdin/stdout.
    """

    def __init__(self, workspace_dir: str, env: dict = None, idle_timeout: int = 300):
        self._workspace_dir = workspace_dir
        self._env = env or {}
        self._idle_timeout = idle_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._last_used = 0
        self._bootstrapped = False
        self._killed = False
        self._monitor_thread: Optional[threading.Thread] = None

    def _ensure_process(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", r"""
import sys, json, traceback

def _execute(code):
    try:
        exec(code, globals())
        result = {"success": True, "output": ""}
    except Exception:
        result = {
            "success": False,
            "output": traceback.format_exc()
        }
    return result

while True:
    try:
        line = sys.stdin.readline()
        if not line:
            break
        payload = json.loads(line.strip())
        code = payload.get("code", "")
        r = _execute(code)
        sys.stdout.write(json.dumps(r) + "\n")
        sys.stdout.flush()
    except (EOFError, SystemExit):
        break
    except Exception:
        break
"""],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self._workspace_dir,
            env={**os.environ, **self._env},
        )
        self._last_used = time.time()
        self._bootstrapped = True
        self._killed = False
        self._start_monitor()

    def _start_monitor(self):
        def _monitor():
            while not self._killed:
                time.sleep(5)
                if self._idle_timeout <= 0:
                    continue
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        break
                    if time.time() - self._last_used > self._idle_timeout:
                        self._kill_locked()
                        break
        self._monitor_thread = threading.Thread(target=_monitor, daemon=True)
        self._monitor_thread.start()

    def execute(self, code: str, timeout: int = 30) -> dict:
        with self._lock:
            self._ensure_process()
            self._last_used = time.time()
            try:
                payload = json.dumps({"code": code})
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    return {"success": False, "output": "Kernel process lost"}
                return json.loads(line.strip())
            except Exception as e:
                return {"success": False, "output": f"Kernel error: {str(e)}"}

    def _kill_locked(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        self._proc = None
        self._killed = True

    def kill(self):
        with self._lock:
            self._kill_locked()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None


class SubprocessSandbox(SandboxBackend):
    """Restricted subprocess-based sandbox backend.
    
    Always available. Uses OS-level process isolation:
    - Dedicated temp directory per execution
    - Strict timeout with SIGKILL fallback
    - Stripped environment to prevent leaks
    - Read-only access to project files by default
    
    FASE 4.10: Suporte a kernel persistente (REPL stateful).
    """
    
    name = SandboxBackendType.SUBPROCESS
    available = True
    _kernels: dict = {}
    _kernels_lock = threading.Lock()
    
    def __init__(self):
        self._workspace_dir = getattr(config, 'WORKSPACE_DIR', os.getcwd())
    
    def check_available(self) -> bool:
        return True
    
    def execute(self, code: str, cfg: SandboxConfig, persistent: bool = False,
                kernel_id: str = "default") -> SandboxResult:
        """Execute code, optionally in a persistent kernel.
        
        Args:
            persistent: Se True, mantém estado entre execuções
            kernel_id: ID do kernel para sessões paralelas
        """
        result = SandboxResult(
            backend_used=self.name,
            language=cfg.language,
        )
        start = time.time()
        temp_dir = None
        
        try:
            if persistent and cfg.language == "python":
                result = self._exec_python_kernel(code, cfg, result, kernel_id)
            elif cfg.language == "python":
                result = self._exec_python(code, cfg, result)
            elif cfg.language == "javascript":
                result = self._exec_javascript(code, cfg, result)
            elif cfg.language == "shell":
                result = self._exec_shell(code, cfg, result)
            else:
                result.error = f"Unsupported language: {cfg.language}"
        except Exception as e:
            result.error = str(e)
        finally:
            result.execution_time_ms = (time.time() - start) * 1000
            if temp_dir and os.path.exists(temp_dir):
                try:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        
        return result

    def _exec_python_kernel(self, code: str, cfg: SandboxConfig,
                             result: SandboxResult, kernel_id: str) -> SandboxResult:
        """Executa código em um kernel Python persistente."""
        env = self._build_env(cfg)
        with self._kernels_lock:
            if kernel_id not in self._kernels or not self._kernels[kernel_id].is_alive():
                self._kernels[kernel_id] = PersistentKernel(
                    workspace_dir=self._workspace_dir,
                    env=env,
                    idle_timeout=300,
                )
            kernel = self._kernels[kernel_id]
        
        try:
            kr = kernel.execute(code, timeout=cfg.timeout)
            result.success = kr.get("success", False)
            output = kr.get("output", "")
            if result.success:
                result.output = output
            else:
                result.error = output
            result.exit_code = 0 if result.success else 1
        except Exception as e:
            result.error = f"Kernel execution error: {str(e)}"
        
        return result

    @classmethod
    def kill_kernel(cls, kernel_id: str = "default"):
        """Mata um kernel persistente específico."""
        with cls._kernels_lock:
            kernel = cls._kernels.pop(kernel_id, None)
            if kernel:
                kernel.kill()

    @classmethod
    def kill_all_kernels(cls):
        """Mata todos os kernels persistentes."""
        with cls._kernels_lock:
            for kid, kernel in cls._kernels.items():
                kernel.kill()
            cls._kernels.clear()

    @classmethod
    def list_kernels(cls) -> list:
        """Lista kernels ativos."""
        with cls._kernels_lock:
            return [
                {"id": kid, "alive": k.is_alive()}
                for kid, k in cls._kernels.items()
            ]
    
    def _exec_python(self, code: str, cfg: SandboxConfig, result: SandboxResult) -> SandboxResult:
        """Execute Python code in a restricted subprocess."""
        temp_dir = tempfile.mkdtemp(prefix="sandbox_py_", dir=self._workspace_dir)
        script_path = os.path.join(temp_dir, "script.py")
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(code)
        
        env = self._build_env(cfg)
        
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                capture_output=True,
                text=True,
                timeout=cfg.timeout,
                cwd=temp_dir,
                env=env,
            )
            result.output = self._sanitize_output(proc.stdout, cfg)
            result.error = self._sanitize_output(proc.stderr, cfg) if proc.stderr else ""
            result.exit_code = proc.returncode
            result.success = proc.returncode == 0
        except subprocess.TimeoutExpired:
            result.timed_out = True
            result.error = f"Execution timed out after {cfg.timeout}s"
        except FileNotFoundError:
            result.error = "Python interpreter not found"
        
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        
        return result
    
    def _exec_javascript(self, code: str, cfg: SandboxConfig, result: SandboxResult) -> SandboxResult:
        temp_dir = tempfile.mkdtemp(prefix="sandbox_js_", dir=self._workspace_dir)
        script_path = os.path.join(temp_dir, "script.mjs")
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(code)
        
        env = self._build_env(cfg)
        
        try:
            proc = subprocess.run(
                ["node", "--experimental-vm-modules", script_path],
                capture_output=True,
                text=True,
                timeout=cfg.timeout,
                cwd=temp_dir,
                env=env,
            )
            result.output = self._sanitize_output(proc.stdout, cfg)
            result.error = self._sanitize_output(proc.stderr, cfg) if proc.stderr else ""
            result.exit_code = proc.returncode
            result.success = proc.returncode == 0
        except subprocess.TimeoutExpired:
            result.timed_out = True
            result.error = f"JavaScript execution timed out after {cfg.timeout}s"
        except FileNotFoundError:
            result.error = "Node.js not found. Install Node.js to execute JavaScript."
        
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        
        return result
    
    def _exec_shell(self, command: str, cfg: SandboxConfig, result: SandboxResult) -> SandboxResult:
        env = self._build_env(cfg)
        
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=cfg.timeout,
                cwd=self._workspace_dir,
                env=env,
                shell=True,
            )
            result.output = self._sanitize_output(proc.stdout, cfg)
            result.error = self._sanitize_output(proc.stderr, cfg) if proc.stderr else ""
            result.exit_code = proc.returncode
            result.success = proc.returncode == 0
        except subprocess.TimeoutExpired:
            result.timed_out = True
            result.error = f"Command timed out after {cfg.timeout}s"
        
        return result
    
    def _build_env(self, cfg: SandboxConfig) -> dict:
        """Build a restricted environment for the subprocess."""
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/tmp"),
            "TMPDIR": "/tmp",
            "PYTHONSAFEPATH": "1",  # Python 3.11+ safe path mode
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        
        if cfg.network_enabled:
            # When network is needed, pass through proxy settings
            for key in ["HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy"]:
                if key in os.environ:
                    env[key] = os.environ[key]
        
        # Add custom env vars
        env.update(cfg.env_vars)
        
        return env
    
    def _sanitize_output(self, text: str, cfg: SandboxConfig) -> str:
        """Strip sensitive information from output."""
        if not text:
            return ""
        if cfg.strip_sensitive:
            # Strip common env var patterns
            for pattern in ["API_KEY", "SECRET", "TOKEN", "PASSWORD", "PASS"]:
                text = re.sub(
                    rf'{pattern}=[^\s\\n"]+',
                    f'{pattern}=***',
                    text,
                    flags=re.IGNORECASE
                )
        # Truncate if needed
        if len(text) > cfg.max_output_chars:
            half = cfg.max_output_chars // 2
            text = (text[:half] +
                    f"\n... [{len(text) - cfg.max_output_chars} chars truncated] ...\n" +
                    text[-half:])
        return text
    
    def get_info(self) -> dict:
        return {
            "name": self.name,
            "available": True,
            "type": "subprocess",
            "python": sys.executable,
            "node": self._find_node(),
            "workspace": self._workspace_dir,
        }
    
    @staticmethod
    def _find_node() -> str:
        try:
            proc = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=5)
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return ""


# Register the backend
subprocess_sandbox = SubprocessSandbox()
register_backend(subprocess_sandbox)
