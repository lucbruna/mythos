"""
╔══════════════════════════════════════════════════════════════╗
║      CODEX EXEC SERVER - Isolated Shell Subprocess          ║
╚══════════════════════════════════════════════════════════════╝

Clone do Exec Server do Codex CLI:
- Subprocesso shell dedicado com politicas de seguranca
- Sessoes de shell persistentes (zsh_fork style)
- Sandbox por comando com allow/deny/confirm
- Timeout, env vars, working directory controlado
- Stream de stdout/stderr em tempo real
"""

import os
import sys
import time
import json
import signal
import logging
import subprocess
import threading
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("codex_exec_server")


class ShellType(Enum):
    AUTO = "auto"
    POWERSHELL = "powershell"
    CMD = "cmd"
    BASH = "bash"


@dataclass
class CommandResult:
    command: str
    stdout: str = ""
    stderr: str = ""
    return_code: int = -1
    duration: float = 0.0
    timed_out: bool = False
    sandboxed: bool = False
    error: Optional[str] = None


@dataclass
class ExecPolicy:
    allow_patterns: List[str] = field(default_factory=lambda: ["ls", "dir", "cd", "pwd", "echo", "cat", "type", "git status", "python --version", "node --version", "pip list", "npm list"])
    deny_patterns: List[str] = field(default_factory=lambda: ["rm -rf /", "del /f /s", "format", "shutdown", "reboot", "> /dev/sda", ":(){ :|:& };:", "dd if="])
    confirm_patterns: List[str] = field(default_factory=list)
    max_output_chars: int = 10000
    default_timeout: int = 30
    allow_all: bool = False


DENY_KEYWORDS = [
    "rm -rf /", "del /f /s", "format.*:",
    "shutdown", "reboot", "init 0",
    "dd if=", "mkfs", "fdisk",
    ":(){", "> /dev/",
    "chmod 777 /", "chown .* /",
    "wget.*pipe.*sh", "curl.*pipe.*sh",
]


class ExecServer:
    """
    Servidor de execucao isolado (clone Exec Server do Codex).
    Mantem sessoes de shell persistentes com politica.
    """

    def __init__(self, policy: ExecPolicy = None) -> None:
        self.policy = policy or ExecPolicy()
        self._sessions: Dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._allow_list: Dict[str, float] = {}
        self.on_output: Optional[Callable] = None

    def create_session(self, session_id: str = None, shell: ShellType = ShellType.AUTO) -> str:
        if session_id is None:
            import uuid
            session_id = str(uuid.uuid4())[:8]

        with self._lock:
            if session_id in self._sessions:
                return session_id

            shell_path = self._detect_shell(shell)
            proc = subprocess.Popen(
                shell_path,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            self._sessions[session_id] = proc
            logger.info(f"Session '{session_id}' iniciada com {shell_path[0]}")
        return session_id

    def execute(self, command: str, session_id: str = None,
                timeout: int = None, workdir: str = None) -> CommandResult:
        if session_id and session_id in self._sessions:
            return self._execute_in_session(command, session_id, timeout, workdir)
        return self._execute_once(command, timeout, workdir)

    def _execute_once(self, command: str, timeout: int = None,
                      workdir: str = None) -> CommandResult:
        result = CommandResult(command=command)
        start = time.time()

        check = self._check_policy(command)
        if not check["allowed"]:
            result.error = check.get("reason", "Comando bloqueado pela politica")
            result.return_code = -1
            return result

        try:
            proc = subprocess.run(
                command, shell=True, capture_output=True, text=True,
                timeout=timeout or self.policy.default_timeout,
                cwd=workdir,
            )
            result.stdout = proc.stdout[:self.policy.max_output_chars]
            result.stderr = proc.stderr[:self.policy.max_output_chars]
            result.return_code = proc.returncode
        except subprocess.TimeoutExpired:
            result.timed_out = True
            result.error = f"Comando excedeu {timeout or self.policy.default_timeout}s"
        except Exception as e:
            result.error = str(e)
        result.duration = time.time() - start
        return result

    def _execute_in_session(self, command: str, session_id: str,
                            timeout: int = None, workdir: str = None) -> CommandResult:
        result = CommandResult(command=command)
        start = time.time()

        check = self._check_policy(command)
        if not check["allowed"]:
            result.error = check.get("reason", "Bloqueado pela politica")
            return result

        proc = self._sessions.get(session_id)
        if not proc or proc.poll() is not None:
            result.error = "Sessao invalida ou encerrada"
            return result

        try:
            if workdir:
                proc.stdin.write(f"cd {workdir}\n")
                proc.stdin.flush()

            proc.stdin.write(command + "\n")
            proc.stdin.flush()

            stdout_lines = []
            stderr_lines = []
            import select

            end_time = time.time() + (timeout or self.policy.default_timeout)
            while time.time() < end_time:
                if proc.poll() is not None:
                    break

                reads, _, _ = select.select([proc.stdout, proc.stderr], [], [], 0.1)
                for r in reads:
                    line = r.readline()
                    if r is proc.stdout:
                        stdout_lines.append(line)
                        if self.on_output:
                            self.on_output("stdout", line)
                    else:
                        stderr_lines.append(line)
                        if self.on_output:
                            self.on_output("stderr", line)

            result.stdout = "".join(stdout_lines)[:self.policy.max_output_chars]
            result.stderr = "".join(stderr_lines)[:self.policy.max_output_chars]
            result.return_code = proc.poll() or 0

        except Exception as e:
            result.error = str(e)

        result.duration = time.time() - start
        return result

    def _check_policy(self, command: str) -> Dict:
        if self.policy.allow_all:
            return {"allowed": True}

        cmd_lower = command.lower().strip()

        for pattern in DENY_KEYWORDS:
            if pattern in cmd_lower:
                return {"allowed": False, "reason": f"Comando bloqueado por seguranca: {pattern}"}

        if cmd_lower in self._allow_list and time.time() < self._allow_list[cmd_lower]:
            return {"allowed": True}

        for pattern in self.policy.allow_patterns:
            if cmd_lower.startswith(pattern.lower()):
                return {"allowed": True}

        for pattern in self.policy.deny_patterns:
            if pattern.lower() in cmd_lower:
                return {"allowed": False, "reason": f"Comando bloqueado: {pattern}"}

        for pattern in self.policy.confirm_patterns:
            if pattern.lower() in cmd_lower:
                return {"allowed": True, "needs_confirmation": True}

        return {"allowed": True, "needs_confirmation": True,
                "reason": "Comando nao reconhecido requer confirmacao"}

    def allow_command(self, command: str, ttl: float = 300):
        self._allow_list[command.lower().strip()] = time.time() + ttl

    def close_session(self, session_id: str):
        proc = self._sessions.pop(session_id, None)
        if proc:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def close_all(self):
        for sid in list(self._sessions.keys()):
            self.close_session(sid)

    def _detect_shell(self, shell: ShellType) -> List[str]:
        if shell == ShellType.POWERSHELL:
            return ["powershell.exe", "-NoLogo", "-NoProfile", "-Command", "-"]
        if shell == ShellType.CMD:
            return ["cmd.exe", "/q"]
        if shell == ShellType.BASH:
            return ["bash", "--norc"]
        if sys.platform == "win32":
            return ["powershell.exe", "-NoLogo", "-NoProfile", "-Command", "-"]
        return ["bash", "--norc"]

    def get_stats(self) -> Dict:
        active = sum(1 for p in self._sessions.values() if p.poll() is None)
        return {
            "active_sessions": active,
            "total_sessions": len(self._sessions),
            "allow_list_size": len(self._allow_list),
            "policy": {
                "allow_patterns": len(self.policy.allow_patterns),
                "deny_patterns": len(self.policy.deny_patterns),
                "allow_all": self.policy.allow_all,
            },
        }


exec_server = ExecServer()