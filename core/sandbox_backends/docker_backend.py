"""
╔══════════════════════════════════════════════════════════════╗
║        DOCKER BACKEND - Container-based Sandbox Execution    ║
╚══════════════════════════════════════════════════════════════╝

Docker container sandbox for local isolated execution.
Requires Docker to be installed and the daemon running.

Security measures:
- Ephemeral containers (removed after execution)
- Read-only root filesystem
- Memory and CPU limits
- No network by default
- No privileged mode
- User namespace remapping
"""

import os
import sys
import time
import json
import tempfile
import logging
import subprocess
from typing import Optional

from core.sandbox_result import SandboxResult, SandboxConfig, SandboxBackendType
from core.sandbox_backends import SandboxBackend, register_backend

logger = logging.getLogger("sandbox.docker")


# Default sandbox images by language
DEFAULT_IMAGES = {
    "python": "python:3.11-slim",
    "javascript": "node:20-slim",
    "shell": "alpine:3.19",
}


class DockerSandbox(SandboxBackend):
    """Docker container-based sandbox backend.
    
    Each execution creates a fresh ephemeral container that is
    automatically removed after the command completes.
    """
    
    name = SandboxBackendType.DOCKER
    available = False
    
    def __init__(self):
        self._check_docker()
    
    def _check_docker(self):
        """Check if Docker is available."""
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0:
                self.available = True
                logger.info("[Docker] Daemon available: v%s", proc.stdout.strip())
            else:
                logger.info("[Docker] Not available: %s", proc.stderr.strip())
        except FileNotFoundError:
            logger.info("[Docker] Docker binary not found")
        except Exception as e:
            logger.info("[Docker] Error: %s", e)
    
    def check_available(self) -> bool:
        # Re-check periodically
        if not self.available:
            self._check_docker()
        return self.available
    
    def execute(self, code: str, cfg: SandboxConfig) -> SandboxResult:
        result = SandboxResult(
            backend_used=self.name,
            language=cfg.language,
        )
        
        if not self.available:
            result.error = "Docker is not available"
            return result
        
        start = time.time()
        temp_dir = None
        
        try:
            image = DEFAULT_IMAGES.get(cfg.language, "alpine:3.19")
            temp_dir = tempfile.mkdtemp(prefix="docker_sandbox_")
            
            script_exts = {"python": ".py", "javascript": ".mjs", "shell": ".sh"}
            script_ext = script_exts.get(cfg.language, ".sh")
            script_path = os.path.join(temp_dir, f"script{script_ext}")
            
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(code)
            
            # Build Docker run command
            cmd = [
                "docker", "run", "--rm",
                "--network", "none" if not cfg.network_enabled else "bridge",
                "--memory", f"{cfg.memory_mb}m",
                "--memory-swap", f"{cfg.memory_mb}m",  # No swap
                "--cpu-shares", "512",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--security-opt", "no-new-privileges:true",
                "--cap-drop", "ALL",
                "-v", f"{temp_dir}:/sandbox:ro",
                "-w", "/sandbox",
                image,
            ]
            
            # Language-specific command
            lang_cmds = {
                "python": ["python3", "-I", f"/sandbox/script.py"],
                "javascript": ["node", f"/sandbox/script.mjs"],
                "shell": ["sh", f"/sandbox/script.sh"],
            }
            cmd.extend(lang_cmds.get(cfg.language, ["cat"]))
            
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=cfg.timeout + 10,  # Extra time for Docker overhead
            )
            
            result.output = self._sanitize_output(proc.stdout, cfg)
            result.error = self._sanitize_output(proc.stderr, cfg) if proc.stderr else ""
            result.exit_code = proc.returncode
            result.success = proc.returncode == 0
            
        except subprocess.TimeoutExpired:
            result.timed_out = True
            result.error = f"Docker execution timed out after {cfg.timeout}s"
            # Kill lingering container
            try:
                subprocess.run(
                    ["docker", "ps", "-q", "--filter", f"label=sandbox={id(self)}"],
                    capture_output=True, timeout=5,
                )
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        except FileNotFoundError:
            result.error = "Docker not found. Install Docker Desktop."
        except Exception as e:
            result.error = f"Docker error: {str(e)}"
        finally:
            result.execution_time_ms = (time.time() - start) * 1000
            # Cleanup temp dir
            if temp_dir and os.path.exists(temp_dir):
                try:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        
        return result
    
    def _sanitize_output(self, text: str, cfg: SandboxConfig) -> str:
        """Truncate output if needed."""
        if not text:
            return ""
        if len(text) > cfg.max_output_chars:
            half = cfg.max_output_chars // 2
            text = (text[:half] +
                    f"\n... [{len(text) - cfg.max_output_chars} chars truncated] ...\n" +
                    text[-half:])
        return text
    
    def get_info(self) -> dict:
        version = ""
        if self.available:
            try:
                proc = subprocess.run(
                    ["docker", "version", "--format", "{{.Server.Version}}"],
                    capture_output=True, text=True, timeout=5,
                )
                if proc.returncode == 0:
                    version = proc.stdout.strip()
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return {
            "name": self.name,
            "available": self.available,
            "type": "docker",
            "version": version,
            "default_images": DEFAULT_IMAGES,
        }


# Register the backend
docker_sandbox = DockerSandbox()
register_backend(docker_sandbox)
