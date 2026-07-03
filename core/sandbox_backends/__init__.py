"""
╔══════════════════════════════════════════════════════════════╗
║          SANDBOX BACKENDS - Execution Backend Registry       ║
╚══════════════════════════════════════════════════════════════╝

Registry of all sandbox backends with auto-detection.
"""

import logging
from typing import Dict, Optional
from core.sandbox_result import SandboxResult, SandboxConfig, SandboxBackendType

logger = logging.getLogger("sandbox")


class SandboxBackend:
    """Base interface for all sandbox backends."""
    
    name: str = ""
    available: bool = False
    
    def execute(self, code: str, config: SandboxConfig) -> SandboxResult:
        raise NotImplementedError
    
    def check_available(self) -> bool:
        raise NotImplementedError
    
    def get_info(self) -> dict:
        return {"name": self.name, "available": self.available}


_backends: Dict[str, SandboxBackend] = {}
_backends_loaded = False


def _ensure_backends():
    """Lazy-import all backends to register them (avoids circular imports)."""
    global _backends_loaded
    if _backends_loaded:
        return
    _backends_loaded = True
    
    # Import each backend module - they register themselves at import time
    try:
        from core.sandbox_backends import subprocess_backend
    except Exception as e:
        logger.warning("[Sandbox] Failed to load subprocess backend: %s", e)
    try:
        from core.sandbox_backends import docker_backend
    except Exception as e:
        logger.warning("[Sandbox] Failed to load docker backend: %s", e)
    try:
        from core.sandbox_backends import e2b_backend
    except Exception as e:
        logger.warning("[Sandbox] Failed to load e2b backend: %s", e)


def register_backend(backend: SandboxBackend):
    """Register a sandbox backend."""
    _backends[backend.name] = backend
    logger.info("[Sandbox] Registered backend: %s (available=%s)",
                backend.name, backend.available)


def get_backend(name: str) -> Optional[SandboxBackend]:
    """Get a registered backend by name."""
    _ensure_backends()
    return _backends.get(name)


def get_available_backends() -> Dict[str, SandboxBackend]:
    """Get all backends that are currently available."""
    _ensure_backends()
    return {n: b for n, b in _backends.items() if b.available}


def get_all_backends() -> Dict[str, SandboxBackend]:
    """Get all registered backends."""
    _ensure_backends()
    return dict(_backends)


def auto_select_backend(preferred: str = "auto") -> Optional[SandboxBackend]:
    """Auto-select the best available backend.
    
    Priority: e2b > docker > subprocess
    """
    _ensure_backends()
    
    if preferred != "auto" and preferred in _backends:
        if _backends[preferred].available:
            return _backends[preferred]
    
    for name in [SandboxBackendType.E2B, SandboxBackendType.DOCKER, SandboxBackendType.SUBPROCESS]:
        if name in _backends and _backends[name].available:
            return _backends[name]
    
    return None
