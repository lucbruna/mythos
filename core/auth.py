"""
Autenticação Simples para o MYTHOS AI
=======================================
- Login via senha única (configurável via env)
- Sessões em memória com token
- Framework-agnostic: sem dependência do Flask
"""

import os
import logging
logger = logging.getLogger(__name__)
import time
import hashlib
import secrets
import threading
from functools import wraps

from core import config

AUTH_ENABLED = os.environ.get("MYTHOS_AUTH_ENABLED", "true").lower() == "true"
AUTH_PASSWORD = os.environ.get("MYTHOS_PASSWORD", "mythos2024")
SESSION_TTL = 86400  # 24 hours


class AuthManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tokens: dict = {}

    def login(self, password: str) -> tuple:
        if password != AUTH_PASSWORD:
            return False, "Senha incorreta"
        token = secrets.token_hex(32)
        with self._lock:
            self._tokens[token] = time.time()
        return True, token

    def logout(self, token: str):
        with self._lock:
            self._tokens.pop(token, None)

    def verify(self, token: str) -> bool:
        if not AUTH_ENABLED:
            return True
        with self._lock:
            ts = self._tokens.get(token)
            if ts is None:
                return False
            if time.time() - ts > SESSION_TTL:
                del self._tokens[token]
                return False
            self._tokens[token] = time.time()
            return True

    def verify_from_token(self, token: str) -> bool:
        """Verify a raw token string (framework-agnostic)."""
        return self.verify(token)

    def get_stats(self) -> dict:
        with self._lock:
            return {"active_sessions": len(self._tokens), "enabled": AUTH_ENABLED}


auth_manager = AuthManager()


def require_auth(f):
    """Decorator for Flask routes (backward compatibility)."""
    @wraps(f)
    def decorated(*args, **kwargs):
        try:
            from flask import request, jsonify
            token = request.headers.get("X-Auth-Token") or request.args.get("token", "")
            if not auth_manager.verify(token):
                return jsonify({"error": "Não autenticado", "auth_required": True}), 401
        except ImportError:
            logger.debug("except ImportError (optional dep missing)")
        return f(*args, **kwargs)
    return decorated