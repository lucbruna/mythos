"""Multi-tenant auth: JWT + RBAC + API key support."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Role(Enum):
    ADMIN = "admin"
    USER = "user"
    GUEST = "guest"


@dataclass
class User:
    id: str
    email: str
    name: str
    role: Role = Role.USER
    tenant_id: str = "default"
    api_keys: List[str] = field(default_factory=list)
    created_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "role": self.role.value,
            "tenant_id": self.tenant_id,
            "created_at": self.created_at,
        }


class AuthManager:
    """JWT-based auth with tenant isolation, API keys, and role-based access."""

    SECRET_KEY = os.getenv("MYTHOS_JWT_SECRET", secrets.token_hex(32))
    TOKEN_EXPIRY = 86400 * 7  # 7 days

    def __init__(self) -> None:
        self._users: Dict[str, User] = {}
        self._tokens: Dict[str, str] = {}  # token -> user_id
        self._lock = threading.RLock()
        self._load_users()

    def _load_users(self) -> None:
        path = "data/users.json"
        if not os.path.exists(path):
            os.makedirs("data", exist_ok=True)
            self._create_default_admin()
            return
        try:
            data = json.loads(open(path).read())
            for u in data:
                user = User(
                    id=u["id"],
                    email=u["email"],
                    name=u.get("name", u["email"]),
                    role=Role(u.get("role", "user")),
                    tenant_id=u.get("tenant_id", "default"),
                    api_keys=u.get("api_keys", []),
                    created_at=u.get("created_at", time.time()),
                )
                self._users[user.id] = user
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            corrupted = path + ".corrupted"
            try:
                os.replace(path, corrupted)
            except OSError:
                pass
            logger.warning("Users corrompido: %s. Renomeado para %s.", e, corrupted)
            self._create_default_admin()
        except Exception as exc:
            logger.warning("Failed to load users: %s", exc)
            self._create_default_admin()

    def _save_users(self) -> None:
        with self._lock:
            path = "data/users.json"
            try:
                data = [u.to_dict() for u in self._users.values()]
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, path)
            except Exception as exc:
                logger.error("Failed to save users: %s", exc)

    def _create_default_admin(self) -> None:
        admin = User(
            id=str(uuid.uuid4()),
            email="admin@mythos.ai",
            name="Admin",
            role=Role.ADMIN,
            created_at=time.time(),
        )
        self._users[admin.id] = admin
        self._save_users()
        self.set_password(admin.id, "mythos2024")
        logger.info("Default admin created: admin@ / mythos2024")

    def set_password(self, user_id: str, password: str) -> None:
        with self._lock:
            path = "data/users_secret.json"
            secrets_data = {}
            if os.path.exists(path):
                try:
                    secrets_data = json.loads(open(path).read())
                except Exception:
                    pass
            pw_hash = hashlib.sha256(password.encode()).hexdigest()
            secrets_data[user_id] = pw_hash
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(secrets_data, f, indent=2)
            os.replace(tmp, path)

    def _check_password(self, user_id: str, password: str) -> bool:
        path = "data/users_secret.json"
        if not os.path.exists(path):
            return False
        try:
            secrets_data = json.loads(open(path).read())
            pw_hash = hashlib.sha256(password.encode()).hexdigest()
            return secrets_data.get(user_id) == pw_hash
        except Exception:
            return False

    def register(self, email: str, password: str, name: str = "") -> Optional[User]:
        with self._lock:
            if any(u.email == email for u in self._users.values()):
                return None
            user = User(
                id=str(uuid.uuid4()),
                email=email,
                name=name or email.split("@")[0],
                created_at=time.time(),
            )
            self._users[user.id] = user
            self._save_users()
            if password:
                self.set_password(user.id, password)
        return user

    def authenticate(self, email: str, password: str) -> Optional[str]:
        user = next((u for u in self._users.values() if u.email == email), None)
        if user is None:
            return None
        if not self._check_password(user.id, password):
            return None
        token = self._create_token(user.id)
        self._tokens[token] = user.id
        return token

    def authenticate_api_key(self, api_key: str) -> Optional[User]:
        for user in self._users.values():
            if api_key in user.api_keys:
                return user
        return None

    def validate_token(self, token: str) -> Optional[User]:
        user_id = self._tokens.get(token)
        if user_id is None:
            return None
        return self._users.get(user_id)

    def create_api_key(self, user_id: str) -> Optional[str]:
        user = self._users.get(user_id)
        if user is None:
            return None
        key = f"mythos_{secrets.token_hex(24)}"
        user.api_keys.append(key)
        self._save_users()
        return key

    def revoke_api_key(self, user_id: str, api_key: str) -> bool:
        user = self._users.get(user_id)
        if user is None or api_key not in user.api_keys:
            return False
        user.api_keys.remove(api_key)
        self._save_users()
        return True

    def get_user(self, user_id: str) -> Optional[User]:
        return self._users.get(user_id)

    def get_user_by_email(self, email: str) -> Optional[User]:
        for user in self._users.values():
            if user.email == email:
                return user
        return None

    def list_users(self) -> List[User]:
        return list(self._users.values())

    def _create_token(self, user_id: str) -> str:
        import base64 as _b64
        header = _b64.b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode()
        payload = json.dumps({
            "sub": user_id,
            "user_id": user_id,
            "role": (self._users.get(user_id) or User(id="",email="",name="")).role.value,
            "exp": time.time() + self.TOKEN_EXPIRY,
            "iat": time.time(),
        })
        b64_payload = _b64.b64encode(payload.encode()).decode()
        sig = hmac.new(self.SECRET_KEY.encode(), f"{header}.{b64_payload}".encode(), hashlib.sha256).hexdigest()
        return f"{header}.{b64_payload}.{sig}"

    def check_role(self, user: User, required_role: Role) -> bool:
        roles = {Role.ADMIN: 3, Role.USER: 2, Role.GUEST: 1}
        return roles.get(user.role, 0) >= roles.get(required_role, 0)


auth_manager = AuthManager()
