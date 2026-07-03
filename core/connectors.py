"""
╔══════════════════════════════════════════════════════════════╗
║          GPT CONNECTORS - OAuth Service Integration         ║
╚══════════════════════════════════════════════════════════════╝

OAuth-scoped connectors for GitHub, Slack, Google Drive, OneDrive,
and custom webhook/protocol connectors.
"""

import json
import os
import time
import base64
import logging
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

import core.config as config

logger = logging.getLogger("connectors")


class ConnectorType(Enum):
    GITHUB = "github"
    SLACK = "slack"
    GOOGLE_DRIVE = "google_drive"
    ONEDRIVE = "onedrive"
    CUSTOM_WEBHOOK = "webhook"
    CUSTOM_API = "api"


class AuthMethod(Enum):
    OAUTH2 = "oauth2"
    API_KEY = "api_key"
    BEARER = "bearer_token"
    BASIC = "basic_auth"


@dataclass
class ConnectorAuth:
    method: AuthMethod
    client_id: str = ""
    client_secret: str = ""
    token: str = ""
    refresh_token: str = ""
    expires_at: float = 0.0
    scope: str = ""
    api_key: str = ""

    def is_expired(self) -> bool:
        return self.expires_at > 0 and time.time() >= self.expires_at

    def to_safe_dict(self) -> Dict:
        return {
            "method": self.method.value,
            "scope": self.scope,
            "expires_at": self.expires_at,
            "has_token": bool(self.token),
        }


@dataclass
class Connector:
    connector_id: str
    name: str
    type: ConnectorType
    auth: ConnectorAuth
    base_url: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    rate_limit: int = 60
    rate_window: int = 60

    def to_dict(self) -> Dict:
        return {
            "connector_id": self.connector_id,
            "name": self.name,
            "type": self.type.value,
            "auth": self.auth.to_safe_dict(),
            "base_url": self.base_url,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "enabled": self.enabled,
            "rate_limit": self.rate_limit,
        }


class Connectors:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._connectors: Dict[str, Connector] = {}
        self._base_dir = Path(config.DATA_DIR) / "connectors"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._rate_counters: Dict[str, List[float]] = {}
        self._handlers: Dict[ConnectorType, Callable] = {}
        self._stats = {
            "total_connectors": 0,
            "active_connections": 0,
            "total_requests": 0,
        }
        self._load_all()

    def register(self, connector_type: ConnectorType, handler: Callable):
        self._handlers[connector_type] = handler

    def add(
        self,
        name: str,
        connector_type: ConnectorType,
        auth_method: AuthMethod = AuthMethod.API_KEY,
        token: str = "",
        api_key: str = "",
        base_url: str = "",
        scope: str = "",
    ) -> Connector:
        cid = f"conn_{abs(hash(name + str(time.time()))) % 10**8:x}"
        auth = ConnectorAuth(
            method=auth_method,
            token=token,
            api_key=api_key,
            scope=scope,
        )
        now = time.time()
        connector = Connector(
            connector_id=cid,
            name=name,
            type=connector_type,
            auth=auth,
            base_url=base_url or self._default_url(connector_type),
            created_at=now,
            updated_at=now,
        )
        self._connectors[cid] = connector
        self._persist(connector)
        self._stats["total_connectors"] += 1
        logger.info("Connector adicionado: %s (%s)", name, connector_type.value)
        return connector

    def get(self, connector_id: str) -> Optional[Connector]:
        return self._connectors.get(connector_id)

    def find(self, query: str) -> Optional[Connector]:
        q = query.lower()
        for c in self._connectors.values():
            if q in c.name.lower() or q in c.type.value:
                return c
        return None

    def remove(self, connector_id: str) -> bool:
        c = self._connectors.pop(connector_id, None)
        if c:
            path = self._base_dir / f"{connector_id}.json"
            if path.exists():
                path.unlink()
            return True
        return False

    def list_all(self) -> List[Dict]:
        return [c.to_dict() for c in self._connectors.values()]

    def get_by_type(self, ctype: ConnectorType) -> List[Connector]:
        return [c for c in self._connectors.values() if c.type == ctype]

    def _check_rate_limit(self, connector_id: str) -> bool:
        now = time.time()
        if connector_id not in self._rate_counters:
            self._rate_counters[connector_id] = []
        self._rate_counters[connector_id] = [
            t for t in self._rate_counters[connector_id] if now - t < 60
        ]
        connector = self._connectors.get(connector_id)
        if not connector:
            return False
        if len(self._rate_counters[connector_id]) >= connector.rate_limit:
            return False
        self._rate_counters[connector_id].append(now)
        return True

    def call(self, connector_id: str, endpoint: str = "", method: str = "GET", data: Any = None) -> Dict:
        self._stats["total_requests"] += 1
        connector = self._connectors.get(connector_id)
        if not connector:
            return {"error": "Connector nao encontrado"}
        if not connector.enabled:
            return {"error": "Connector desabilitado"}

        if connector.auth.is_expired():
            return {"error": "Token expirado"}

        if not self._check_rate_limit(connector_id):
            return {"error": "Rate limit excedido"}

        handler = self._handlers.get(connector.type)
        if not handler:
            return {"error": f"Nenhum handler registrado para {connector.type.value}"}

        try:
            result = handler(connector, endpoint, method, data)
            connector.updated_at = time.time()
            return result
        except Exception as e:
            logger.error("Erro no connector %s: %s", connector.name, e)
            return {"error": str(e)}

    def _default_url(self, ctype: ConnectorType) -> str:
        urls = {
            ConnectorType.GITHUB: "https://api.github.com",
            ConnectorType.SLACK: "https://slack.com/api",
            ConnectorType.GOOGLE_DRIVE: "https://www.googleapis.com/drive/v3",
            ConnectorType.ONEDRIVE: "https://graph.microsoft.com/v1.0/me/drive",
        }
        return urls.get(ctype, "")

    def get_github_handler(self) -> Callable:
        def handler(connector: Connector, endpoint: str, method: str, data: Any) -> Dict:
            import requests
            url = f"{connector.base_url}/{endpoint.lstrip('/')}"
            headers = {"Authorization": f"token {connector.auth.token}"}
            resp = requests.request(method, url, headers=headers, json=data, timeout=15)
            return {"status": resp.status_code, "data": resp.json() if resp.text else {}}
        return handler

    def get_slack_handler(self) -> Callable:
        def handler(connector: Connector, endpoint: str, method: str, data: Any) -> Dict:
            import requests
            url = f"{connector.base_url}/{endpoint.lstrip('/')}"
            headers = {
                "Authorization": f"Bearer {connector.auth.token}",
                "Content-Type": "application/json",
            }
            resp = requests.request(method, url, headers=headers, json=data, timeout=15)
            return {"status": resp.status_code, "data": resp.json() if resp.text else {}}
        return handler

    def get_drive_handler(self) -> Callable:
        def handler(connector: Connector, endpoint: str, method: str, data: Any) -> Dict:
            import requests
            url = f"{connector.base_url}/{endpoint.lstrip('/')}"
            headers = {"Authorization": f"Bearer {connector.auth.token}"}
            resp = requests.request(method, url, headers=headers, json=data, timeout=30)
            return {"status": resp.status_code, "data": resp.json() if resp.text else {}}
        return handler

    def _persist(self, connector: Connector):
        data = connector.to_dict()
        data["auth"] = {
            "method": connector.auth.method.value,
            "client_id": connector.auth.client_id,
            "token": connector.auth.token,
            "refresh_token": connector.auth.refresh_token,
            "expires_at": connector.auth.expires_at,
            "scope": connector.auth.scope,
            "api_key": connector.auth.api_key,
        }
        path = self._base_dir / f"{connector.connector_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_all(self):
        for path in self._base_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                auth_data = data.pop("auth", {})
                auth = ConnectorAuth(
                    method=AuthMethod(auth_data.get("method", "api_key")),
                    client_id=auth_data.get("client_id", ""),
                    token=auth_data.get("token", ""),
                    refresh_token=auth_data.get("refresh_token", ""),
                    expires_at=auth_data.get("expires_at", 0),
                    scope=auth_data.get("scope", ""),
                    api_key=auth_data.get("api_key", ""),
                )
                connector = Connector(
                    connector_id=data["connector_id"],
                    name=data["name"],
                    type=ConnectorType(data["type"]),
                    auth=auth,
                    base_url=data.get("base_url", ""),
                    created_at=data.get("created_at", 0),
                    updated_at=data.get("updated_at", 0),
                    enabled=data.get("enabled", True),
                    rate_limit=data.get("rate_limit", 60),
                )
                self._connectors[connector.connector_id] = connector
            except Exception as e:
                logger.warning("Erro ao carregar connector %s: %s", path.name, e)

    def get_stats(self) -> Dict:
        return dict(self._stats)


connectors = Connectors()
connectors.register(ConnectorType.GITHUB, connectors.get_github_handler())
connectors.register(ConnectorType.SLACK, connectors.get_slack_handler())
connectors.register(ConnectorType.GOOGLE_DRIVE, connectors.get_drive_handler())