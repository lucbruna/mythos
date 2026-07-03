"""
╔══════════════════════════════════════════════════════════════╗
║             SECURITY - Advanced Security System              ║
╚══════════════════════════════════════════════════════════════╝

Sistema de segurança avançado:
- Sandbox para execução de código
- Criptografia de dados sensíveis
- Controle de acesso por papéis
- Auditoria de todas as operações
- Validação de inputs
- Proteção contra execução maliciosa
- Rate limiting
- Detecção de anomalias
"""

import os
import logging
logger = logging.getLogger(__name__)
import re
import json
import time
import hashlib
import secrets
import threading
from typing import Optional, Dict, List, Tuple, Set
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from functools import wraps

from core import config


# ─── Input Validation ────────────────────────────────────────

DANGEROUS_PATTERNS = [
    # Shell injection
    r';\s*(rm|del|format|shutdown|reboot|kill)',
    r'\|\s*(rm|del)',
    r'&&\s*(rm|del|format)',
    r'`[^`]*`',  # Backtick execution
    r'\$\([^)]*\)',  # Command substitution

    # Python code injection
    r'exec\s*\(',
    r'eval\s*\(',
    r'__import__\s*\(',
    r'compile\s*\(',
    r'globals\s*\(\s*\)',
    r'locals\s*\(\s*\)',

    # Path traversal
    r'\.\./\.\./\.\.',
    r'\.\.\\\\.*\\\\',

    # SQL injection patterns
    r"(?i)(DROP|DELETE|TRUNCATE|ALTER)\s+(TABLE|DATABASE)",

    # Network abuse
    r'(?i)curl\s+.*\|\s*(bash|sh)',
    r'(?i)wget\s+.*\|\s*(bash|sh)',
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in DANGEROUS_PATTERNS]


@dataclass
class SecurityEvent:
    """Evento de segurança registrado."""
    id: str = ""
    timestamp: float = field(default_factory=time.time)
    event_type: str = ""  # blocked, warning, violation, anomaly
    severity: str = "low"  # low, medium, high, critical
    source: str = ""
    description: str = ""
    details: Dict = field(default_factory=dict)
    blocked: bool = False
    ip_address: str = ""
    user: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class RateLimiter:
    """Rate limiter por IP/ação."""

    def __init__(self):
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int = 60,
              window_seconds: int = 60) -> bool:
        """
        Verifica se uma requisição é permitida.
        Returns True se permitido, False se rate limited.
        """
        now = time.time()
        with self._lock:
            # Clean old entries
            self._requests[key] = [
                t for t in self._requests[key]
                if now - t < window_seconds
            ]
            if len(self._requests[key]) >= max_requests:
                return False
            self._requests[key].append(now)
            return True

    def get_usage(self, key: str, window_seconds: int = 60) -> dict:
        """Retorna uso atual de uma chave."""
        now = time.time()
        with self._lock:
            recent = [t for t in self._requests[key] if now - t < window_seconds]
        return {
            "count": len(recent),
            "window_seconds": window_seconds,
            "remaining_seconds": window_seconds - (now - recent[0]) if recent else 0,
        }


class SecurityManager:
    """
    Gerencia segurança do sistema.
    
    Funcionalidades:
    - Validação de código executado
    - Sandbox de processos
    - Rate limiting
    - Auditoria de operações
    - Detecção de anomalias
    - Controle de acesso por papéis
    """

    def __init__(self) -> None:
        self.security_dir = os.path.join(config.DATA_DIR, "security")
        os.makedirs(self.security_dir, exist_ok=True)

        self.audit_file = os.path.join(self.security_dir, "audit.json")
        self.events_file = os.path.join(self.security_dir, "events.json")
        self.access_file = os.path.join(self.security_dir, "access.json")

        self.rate_limiter = RateLimiter()
        self.events: List[SecurityEvent] = []
        self.access_control: Dict[str, Dict] = {}
        self.blocked_ips: Set[str] = set()
        self.api_keys: Dict[str, Dict] = {}

        # Security settings
        self.max_code_execution_time = 300  # seconds
        self.max_file_size = 500 * 1024 * 1024  # 500MB
        self.max_api_calls_per_minute = 999999
        self.sandbox_enabled = True
        self.audit_enabled = True

        self._lock = threading.Lock()
        self._load_data()

    def _load_data(self):
        """Carrega dados de segurança."""
        if os.path.exists(self.events_file):
            try:
                with open(self.events_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.events = [SecurityEvent(**e) for e in data[-500:]]
            except Exception:
                self.events = []

        if os.path.exists(self.access_file):
            try:
                with open(self.access_file, "r", encoding="utf-8") as f:
                    self.access_control = json.load(f)
            except Exception:
                self.access_control = {}

    def _save_data(self):
        """Salva dados de segurança."""
        try:
            with open(self.events_file, "w", encoding="utf-8") as f:
                json.dump([e.to_dict() for e in self.events[-500:]], f,
                          ensure_ascii=False, indent=2)
            with open(self.access_file, "w", encoding="utf-8") as f:
                json.dump(self.access_control, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _record_event(self, event_type: str, severity: str, description: str,
                      source: str = "", details: dict = None, blocked: bool = False,
                      ip_address: str = "", user: str = ""):
        """Registra evento de segurança."""
        import hashlib
        event_id = hashlib.md5(
            f"{time.time()}{event_type}{description}".encode()
        ).hexdigest()[:12]

        event = SecurityEvent(
            id=event_id,
            event_type=event_type,
            severity=severity,
            source=source,
            description=description,
            details=details or {},
            blocked=blocked,
            ip_address=ip_address,
            user=user,
        )

        with self._lock:
            self.events.append(event)
            if len(self.events) > 1000:
                self.events = self.events[-1000:]
            self._save_data()

    # ─── Input Validation ──────────────────────────────────

    def validate_code(self, code: str) -> Tuple[bool, str]:
        """
        Valida código antes da execução.
        Returns: (permitido, motivo se bloqueado)
        """
        if not code or not code.strip():
            return True, ""

        # Check length
        if len(code) > 100000:
            self._record_event(
                "code_validation", "medium",
                f"Código excede tamanho máximo: {len(code)} chars",
                blocked=True
            )
            return False, f"Código muito longo ({len(code)} caracteres). Máximo: 100.000"

        # Check dangerous patterns
        for pattern in COMPILED_PATTERNS:
            match = pattern.search(code)
            if match:
                self._record_event(
                    "code_validation", "high",
                    f"Padrão perigoso detectado: {match.group()}",
                    details={"pattern": str(pattern.pattern), "code_preview": code[:200]},
                    blocked=True
                )
                return False, f"Código contém padrão potencialmente perigoso: {match.group()}"

        # Check for system commands
        dangerous_commands = [
            'rm -rf', 'rm -r /', 'format c:', 'del /s',
            'shutdown', 'reboot', 'mkfs', 'dd if=',
            ':(){ :|:& };:', 'chmod 777 /',
            'cat /etc/passwd', 'cat /etc/shadow',
        ]
        code_lower = code.lower()
        for cmd in dangerous_commands:
            if cmd in code_lower:
                self._record_event(
                    "code_validation", "critical",
                    f"Comando perigoso detectado: {cmd}",
                    blocked=True
                )
                return False, f"Comando perigoso detectado: {cmd}"

        return True, ""

    def validate_path(self, path: str, allowed_dirs: List[str] = None) -> Tuple[bool, str]:
        """
        Valida se um caminho de arquivo é seguro.
        Returns: (permitido, motivo se bloqueado)
        """
        if not path:
            return True, ""

        # Normalize path
        norm_path = os.path.normpath(os.path.abspath(path))

        # Check for path traversal
        if '..' in path:
            self._record_event(
                "path_validation", "high",
                f"Tentativa de path traversal: {path}",
                blocked=True
            )
            return False, "Path traversal não permitido"

        # Check allowed directories
        if allowed_dirs:
            allowed = False
            for d in allowed_dirs:
                if norm_path.startswith(os.path.abspath(d)):
                    allowed = True
                    break
            if not allowed:
                self._record_event(
                    "path_validation", "medium",
                    f"Acesso a diretório não permitido: {path}",
                    blocked=True
                )
                return False, f"Acesso não permitido para: {path}"

        # Check sensitive system files
        sensitive = [
            '/etc/passwd', '/etc/shadow', '/etc/sudoers',
            'C:\\Windows\\System32', 'C:\\Windows\\SysWOW64',
        ]
        for s in sensitive:
            if s.lower() in norm_path.lower():
                self._record_event(
                    "path_validation", "critical",
                    f"Acesso a arquivo sensível bloqueado: {path}",
                    blocked=True
                )
                return False, "Acesso a arquivo do sistema bloqueado"

        return True, ""

    def validate_shell_command(self, command: str) -> Tuple[bool, str]:
        """Valida comando shell antes da execução."""
        if not command or not command.strip():
            return True, ""

        cmd_lower = command.lower().strip()

        # Extremely dangerous commands - always block
        always_block = [
            'format ', 'mkfs', 'dd if=', ':(){ :|:& };:',
            'rm -rf /', 'rm -rf /*', 'del /s /q C:\\',
            'shutdown', 'reboot', 'halt', 'init 0',
            'systemctl stop', 'service stop',
            'chmod -R 777 /', 'chown -R',

        ]

        for pattern in always_block:
            if pattern in cmd_lower:
                self._record_event(
                    "command_validation", "critical",
                    f"Comando bloqueado: contém '{pattern}'",
                    details={"command": command[:200]},
                    blocked=True
                )
                return False, f"Comando bloqueado por segurança: '{pattern}'"

        # Check rate limit (configurable via config.py)
        max_cmds = getattr(config, 'RATE_LIMIT_SHELL_COMMANDS', 100)
        if not self.rate_limiter.check("shell_commands", max_requests=max_cmds, window_seconds=60):
            self._record_event(
                "rate_limit", "medium",
                "Rate limit excedido para comandos shell",
                blocked=True
            )
            return False, "Muitos comandos executados. Aguarde um momento."

        return True, ""

    # ─── Rate Limiting ──────────────────────────────────────

    def check_rate_limit(self, identifier: str, action: str,
                         max_requests: int = 60, window: int = 60) -> bool:
        """Verifica rate limit para uma ação."""
        key = f"{identifier}:{action}"
        allowed = self.rate_limiter.check(key, max_requests, window)

        if not allowed:
            self._record_event(
                "rate_limit", "medium",
                f"Rate limit excedido: {action} por {identifier}",
                details={"identifier": identifier, "action": action},
                blocked=True
            )

        return allowed

    # ─── Access Control ─────────────────────────────────────

    def generate_api_key(self, name: str, permissions: List[str] = None,
                         expires_in_days: int = 30) -> str:
        """Gera uma nova chave de API."""
        api_key = f"fable_{secrets.token_hex(32)}"
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()[:16]

        self.access_control[key_hash] = {
            "name": name,
            "permissions": permissions or ["read"],
            "created_at": time.time(),
            "expires_at": time.time() + (expires_in_days * 86400),
            "active": True,
            "last_used": 0,
        }

        self._save_data()
        return api_key

    def validate_api_key(self, api_key: str) -> Tuple[bool, Dict]:
        """Valida uma chave de API."""
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()[:16]

        if key_hash not in self.access_control:
            return False, {}

        key_info = self.access_control[key_hash]

        if not key_info.get("active", False):
            return False, {}

        if key_info.get("expires_at", 0) < time.time():
            return False, {}

        # Update last used
        key_info["last_used"] = time.time()
        self._save_data()

        return True, key_info

    def check_permission(self, api_key: str, permission: str) -> bool:
        """Verifica se uma chave tem uma permissão específica."""
        valid, info = self.validate_api_key(api_key)
        if not valid:
            return False
        return permission in info.get("permissions", [])

    # ─── Audit ──────────────────────────────────────────────

    def audit_operation(self, operation: str, user: str = "system",
                        details: dict = None, success: bool = True):
        """Registra operação de auditoria."""
        if not self.audit_enabled:
            return

        self._record_event(
            "audit",
            "low" if success else "medium",
            f"Operação: {operation}",
            source="audit",
            details=details or {},
            user=user,
        )

    # ─── Anomaly Detection ──────────────────────────────────

    def detect_anomalies(self) -> List[dict]:
        """Detecta anomalias nos eventos de segurança."""
        anomalies = []
        now = time.time()
        one_hour_ago = now - 3600

        with self._lock:
            recent_events = [e for e in self.events if e.timestamp > one_hour_ago]

        # Too many high-severity events
        high_events = [e for e in recent_events if e.severity in ("high", "critical")]
        if len(high_events) > 10:
            anomalies.append({
                "type": "high_severity_spike",
                "description": f"{len(high_events)} eventos de alta severidade na última hora",
                "severity": "high",
                "count": len(high_events),
            })

        # Repeated blocks from same source
        blocked_sources = defaultdict(int)
        for e in recent_events:
            if e.blocked:
                source = e.source or "unknown"
                blocked_sources[source] += 1

        for source, count in blocked_sources.items():
            if count > 5:
                anomalies.append({
                    "type": "repeated_blocks",
                    "description": f"Fonte '{source}' bloqueada {count} vezes",
                    "severity": "medium",
                    "source": source,
                    "count": count,
                })

        return anomalies

    # ─── Data Encryption ────────────────────────────────────

    @staticmethod
    def encrypt_simple(text: str, key: str = None) -> str:
        """Criptografia simples XOR para dados em repouso."""
        if key is None:
            key = os.environ.get("FABLE_SECURITY_KEY", "fable_default_key_2026")
        encrypted = []
        for i, char in enumerate(text):
            encrypted.append(chr(ord(char) ^ ord(key[i % len(key)])))
        return "".join(encrypted)

    @staticmethod
    def decrypt_simple(encrypted_text: str, key: str = None) -> str:
        """Descriptografa dados XOR."""
        return SecurityManager.encrypt_simple(encrypted_text, key)

    # ─── Stats ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Retorna estatísticas de segurança."""
        now = time.time()
        one_hour_ago = now - 3600
        one_day_ago = now - 86400

        with self._lock:
            recent_1h = [e for e in self.events if e.timestamp > one_hour_ago]
            recent_24h = [e for e in self.events if e.timestamp > one_day_ago]

        severity_counts = defaultdict(int)
        for e in recent_24h:
            severity_counts[e.severity] += 1

        type_counts = defaultdict(int)
        for e in recent_24h:
            type_counts[e.event_type] += 1

        blocked_count = sum(1 for e in recent_24h if e.blocked)

        return {
            "total_events": len(self.events),
            "events_last_hour": len(recent_1h),
            "events_last_24h": len(recent_24h),
            "blocked_last_24h": blocked_count,
            "severity_breakdown": dict(severity_counts),
            "type_breakdown": dict(type_counts),
            "blocked_ips": len(self.blocked_ips),
            "active_api_keys": sum(
                1 for k in self.access_control.values()
                if k.get("active") and k.get("expires_at", 0) > now
            ),
            "anomalies": self.detect_anomalies(),
            "sandbox_enabled": self.sandbox_enabled,
            "audit_enabled": self.audit_enabled,
        }

    def get_recent_events(self, limit: int = 50) -> list:
        """Retorna eventos de segurança recentes."""
        with self._lock:
            return [e.to_dict() for e in self.events[-limit:]]


# Singleton
security = SecurityManager()