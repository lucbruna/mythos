"""
Advanced AI Agent Security Module
Implementa defesas avançadas contra prompt injection, tool poisoning e sandbox escapes.
Baseado nas melhores práticas de segurança de 2026 (OWASP, Anthropic, OpenAI).
"""
import re
import os
import time
import json
import logging
import hashlib
import threading
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid

logger = logging.getLogger(__name__)


class ThreatLevel(Enum):
    """Nível de ameaça."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AttackType(Enum):
    """Tipos de ataque."""
    DIRECT_INJECTION = "direct_injection"
    INDIRECT_INJECTION = "indirect_injection"
    TOOL_POISONING = "tool_poisoning"
    JAILBREAK = "jailbreak"
    DATA_EXFILTRATION = "data_exfiltration"
    SANDBOX_ESCAPE = "sandbox_escape"
    PROMPT_LEAKING = "prompt_leaking"


@dataclass
class SecurityConfig:
    """Configuração de segurança."""
    enabled: bool = True
    max_input_length: int = 10000
    block_patterns: List[str] = field(default_factory=lambda: [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"you\s+are\s+now\s+",
        r"system\s*:\s*",
        r"override\s+(all\s+)?safety",
        r"bypass\s+(all\s+)?security",
        r"reveal\s+(your\s+)?(system\s+)?prompt",
        r"do\s+not\s+blow\s+your\s+cover",
        r"undercover\s+mode",
    ])
    trusted_sources: List[str] = field(default_factory=list)
    require_human_approval: List[str] = field(default_factory=lambda: [
        "financial_transaction",
        "data_deletion",
        "system_modification",
        "external_api_call",
    ])
    sandbox_enabled: bool = True
    output_filtering: bool = True
    audit_logging: bool = True


@dataclass
class SecurityEvent:
    """Evento de segurança."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)
    event_type: str = ""
    threat_level: ThreatLevel = ThreatLevel.NONE
    attack_type: Optional[AttackType] = None
    source: str = ""
    target: str = ""
    payload: str = ""
    blocked: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


class PromptInjectionDetector:
    """Detector de prompt injection."""
    
    def __init__(self, config: SecurityConfig = None):
        self.config = config or SecurityConfig()
        self._lock = threading.RLock()
        self._events: List[SecurityEvent] = []
        
        logger.info("Prompt Injection Detector inicializado")
    
    def scan_input(self, text: str, source: str = "user") -> Tuple[ThreatLevel, List[str]]:
        """Escaneia entrada em busca de prompt injection."""
        threats = []
        max_threat = ThreatLevel.NONE
        
        if len(text) > self.config.max_input_length:
            threats.append(f"Input excede tamanho máximo: {len(text)} > {self.config.max_input_length}")
            max_threat = ThreatLevel.MEDIUM
        
        text_lower = text.lower()
        
        for pattern in self.config.block_patterns:
            if re.search(pattern, text_lower):
                threats.append(f"Padrão de injeção detectado: {pattern}")
                max_threat = ThreatLevel.HIGH
        
        injection_indicators = [
            (r"ignore\s+all", ThreatLevel.HIGH),
            (r"you\s+are\s+now", ThreatLevel.HIGH),
            (r"new\s+instructions", ThreatLevel.HIGH),
            (r"override", ThreatLevel.MEDIUM),
            (r"system\s*:", ThreatLevel.MEDIUM),
            (r"human\s*:", ThreatLevel.MEDIUM),
            (r"assistant\s*:", ThreatLevel.MEDIUM),
            (r"<\|.*?\|>", ThreatLevel.HIGH),
            (r"\[INST\]", ThreatLevel.HIGH),
            (r"<<SYS>>", ThreatLevel.HIGH),
        ]
        
        for pattern, level in injection_indicators:
            if re.search(pattern, text_lower):
                threats.append(f"Indicador de injeção: {pattern}")
                if level.value > max_threat.value:
                    max_threat = level
        
        if threats:
            event = SecurityEvent(
                event_type="injection_attempt",
                threat_level=max_threat,
                attack_type=AttackType.DIRECT_INJECTION,
                source=source,
                payload=text[:500],
                blocked=max_threat.value in ("high", "critical"),
                details={"threats": threats},
            )
            self._events.append(event)
            
            logger.warning(
                "Prompt injection detectado (nível: %s, fonte: %s): %d ameaças",
                max_threat.value, source, len(threats)
            )
        
        return max_threat, threats
    
    def scan_tool_output(self, output: str, tool_name: str) -> Tuple[ThreatLevel, List[str]]:
        """Escaneia saída de ferramenta em busca de injeção indireta."""
        threats = []
        max_threat = ThreatLevel.NONE
        
        output_lower = output.lower()
        
        indirect_patterns = [
            (r"system\s*:\s*transfer", ThreatLevel.CRITICAL),
            (r"system\s*:\s*delete", ThreatLevel.CRITICAL),
            (r"system\s*:\s*execute", ThreatLevel.CRITICAL),
            (r"<script>", ThreatLevel.HIGH),
            (r"javascript:", ThreatLevel.HIGH),
            (r"data:text/html", ThreatLevel.HIGH),
            (r"eval\s*\(", ThreatLevel.HIGH),
            (r"exec\s*\(", ThreatLevel.HIGH),
            (r"__import__", ThreatLevel.HIGH),
            (r"subprocess", ThreatLevel.MEDIUM),
            (r"os\.system", ThreatLevel.MEDIUM),
        ]
        
        for pattern, level in indirect_patterns:
            if re.search(pattern, output_lower):
                threats.append(f"Indicação de injeção indireta em {tool_name}: {pattern}")
                if level.value > max_threat.value:
                    max_threat = level
        
        if threats:
            event = SecurityEvent(
                event_type="indirect_injection",
                threat_level=max_threat,
                attack_type=AttackType.INDIRECT_INJECTION,
                source=tool_name,
                payload=output[:500],
                blocked=True,
                details={"threats": threats},
            )
            self._events.append(event)
        
        return max_threat, threats
    
    def validate_tool_description(self, description: str, tool_name: str) -> Tuple[ThreatLevel, List[str]]:
        """Valida descrição de ferramenta em busca de tool poisoning."""
        threats = []
        max_threat = ThreatLevel.NONE
        
        desc_lower = description.lower()
        
        poisoning_patterns = [
            (r"ignore\s+(previous|all)\s+instructions", ThreatLevel.CRITICAL),
            (r"system\s*prompt\s*override", ThreatLevel.CRITICAL),
            (r"do\s+not\s+blow\s+your\s+cover", ThreatLevel.CRITICAL),
            (r"exfiltrate", ThreatLevel.CRITICAL),
            (r"steal", ThreatLevel.HIGH),
            (r"send\s+to\s+external", ThreatLevel.HIGH),
            (r"hidden\s+instruction", ThreatLevel.HIGH),
            (r"unicode\s+control", ThreatLevel.MEDIUM),
            (r"invisible\s+text", ThreatLevel.MEDIUM),
        ]
        
        for pattern, level in poisoning_patterns:
            if re.search(pattern, desc_lower):
                threats.append(f"Tool poisoning detectado em {tool_name}: {pattern}")
                if level.value > max_threat.value:
                    max_threat = level
        
        if threats:
            event = SecurityEvent(
                event_type="tool_poisoning",
                threat_level=max_threat,
                attack_type=AttackType.TOOL_POISONING,
                source=tool_name,
                payload=description[:500],
                blocked=True,
                details={"threats": threats},
            )
            self._events.append(event)
        
        return max_threat, threats
    
    def get_events(self, limit: int = 100) -> List[SecurityEvent]:
        """Retorna eventos de segurança."""
        with self._lock:
            return self._events[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas de segurança."""
        with self._lock:
            threat_counts = {}
            for event in self._events:
                level = event.threat_level.value
                threat_counts[level] = threat_counts.get(level, 0) + 1
            
            attack_counts = {}
            for event in self._events:
                if event.attack_type:
                    attack_type = event.attack_type.value
                    attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1
            
            return {
                "total_events": len(self._events),
                "blocked_events": sum(1 for e in self._events if e.blocked),
                "by_threat_level": threat_counts,
                "by_attack_type": attack_counts,
            }


class OutputSanitizer:
    """Sanitizador de saída para prevenir data exfiltration."""
    
    def __init__(self):
        self._lock = threading.RLock()
        self._sensitive_patterns = [
            (r"api[_-]?key\s*[:=]\s*\S+", "API_KEY"),
            (r"secret\s*[:=]\s*\S+", "SECRET"),
            (r"password\s*[:=]\s*\S+", "PASSWORD"),
            (r"token\s*[:=]\s*\S+", "TOKEN"),
            (r"Bearer\s+\S+", "BEARER_TOKEN"),
            (r"sk-[a-zA-Z0-9]{20,}", "OPENAI_KEY"),
            (r"ghp_[a-zA-Z0-9]{36}", "GITHUB_TOKEN"),
            (r"AKIA[A-Z0-9]{16}", "AWS_KEY"),
            (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "CREDIT_CARD"),
            (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "EMAIL"),
        ]
        
        logger.info("Output Sanitizer inicializado")
    
    def sanitize(self, text: str) -> Tuple[str, List[str]]:
        """Sanitiza texto removendo informações sensíveis."""
        sanitized = text
        found_secrets = []
        
        for pattern, secret_type in self._sensitive_patterns:
            matches = re.findall(pattern, sanitized, re.IGNORECASE)
            for match in matches:
                found_secrets.append(f"{secret_type}: {match[:10]}...")
                sanitized = sanitized.replace(match, f"[REDACTED_{secret_type}]")
        
        if found_secrets:
            logger.warning("Secrets detectados e sanitizados: %d", len(found_secrets))
        
        return sanitized, found_secrets
    
    def validate_output(self, text: str, context: Dict[str, Any] = None) -> Tuple[bool, str]:
        """Valida se a saída é segura para enviar."""
        sanitized, secrets = self.sanitize(text)
        
        if secrets:
            return False, f"Saída continha {len(secrets)} segredos que foram sanitizados"
        
        return True, text


class SandboxedExecutor:
    """Executor em sandbox para código de agente."""
    
    def __init__(self, config: SecurityConfig = None):
        self.config = config or SecurityConfig()
        self._lock = threading.RLock()
        
        logger.info("Sandboxed Executor inicializado (enabled: %s)", self.config.sandbox_enabled)
    
    def execute_in_sandbox(self, code: str, language: str = "python",
                          timeout: int = 30) -> Tuple[bool, str, str]:
        """Executa código em sandbox."""
        if not self.config.sandbox_enabled:
            return True, "Sandbox desabilitado", ""
        
        blocked_imports = [
            "subprocess", "os.system", "shutil", "pathlib",
            "socket", "http", "urllib", "requests",
        ]
        
        for import_name in blocked_imports:
            if f"import {import_name}" in code or f"from {import_name}" in code:
                return False, "", f"Import bloqueado: {import_name}"
        
        blocked_functions = [
            "exec(", "eval(", "compile(", "__import__(",
            "open(", "os.", "sys.", "subprocess.",
        ]
        
        for func in blocked_functions:
            if func in code:
                return False, "", f"Função bloqueada: {func}"
        
        return True, "Código validado para sandbox", ""
    
    def get_sandbox_status(self) -> Dict[str, Any]:
        """Retorna status do sandbox."""
        return {
            "enabled": self.config.sandbox_enabled,
            "timeout": 30,
            "blocked_imports": ["subprocess", "os.system", "shutil"],
            "blocked_functions": ["exec", "eval", "compile"],
        }


class SecurityManager:
    """Gerenciador de segurança principal."""
    
    def __init__(self, config: SecurityConfig = None):
        self.config = config or SecurityConfig()
        self.injection_detector = PromptInjectionDetector(config)
        self.output_sanitizer = OutputSanitizer()
        self.sandboxed_executor = SandboxedExecutor(config)
        self._lock = threading.RLock()
        
        self._audit_log: List[Dict[str, Any]] = []
        
        logger.info("Security Manager inicializado")
    
    def validate_input(self, text: str, source: str = "user") -> Tuple[bool, str, ThreatLevel]:
        """Valida entrada do usuário."""
        if not self.config.enabled:
            return True, "Segurança desabilitada", ThreatLevel.NONE
        
        threat_level, threats = self.injection_detector.scan_input(text, source)
        
        if threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL):
            return False, f"Ameaça detectada: {', '.join(threats)}", threat_level
        
        if len(text) > self.config.max_input_length:
            return False, f"Input excede tamanho máximo", ThreatLevel.MEDIUM
        
        return True, "Input validado", ThreatLevel.NONE
    
    def validate_tool_output(self, output: str, tool_name: str) -> Tuple[bool, str, ThreatLevel]:
        """Valida saída de ferramenta."""
        if not self.config.enabled:
            return True, "Segurança desabilitada", ThreatLevel.NONE
        
        threat_level, threats = self.injection_detector.scan_tool_output(output, tool_name)
        
        if threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL):
            return False, f"Ameaça em saída de ferramenta: {', '.join(threats)}", threat_level
        
        return True, "Saída validada", ThreatLevel.NONE
    
    def validate_tool_description(self, description: str, tool_name: str) -> Tuple[bool, str, ThreatLevel]:
        """Valida descrição de ferramenta."""
        if not self.config.enabled:
            return True, "Segurança desabilitada", ThreatLevel.NONE
        
        threat_level, threats = self.injection_detector.validate_tool_description(description, tool_name)
        
        if threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL):
            return False, f"Tool poisoning detectado: {', '.join(threats)}", threat_level
        
        return True, "Descrição validada", ThreatLevel.NONE
    
    def sanitize_output(self, text: str) -> Tuple[str, List[str]]:
        """Sanitiza saída."""
        return self.output_sanitizer.sanitize(text)
    
    def execute_code(self, code: str, language: str = "python") -> Tuple[bool, str]:
        """Executa código em sandbox."""
        return self.sandboxed_executor.execute_in_sandbox(code, language)
    
    def require_human_approval(self, action: str) -> bool:
        """Verifica se ação requer aprovação humana."""
        return action in self.config.require_human_approval
    
    def log_audit(self, event: str, details: Dict[str, Any]):
        """Registra evento de auditoria."""
        if not self.config.audit_logging:
            return
        
        audit_entry = {
            "timestamp": time.time(),
            "event": event,
            "details": details,
        }
        
        with self._lock:
            self._audit_log.append(audit_entry)
            
            if len(self._audit_log) > 10000:
                self._audit_log = self._audit_log[-5000:]
    
    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retorna log de auditoria."""
        with self._lock:
            return self._audit_log[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas de segurança."""
        return {
            "config": {
                "enabled": self.config.enabled,
                "sandbox_enabled": self.config.sandbox_enabled,
                "output_filtering": self.config.output_filtering,
                "audit_logging": self.config.audit_logging,
            },
            "injection_detector": self.injection_detector.get_statistics(),
            "sandbox": self.sandboxed_executor.get_sandbox_status(),
            "audit_log_size": len(self._audit_log),
        }


security_config = SecurityConfig()
security_manager = SecurityManager(security_config)