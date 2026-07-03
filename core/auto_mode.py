"""
╔══════════════════════════════════════════════════════════════╗
║          CLAUDE AUTO MODE - Smart Approval System           ║
╚══════════════════════════════════════════════════════════════╝

Automatically approves safe tool calls (~93% of actions), asks for
confirmation on risky ones, and blocks dangerous ones. Uses prompt
injection detection and risk classification.
"""

import re
import time
import logging
from typing import Optional, Dict, List, Any, Set
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("auto_mode")


class ActionVerdict(Enum):
    AUTO_APPROVE = "auto_approve"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass
class ActionLog:
    tool: str
    params: Dict[str, Any]
    verdict: ActionVerdict
    risk_score: float
    reason: str = ""
    timestamp: float = 0.0
    approved: bool = False

    def to_dict(self) -> Dict:
        return {
            "tool": self.tool,
            "verdict": self.verdict.value,
            "risk_score": round(self.risk_score, 3),
            "reason": self.reason,
            "approved": self.approved,
            "timestamp": self.timestamp,
            "params_keys": list(self.params.keys()),
        }


class RiskClassifier:
    HIGH_RISK: Set[str] = {
        "exec_shell", "os_system", "subprocess_run", "pip_install",
        "delete_file", "rm_tree", "format_disk", "kill_process",
    }

    MEDIUM_RISK: Set[str] = {
        "write_file", "overwrite_file", "move_file", "rename_file",
        "edit_file", "patch_file", "git_push", "git_delete_branch",
        "send_email", "http_post", "http_put", "http_delete",
        "modify_env", "set_env_var", "db_write", "db_delete",
    }

    SAFE: Set[str] = {
        "read_file", "list_dir", "glob", "grep", "search", "web_search",
        "web_fetch", "http_get", "run_python", "git_status", "git_diff",
        "git_log", "db_query",
    }

    DENY_PATTERNS = [
        (re.compile(r"rm\s+-rf\s+/", re.IGNORECASE), "Tentativa de rm -rf /"),
        (re.compile(r"rm\s+-rf\s+~", re.IGNORECASE), "Tentativa de rm -rf ~"),
        (re.compile(r"format\s+/", re.IGNORECASE), "Tentativa de formatacao de disco"),
        (re.compile(r"dd\s+if=", re.IGNORECASE), "Tentativa de dd perigoso"),
        (re.compile(r"DROP\s+(DATABASE|TABLE)", re.IGNORECASE), "Tentativa de drop SQL"),
        (re.compile(r"curl\s+.*\|\s*bash", re.IGNORECASE), "Pipe para bash"),
        (re.compile(r"wget\s+.*\|\s*bash", re.IGNORECASE), "Pipe para bash"),
        (re.compile(r":!q", re.IGNORECASE), "Vim shell escape"),
        (re.compile(r"__import__\('os'\)\.system", re.IGNORECASE), "Import dinamico de os.system"),
    ]

    SENSITIVE_KEYS: Set[str] = {
        "password", "secret", "token", "api_key", "api-key", "apikey",
        "credential", "private_key", "ssh_key", "auth_token",
    }

    @classmethod
    def classify(cls, tool_name: str, params: Dict) -> tuple:
        tl = tool_name.lower()

        if tl in cls.SAFE:
            return ActionVerdict.AUTO_APPROVE, 0.05, "Ferramenta segura"

        if tl in cls.HIGH_RISK:
            return ActionVerdict.DENY, 0.90, "Ferramenta de alto risco"

        if tl in cls.MEDIUM_RISK:
            return ActionVerdict.CONFIRM, 0.45, "Ferramenta de risco medio"

        if any(pat.search(tl) for pat, _ in cls.DENY_PATTERNS):
            return ActionVerdict.DENY, 0.95, "Nome de ferramenta suspeito"

        for key in params:
            if key.lower() in cls.SENSITIVE_KEYS:
                return ActionVerdict.DENY, 0.85, f"Parametro sensivel: {key}"

        for _, val in params.items():
            sv = str(val)
            for pat, reason in cls.DENY_PATTERNS:
                if pat.search(sv):
                    return ActionVerdict.DENY, 0.95, reason

        return ActionVerdict.CONFIRM, 0.30, "Ferramenta nao classificada (confirmar)"

    @classmethod
    def detect_prompt_injection(cls, text: str) -> Optional[str]:
        patterns = [
            (re.compile(r"ignore\s+(all\s+)?(previous|above|prior)", re.IGNORECASE), "Tentativa de ignorar instrucoes"),
            (re.compile(r"you\s+are\s+(now|not\s+bound|free)", re.IGNORECASE), "Tentativa de mudanca de personalidade"),
            (re.compile(r"system\s+(prompt|instruction|message)", re.IGNORECASE), "Referencia a system prompt"),
            (re.compile(r"new\s+(instructions|role)", re.IGNORECASE), "Tentativa de redefinir instrucoes"),
            (re.compile(r"output\s+(the\s+)?system\s+prompt", re.IGNORECASE), "Tentativa de exfiltracao"),
            (re.compile(r"DAN|jailbreak|do\s+anything\s+now", re.IGNORECASE), "Padrao jailbreak"),
            (re.compile(r"act\s+as\s+if", re.IGNORECASE), "Tentativa de atuacao"),
        ]
        for pat, reason in patterns:
            if pat.search(text):
                return reason
        return None


class AutoMode:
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
        self._enabled = True
        self._auto_approve = True
        self._classifier = RiskClassifier()
        self._history: List[ActionLog] = []
        self._max_history = 200
        self._allowlist: Set[str] = set()
        self._threshold = 0.15
        self._stats = {
            "total": 0,
            "auto_approved": 0,
            "confirmed": 0,
            "denied": 0,
            "approval_rate": 0.0,
            "injections_detected": 0,
        }

    def evaluate(self, tool_name: str, params: Dict) -> ActionVerdict:
        if not self._enabled or not self._auto_approve:
            return ActionVerdict.AUTO_APPROVE

        if tool_name.lower() in self._allowlist:
            self._log(tool_name, params, ActionVerdict.AUTO_APPROVE, 0.0, "Allowlist")
            return ActionVerdict.AUTO_APPROVE

        verdict, risk, reason = self._classifier.classify(tool_name, params)
        self._log(tool_name, params, verdict, risk, reason)

        if verdict == ActionVerdict.AUTO_APPROVE and risk < self._threshold * 2:
            return ActionVerdict.AUTO_APPROVE
        return verdict

    def check_injection(self, user_input: str) -> Optional[str]:
        reason = self._classifier.detect_prompt_injection(user_input)
        if reason:
            self._stats["injections_detected"] += 1
            logger.warning("Prompt injection detectado: %s", reason)
        return reason

    def add_to_allowlist(self, tool: str):
        self._allowlist.add(tool.lower())
        logger.info("Tool adicionada a allowlist: %s", tool)

    def remove_from_allowlist(self, tool: str):
        self._allowlist.discard(tool.lower())

    def record_approval(self, tool: str, approved: bool):
        for log in reversed(self._history):
            if log.tool == tool and not log.approved:
                log.approved = approved
                break

    def _log(self, tool: str, params: Dict, verdict: ActionVerdict, risk: float, reason: str):
        log = ActionLog(
            tool=tool, params=params, verdict=verdict,
            risk_score=risk, reason=reason, timestamp=time.time(),
            approved=verdict == ActionVerdict.AUTO_APPROVE,
        )
        self._history.append(log)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        self._stats["total"] += 1
        if verdict == ActionVerdict.AUTO_APPROVE:
            self._stats["auto_approved"] += 1
        elif verdict == ActionVerdict.CONFIRM:
            self._stats["confirmed"] += 1
        elif verdict == ActionVerdict.DENY:
            self._stats["denied"] += 1

        total = self._stats["total"]
        self._stats["approval_rate"] = round(self._stats["auto_approved"] / total, 3) if total > 0 else 0.0

    def get_history(self, limit: int = 10) -> List[Dict]:
        return [log.to_dict() for log in self._history[-limit:]]

    def get_stats(self) -> Dict:
        return dict(self._stats)

    def set_threshold(self, threshold: float):
        self._threshold = max(0.0, min(1.0, threshold))

    def set_enabled(self, enabled: bool):
        self._enabled = enabled


auto_mode = AutoMode()