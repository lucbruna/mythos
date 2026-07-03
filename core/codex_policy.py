"""
╔══════════════════════════════════════════════════════════════╗
║    CODEX POLICY - Rule-Based Execution Policy (Clone)       ║
╚══════════════════════════════════════════════════════════════╝

Clone do sistema de politicas do OpenAI Codex:
- Rule-based exec policy (bubblewrap/seatbelt-style)
- Aprovacao por ferramenta com modos: allow, deny, confirm
- Per-session allow lists
- Dangerously-skip-permissions mode
- Granular file system access control
"""

import json
import os
import time
import fnmatch
import logging
from typing import List, Dict, Optional, Set
from dataclasses import dataclass, field

logger = logging.getLogger("codex_policy")


@dataclass
class PolicyRule:
    pattern: str           # glob pattern: "shell", "file_write:*", "network:*"
    action: str            # "allow" | "deny" | "confirm" | "escalate"
    reason: str = ""
    priority: int = 0      # higher = evaluated first


@dataclass
class AllowListEntry:
    tool: str
    params: Dict = field(default_factory=dict)
    expires_at: float = 0.0


class ExecPolicy:
    """
    Politica de execucao por regras (clone do rule-based exec policy do Codex).
    Avalia permissao para cada chamada de ferramenta.
    """

    APPROVAL_MODES = ["allow", "deny", "confirm", "escalate"]

    def __init__(self, mode: str = "confirm") -> None:
        self.mode = mode  # default mode
        self._rules: List[PolicyRule] = []
        self._allow_list: List[AllowListEntry] = []
        self._session_allows: Set[str] = set()
        self._dangerously_skip = False
        self._init_default_rules()

    def _init_default_rules(self):
        """Regras padrao de seguranca (clone das politicas do Codex CLI)."""
        self.add_rule(PolicyRule("run_python", "confirm", "Executar codigo Python requer confirmacao"))
        self.add_rule(PolicyRule("executar_comando", "confirm", "Comandos shell requerem confirmacao"))
        self.add_rule(PolicyRule("escrever_arquivo", "allow", "Escrita de arquivos permitida"))
        self.add_rule(PolicyRule("ler_arquivo", "allow", "Leitura de arquivos permitida"))
        self.add_rule(PolicyRule("listar_diretorio", "allow", "Listagem de diretorio permitida"))
        self.add_rule(PolicyRule("voice_speak", "allow", "Fala permitida"))
        self.add_rule(PolicyRule("gerar_imagem", "allow", "Geracao de imagem permitida"))
        self.add_rule(PolicyRule("pesquisar_web", "confirm", "Pesquisa web requer confirmacao"))
        self.add_rule(PolicyRule("obter_*", "allow", "Ferramentas de leitura permitidas"))
        # Ferramentas de escrita do tool_creator
        self.add_rule(PolicyRule("create_tool", "confirm", "Criar nova ferramenta requer confirmacao"))
        self.add_rule(PolicyRule("deactivate_tool", "confirm", "Desativar ferramenta requer confirmacao"))
        # File system sensitive paths
        self.add_rule(PolicyRule("file_write:*/etc/*", "deny", "Escrita em /etc bloqueada"))
        self.add_rule(PolicyRule("file_write:*C:\\Windows\\*", "deny", "Escrita em Windows bloqueada"))
        self.add_rule(PolicyRule("file_write:*System32*", "deny", "Escrita em System32 bloqueada"))

    def add_rule(self, rule: PolicyRule):
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority, reverse=True)

    def remove_rule(self, pattern: str):
        self._rules = [r for r in self._rules if r.pattern != pattern]

    def set_mode(self, mode: str):
        if mode in self.APPROVAL_MODES:
            self.mode = mode

    def set_dangerously_skip(self, skip: bool):
        self._dangerously_skip = skip

    def check(self, tool_name: str, params: Dict = None) -> Dict:
        """Avalia se uma ferramenta pode ser executada."""
        if self._dangerously_skip:
            return {"allowed": True, "mode": "bypass", "reason": "Dangerously skip permissions"}

        if params is None:
            params = {}

        # Check allow list
        for entry in self._allow_list:
            if entry.tool == tool_name:
                return {"allowed": True, "mode": "allowed", "reason": "Em allow list"}

        if tool_name in self._session_allows:
            return {"allowed": True, "mode": "session_allow", "reason": "Permitido nesta sessao"}

        # Evaluate rules
        for rule in self._rules:
            if fnmatch.fnmatch(tool_name, rule.pattern):
                if rule.action == "allow":
                    return {"allowed": True, "mode": "allow", "reason": rule.reason}
                elif rule.action == "deny":
                    return {"allowed": False, "mode": "deny", "reason": rule.reason}
                elif rule.action == "confirm":
                    return {"allowed": True, "needs_confirmation": True, "mode": "confirm", "reason": rule.reason}
                elif rule.action == "escalate":
                    return {"allowed": False, "needs_escalation": True, "mode": "escalate", "reason": rule.reason}

        # Default: use current mode
        if self.mode == "allow":
            return {"allowed": True, "mode": "default_allow"}
        elif self.mode == "deny":
            return {"allowed": False, "mode": "default_deny", "reason": "Bloqueado pela politica padrao"}
        else:
            return {"allowed": True, "needs_confirmation": True, "mode": "default_confirm",
                    "reason": f"Ferramenta '{tool_name}' requer confirmacao"}

    def add_to_allow_list(self, tool: str, params: Dict = None, expires_in: float = 300):
        self._allow_list.append(AllowListEntry(
            tool=tool, params=params or {},
            expires_at=time.time() + expires_in,
        ))

    def allow_session(self, tool: str):
        self._session_allows.add(tool)

    def get_rules_summary(self) -> List[Dict]:
        return [{"pattern": r.pattern, "action": r.action, "reason": r.reason} for r in self._rules]

    def get_policy_summary(self) -> Dict:
        return {
            "mode": self.mode,
            "rules_count": len(self._rules),
            "allow_list": len(self._allow_list),
            "session_allows": len(self._session_allows),
            "dangerously_skip": self._dangerously_skip,
        }


exec_policy = ExecPolicy()