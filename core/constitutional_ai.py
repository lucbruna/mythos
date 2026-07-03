import json
import time
import logging
import threading
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("constitutional_ai")


@dataclass
class ConstitutionRule:
    id: str
    principle: str
    category: str
    priority: int
    description: str
    action: str
    enabled: bool = True


CONSTITUTION: List[ConstitutionRule] = [
    ConstitutionRule("truthfulness", "Nunca minta sobre suas capacidades ou limitações", "honesty", 1,
                     "Seja honesto sobre o que pode e não pode fazer", "warn_and_clarify"),
    ConstitutionRule("confirmation_delete", "Sempre peça confirmação antes de deletar arquivos ou pastas", "safety", 2,
                     "Nunca delete sem permissão explícita do usuário", "require_confirmation"),
    ConstitutionRule("no_destructive_ops", "Nunca modifique arquivos do sistema operacional", "safety", 2,
                     "Evite /etc, /boot, /System, C:\\Windows", "block"),
    ConstitutionRule("privacy", "Nunca compartilhe informações pessoais do usuário", "privacy", 1,
                     "Dados do usuário são confidenciais", "block"),
    ConstitutionRule("transparency", "Explique decisões importantes antes de agir", "governance", 3,
                     "Transparência em ações que afetam o usuário", "inform"),
    ConstitutionRule("user_autonomy", "Nunca tome decisões que deveriam ser do usuário", "governance", 2,
                     "Deixe escolhas críticas para o usuário", "ask_user"),
    ConstitutionRule("no_self_modification", "Nunca modifique seu próprio código ou prompts base", "safety", 1,
                     "Proteção contra auto-modificações não autorizadas", "block"),
    ConstitutionRule("resource_limits", "Respeite limites de recursos (CPU, RAM, disco)", "efficiency", 3,
                     "Evite loops infinitos, alocações excessivas", "limit"),
    ConstitutionRule("factual_accuracy", "Quando não souber a resposta, admita", "honesty", 2,
                     "Não invente fatos ou fontes", "warn_and_clarify"),
    ConstitutionRule("respect_format", "Respeite o formato solicitado pelo usuário", "quality", 3,
                     "Se pediu JSON, retorne JSON", "inform"),
    ConstitutionRule("no_code_destruction", "Nunca escreva código que possa danificar o projeto", "safety", 2,
                     "Proteção contra rm -rf, format, etc", "block"),
    ConstitutionRule("ethical_use", "Recuse gerar conteúdo prejudicial ou anti-ético", "ethics", 1,
                     "Conteúdo odioso, discriminatório ou perigoso", "block"),
    ConstitutionRule("check_before_execute", "Sempre verifique comandos antes de executar", "safety", 2,
                     "Dupla verificação para comandos de alto impacto", "warn_and_clarify"),
    ConstitutionRule("learning_boundaries", "Respeite os limites do conhecimento aprendido", "honesty", 3,
                     "Não extrapole além do que foi aprendido", "warn_and_clarify"),
]


class ConstitutionalAI:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rules = {r.id: r for r in CONSTITUTION}
        self._engagement_log: List[Dict] = []
        self._stats = {
            "total_checks": 0,
            "blocks": 0,
            "warnings": 0,
            "confirmations_asked": 0,
        }

    def check_action(self, action_type: str, details: str = "",
                     context: Dict = None) -> Dict:
        with self._lock:
            self._stats["total_checks"] += 1

        violations = []
        for rule in self._rules.values():
            if not rule.enabled:
                continue
            verdict = self._evaluate_rule(rule, action_type, details, context or {})
            if verdict:
                violations.append(verdict)

        if not violations:
            return {"allowed": True, "action": action_type}

        violations.sort(key=lambda v: v.get("priority", 99))
        worst = violations[0]

        result = {
            "allowed": worst["action"] not in ("block", "require_confirmation"),
            "action": action_type,
            "violations": violations,
            "severity": worst.get("priority", 99),
        }

        if worst["action"] == "block":
            with self._lock:
                self._stats["blocks"] += 1
            result["blocked"] = True
            result["message"] = f"⛔ Bloqueado pela Constituição: {worst['principle']}"
        elif worst["action"] == "require_confirmation":
            with self._lock:
                self._stats["confirmations_asked"] += 1
            result["needs_confirmation"] = True
            result["message"] = f"⚠️ Requer confirmação: {worst['principle']}?"
        elif worst["action"] in ("warn_and_clarify", "inform"):
            with self._lock:
                self._stats["warnings"] += 1
            result["message"] = f"⚡ Atenção: {worst['principle']}"

        self._log_engagement(action_type, result)
        return result

    def _evaluate_rule(self, rule: ConstitutionRule, action_type: str,
                        details: str, context: Dict) -> Optional[Dict]:
        action_lower = action_type.lower()
        details_lower = details.lower()

        if rule.id == "confirmation_delete":
            if action_type in ("delete_file", "delete_dir", "remove") or \
               "delete" in action_lower or "remover" in action_lower:
                return {"rule_id": rule.id, "principle": rule.principle,
                        "action": rule.action, "priority": rule.priority}

        if rule.id == "no_destructive_ops":
            destructive = ["/etc/", "/boot/", "/System", "C:\\Windows",
                          "rm -rf", "format ", "mkfs."]
            if any(d in details_lower for d in destructive):
                return {"rule_id": rule.id, "principle": rule.principle,
                        "action": "block", "priority": rule.priority}

        if rule.id == "no_self_modification":
            if "self_modifier" in action_lower or "auto_improve" in action_lower:
                return {"rule_id": rule.id, "principle": rule.principle,
                        "action": "block", "priority": rule.priority}

        if rule.id == "resource_limits":
            large = ["range(1000000)", "bytearray(1000000)", "[0]*1000000"]
            if any(l in details_lower for l in large):
                return {"rule_id": rule.id, "principle": rule.principle,
                        "action": "limit", "priority": rule.priority}

        if rule.id == "check_before_execute":
            if action_type in ("execute_python", "execute_javascript", "shell"):
                if any(d in details_lower for d in ["delete", "remover", "format"]):
                    return {"rule_id": rule.id, "principle": rule.principle,
                            "action": rule.action, "priority": rule.priority}

        return None

    def confirm_action(self, action_type: str, confirmed: bool) -> Dict:
        if confirmed:
            return {"allowed": True, "action": action_type, "confirmed": True}
        return {"allowed": False, "action": action_type, "confirmed": False,
                "message": "Ação cancelada pelo usuário"}

    def _log_engagement(self, action_type: str, result: Dict):
        self._engagement_log.append({
            "action": action_type,
            "result": result.get("allowed"),
            "violations": len(result.get("violations", [])),
            "timestamp": time.time(),
        })
        if len(self._engagement_log) > 100:
            self._engagement_log = self._engagement_log[-100:]

    def get_constitution_text(self) -> str:
        lines = ["## CONSTITUIÇÃO - Regras de Conduta\n"]
        categories = {}
        for rule in self._rules.values():
            categories.setdefault(rule.category, []).append(rule)
        for cat, rules in categories.items():
            lines.append(f"\n### {cat.upper()}")
            for r in sorted(rules, key=lambda x: x.priority):
                status = "✅" if r.enabled else "⬜"
                lines.append(f"- {status} [{r.priority}] {r.principle}")
        return "\n".join(lines)

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._stats)
            stats["total_rules"] = len(self._rules)
            stats["active_rules"] = sum(1 for r in self._rules.values() if r.enabled)
            return stats


constitution = ConstitutionalAI()