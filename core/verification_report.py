"""
╔══════════════════════════════════════════════════════════════╗
║        VERIFICATION REPORT - Fable 5 Self-Verification       ║
╚══════════════════════════════════════════════════════════════╝

Data model for the self-verification loop.
Defines the types of issues that the AdversarialAgent can detect.
"""

import time
from typing import Optional, List
from dataclasses import dataclass, field
from enum import Enum


class IssueSeverity(Enum):
    CRITICAL = "critical"   # Bloqueante - deve ser corrigido antes de prosseguir
    MAJOR = "major"         # Impacta funcionalidade - deve ser corrigido
    MINOR = "minor"         # Melhoria - pode ser corrigido
    SUGGESTION = "suggestion"  # Sugestão - não bloqueante


class IssueCategory(Enum):
    BUG = "bug"                     # Erro de lógica, exceção, crash
    REGRESSION = "regression"       # Funcionalidade quebrada
    SECURITY = "security"           # Vulnerabilidade, vazamento de dados
    PERFORMANCE = "performance"     # Query N+1, algoritmo ineficiente
    EDGE_CASE = "edge_case"         # Caso de borda não tratado
    INCOMPLETE = "incomplete"       # Resposta/solução incompleta
    INCORRECT = "incorrect"         # Resposta/solução incorreta
    STYLE = "style"                 # Código não padronizado
    DOCUMENTATION = "documentation"  # Falta documentação/explicação
    SECURITY_CONCERN = "security_concern"  # Preocupação de segurança
    USABILITY = "usability"         # Problema de usabilidade


@dataclass
class VerificationIssue:
    """
    A single issue found during adversarial review.
    Each issue has a category, severity, location, and description.
    """
    category: IssueCategory = IssueCategory.BUG
    severity: IssueSeverity = IssueSeverity.MAJOR
    title: str = ""
    description: str = ""
    location: str = ""          # Onde está o problema (arquivo, linha, seção)
    suggestion: str = ""        # Sugestão de correção (opcional)
    evidence: str = ""          # Evidência que comprova o problema
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "category": self.category.value,
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "location": self.location,
            "suggestion": self.suggestion,
            "evidence": self.evidence,
        }


@dataclass
class VerificationReport:
    """
    Complete verification report from the AdversarialAgent.
    Contains all issues found, a verdict, and a confidence score.
    """
    target_agent: str = ""        # Agente que produziu o resultado revisado
    task_description: str = ""    # Tarefa original
    verdict: str = "PENDING"      # PASS, FAIL, PENDING
    issues: List[VerificationIssue] = field(default_factory=list)
    summary: str = ""             # Resumo geral da verificação
    confidence: float = 1.0       # Confiança na verificação (0.0 a 1.0)
    review_time_ms: float = 0.0   # Tempo que levou para revisar
    timestamp: float = field(default_factory=time.time)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    @property
    def has_critical_issues(self) -> bool:
        return any(i.severity == IssueSeverity.CRITICAL for i in self.issues)

    @property
    def has_major_issues(self) -> bool:
        return any(i.severity == IssueSeverity.MAJOR for i in self.issues)

    @property
    def total_issues(self) -> int:
        return len(self.issues)

    def add_issue(self, issue: VerificationIssue):
        self.issues.append(issue)

    def to_dict(self) -> dict:
        return {
            "target_agent": self.target_agent,
            "task_description": self.task_description[:100],
            "verdict": self.verdict,
            "issues": [i.to_dict() for i in self.issues],
            "total_issues": self.total_issues,
            "critical_count": sum(1 for i in self.issues if i.severity == IssueSeverity.CRITICAL),
            "major_count": sum(1 for i in self.issues if i.severity == IssueSeverity.MAJOR),
            "summary": self.summary,
            "confidence": self.confidence,
            "review_time_ms": self.review_time_ms,
        }

    def summary_text(self) -> str:
        """Formata o relatório como texto legível para o LLM."""
        lines = [
            f"## Verification Report: {self.verdict}",
            f"Target: {self.target_agent}",
            f"Confidence: {self.confidence:.0%}",
            f"Review time: {self.review_time_ms:.0f}ms",
            "",
        ]
        if self.summary:
            lines.append(f"Summary: {self.summary}")
            lines.append("")

        if self.issues:
            lines.append(f"### Issues Found ({self.total_issues})")
            for i, issue in enumerate(self.issues, 1):
                lines.append(f"\n{i}. [{issue.severity.value.upper()}] {issue.title}")
                lines.append(f"   Category: {issue.category.value}")
                lines.append(f"   {issue.description}")
                if issue.location:
                    lines.append(f"   Location: {issue.location}")
                if issue.suggestion:
                    lines.append(f"   Suggestion: {issue.suggestion}")

        return "\n".join(lines)
