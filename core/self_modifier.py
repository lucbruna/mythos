"""
╔══════════════════════════════════════════════════════════════╗
║             CODE ANALYZER - Static Code Analysis             ║
╚══════════════════════════════════════════════════════════════╝

Read-only code analysis tool that:
- Analyzes Python source files for quality issues
- Generates improvement reports (never modifies code directly)
- Detects TODOs, FIXMEs, unused imports, complexity issues
- Provides actionable suggestions via reports
"""

import os
import ast
import re
import time
from typing import Optional, List, Dict, Any

from core import config


class AnalysisIssue:
    """A single issue found during code analysis."""

    def __init__(self, issue_type: str, severity: str, message: str,
                 line: int = 0, suggestion: str = ""):
        self.type = issue_type       # "todo", "complexity", "style", "error", "unused"
        self.severity = severity      # "info", "warning", "error"
        self.message = message
        self.line = line
        self.suggestion = suggestion

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "severity": self.severity,
            "message": self.message,
            "line": self.line,
            "suggestion": self.suggestion,
        }


class CodeAnalysisReport:
    """Report generated from analyzing a single file."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.lines = 0
        self.size = 0
        self.functions: List[Dict] = []
        self.classes: List[str] = []
        self.imports: List[str] = []
        self.issues: List[AnalysisIssue] = []
        self.complexity_score = 0
        self.has_syntax_error = False

    def to_dict(self) -> dict:
        return {
            "file": self.filepath,
            "filename": self.filename,
            "lines": self.lines,
            "size": self.size,
            "functions": self.functions,
            "classes": self.classes,
            "imports": self.imports[:20],
            "issues": [i.to_dict() for i in self.issues],
            "complexity_score": self.complexity_score,
            "has_syntax_error": self.has_syntax_error,
            "issue_count": len(self.issues),
            "summary": self._summary(),
        }

    def _summary(self) -> str:
        if self.has_syntax_error:
            return "❌ Erro de sintaxe detectado"
        parts = []
        if self.issues:
            errors = sum(1 for i in self.issues if i.severity == "error")
            warnings = sum(1 for i in self.issues if i.severity == "warning")
            infos = sum(1 for i in self.issues if i.severity == "info")
            if errors:
                parts.append(f"{errors} erro(s)")
            if warnings:
                parts.append(f"{warnings} aviso(s)")
            if infos:
                parts.append(f"{infos} sugestão(ões)")
        clean = "limpo" if not self.issues else ", ".join(parts)
        return f"{len(self.functions)} funções, {len(self.classes)} classes, {clean}"


class SelfModifier:
    """
    Safe, read-only code analyzer.

    Analyzes Python files and produces reports with improvement suggestions.
    NEVER modifies source code automatically.
    """

    def __init__(self) -> None:
        self.base_dir = config.BASE_DIR
        self.reports_dir = os.path.join(config.DATA_DIR, "analysis_reports")
        os.makedirs(self.reports_dir, exist_ok=True)
        self.history_file = os.path.join(config.DATA_DIR, "analysis_history.json")
        self.auto_modify_enabled = False  # Always False - never auto-modify
        self.history: List[Dict] = []
        self._load_history()

    def _load_history(self):
        if os.path.exists(self.history_file):
            try:
                import json
                with open(self.history_file, "r") as f:
                    self.history = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self.history_file + ".corrupted"
                try:
                    os.replace(self.history_file, corrupted)
                except OSError:
                    pass
                self.history = []

    def _save_history(self):
        import json
        tmp = self.history_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.history[-200:], f, indent=2)
        os.replace(tmp, self.history_file)

    def analyze_code(self, filepath: str) -> CodeAnalysisReport:
        """
        Analyze a Python file and return a detailed report.
        This is the main entry point - read-only analysis only.
        """
        report = CodeAnalysisReport(filepath)

        if not os.path.exists(filepath):
            report.issues.append(AnalysisIssue(
                "error", "error", "Arquivo não encontrado"
            ))
            return report

        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        report.size = len(content)
        report.lines = content.count("\n") + 1

        # AST analysis
        try:
            tree = ast.parse(content)
            report.has_syntax_error = False

            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    func_complexity = len(list(ast.walk(node))) // 10
                    report.functions.append({
                        "name": node.name,
                        "line": node.lineno,
                        "complexity": func_complexity,
                        "has_docstring": (node.body and
                                          isinstance(node.body[0], ast.Expr) and
                                          isinstance(node.body[0].value, (ast.Constant, ast.Str))),
                    })
                    report.complexity_score += func_complexity

                    # Flag overly complex functions
                    if func_complexity > 10:
                        report.issues.append(AnalysisIssue(
                            "complexity", "warning",
                            f"Função '{node.name}' muito complexa (score: {func_complexity})",
                            node.lineno,
                            "Considere dividir em funções menores"
                        ))

                    # Flag missing docstrings
                    if not (node.body and isinstance(node.body[0], ast.Expr) and
                            isinstance(node.body[0].value, (ast.Constant, ast.Str))):
                        if not node.name.startswith('_'):  # Skip private methods
                            report.issues.append(AnalysisIssue(
                                "style", "info",
                                f"Função '{node.name}' sem docstring",
                                node.lineno,
                                "Adicione uma docstring descrevendo o propósito"
                            ))

                elif isinstance(node, ast.ClassDef):
                    report.classes.append(node.name)

                    if not (node.body and isinstance(node.body[0], ast.Expr) and
                            isinstance(node.body[0].value, (ast.Constant, ast.Str))):
                        report.issues.append(AnalysisIssue(
                            "style", "info",
                            f"Classe '{node.name}' sem docstring",
                            node.lineno,
                            "Adicione uma docstring descrevendo a classe"
                        ))

                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        report.imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        report.imports.append(node.module)

        except SyntaxError as e:
            report.has_syntax_error = True
            report.issues.append(AnalysisIssue(
                "error", "error", f"Erro de sintaxe: {str(e)}",
                e.lineno or 0,
                "Corrija o erro de sintaxe antes de continuar"
            ))
            return report

        # Line-based analysis
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()

            # Detect TODOs/FIXMEs
            if stripped.startswith("# TODO") or stripped.startswith("# TODO:"):
                report.issues.append(AnalysisIssue(
                    "todo", "info",
                    f"TODO pendente: {stripped[6:].strip()}" if len(stripped) > 6 else "TODO pendente",
                    i,
                    "Implemente ou resolva o TODO"
                ))
            elif stripped.startswith("# FIXME") or stripped.startswith("# FIXME:"):
                report.issues.append(AnalysisIssue(
                    "todo", "warning",
                    f"FIXME pendente: {stripped[7:].strip()}" if len(stripped) > 7 else "FIXME pendente",
                    i,
                    "Corrija o problema antes do deploy"
                ))
            elif stripped.startswith("# XXX"):
                report.issues.append(AnalysisIssue(
                    "todo", "info",
                    f"XXX pendente: {stripped[4:].strip()}" if len(stripped) > 4 else "XXX pendente",
                    i,
                    "Revise este trecho"
                ))

            # Detect bare except (anti-pattern)
            if stripped.startswith("except:") or stripped == "except :":
                report.issues.append(AnalysisIssue(
                    "style", "warning",
                    "Uso de except: sem especificar exceção",
                    i,
                    "Use 'except Exception:' ou uma exceção específica"
                ))

            # Detect very long lines
            if len(stripped) > 120:
                report.issues.append(AnalysisIssue(
                    "style", "info",
                    f"Linha muito longa ({len(stripped)} caracteres, máximo recomendado: 120)",
                    i,
                    "Quebre a linha em múltiplas linhas"
                ))

            # Detect print() statements in non-script files
            if re.match(r'^\s*print\s*\(', stripped) and not filepath.endswith('_test.py'):
                if 'print_banner' not in content and 'def main' not in content:
                    report.issues.append(AnalysisIssue(
                        "style", "info",
                        "Uso de print() - considere usar logging",
                        i,
                        "Substitua por log_manager.info()"
                    ))

        return report

    def generate_report(self, filepath: str) -> dict:
        """Analyze a file and return a report dictionary."""
        report = self.analyze_code(filepath)

        # Log the analysis
        entry = {
            "file": filepath,
            "timestamp": time.time(),
            "issues_found": len(report.issues),
            "has_syntax_error": report.has_syntax_error,
        }
        self.history.append(entry)
        self._save_history()

        return report.to_dict()

    def scan_all_files(self) -> List[Dict]:
        """Scan all Python files and return analysis reports."""
        reports = []
        for root, dirs, files in os.walk(self.base_dir):
            dirs[:] = [d for d in dirs if not d.startswith((".", "venv", "__pycache__",
                                                             "models", "node_modules",
                                                             "downloads"))]
            for fname in files:
                if fname.endswith(".py"):
                    fpath = os.path.join(root, fname)
                    report = self.generate_report(fpath)
                    reports.append(report)
        return reports

    def get_summary_report(self) -> dict:
        """Scan all files and return a summary report."""
        reports = self.scan_all_files()

        total_issues = sum(r.get("issue_count", 0) for r in reports)
        files_with_issues = sum(1 for r in reports if r.get("issue_count", 0) > 0)
        files_with_errors = sum(1 for r in reports if r.get("has_syntax_error"))
        total_files = len(reports)

        # Collect top issues
        all_issues = []
        for r in reports:
            for issue in r.get("issues", []):
                all_issues.append({
                    "file": r["filename"],
                    "type": issue["type"],
                    "severity": issue["severity"],
                    "message": issue["message"],
                    "line": issue["line"],
                    "suggestion": issue.get("suggestion", ""),
                })

        # Sort by severity
        severity_order = {"error": 0, "warning": 1, "info": 2}
        all_issues.sort(key=lambda x: severity_order.get(x["severity"], 99))

        return {
            "total_files": total_files,
            "total_issues": total_issues,
            "files_with_issues": files_with_issues,
            "files_with_errors": files_with_errors,
            "clean_files": total_files - files_with_issues,
            "top_issues": all_issues[:50],
            "severity_breakdown": {
                "errors": sum(1 for i in all_issues if i["severity"] == "error"),
                "warnings": sum(1 for i in all_issues if i["severity"] == "warning"),
                "suggestions": sum(1 for i in all_issues if i["severity"] == "info"),
            },
        }

    # ─── Safe improvement suggestions (read-only) ──────────

    def get_improvement_suggestions(self, filepath: str) -> List[Dict]:
        """
        Return actionable improvement suggestions for a file.
        These are just suggestions - no code is modified.
        The caller (user/LLM) decides whether to apply them.
        """
        report = self.analyze_code(filepath)
        suggestions = []

        for issue in report.issues:
            if issue.suggestion:
                suggestions.append({
                    "line": issue.line,
                    "type": issue.type,
                    "message": issue.message,
                    "suggestion": issue.suggestion,
                })

        return suggestions

    def get_stats(self) -> dict:
        return {
            "total_analyses": len(self.history),
            "auto_modify_enabled": False,  # Always false - safety first
            "reports_dir": self.reports_dir,
            "recent": self.history[-5:] if self.history else [],
        }


self_modifier = SelfModifier()