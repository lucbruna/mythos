"""
╔══════════════════════════════════════════════════════════════╗
║          AUTO EVOLUTION - Self-Modification Engine            ║
║          Permite que a IA analise e melhore seu próprio       ║
║          código fonte automaticamente.                        ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import ast
import time
import json
import shutil
import logging
import threading
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path

from core import config

_logger = logging.getLogger(__name__)


@dataclass
class EvolutionLog:
    timestamp: float = 0.0
    file: str = ""
    change_type: str = ""  # improve | fix | refactor | new_feature
    description: str = ""
    success: bool = False
    diff_preview: str = ""


class AutoEvolution:
    """
    Sistema de auto-evolução que permite ao MYTHOS AI:
    1. Analisar seu próprio código fonte
    2. Identificar oportunidades de melhoria
    3. Modificar arquivos para se auto-aperfeiçoar
    4. Rastrear o histórico de evoluções
    """

    def __init__(self) -> None:
        self.base_dir = config.BASE_DIR
        self.evolution_log: List[EvolutionLog] = []
        self._lock = threading.Lock()
        self.enabled = True
        self._load_history()
        self._ensure_backup()

    def _ensure_backup(self):
        backup_dir = os.path.join(config.DATA_DIR, "evolution_backups")
        os.makedirs(backup_dir, exist_ok=True)
        if not os.listdir(backup_dir):
            self._backup_current_state("initial")

    def _backup_current_state(self, label: str = "") -> str:
        """Create a backup of all core Python files before modifying."""
        backup_dir = os.path.join(
            config.DATA_DIR, "evolution_backups",
            f"backup_{int(time.time())}_{label}"
        )
        os.makedirs(backup_dir, exist_ok=True)

        exclude_dirs = {".", "venv", "__pycache__", "models", "node_modules",
                        "downloads", ".git", "evolution_backups", "backups"}
        for root, dirs, files in os.walk(self.base_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
            for fname in files:
                if fname.endswith(".py"):
                    src = os.path.join(root, fname)
                    rel = os.path.relpath(src, self.base_dir)
                    dst = os.path.join(backup_dir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)

        return backup_dir

    def _load_history(self):
        path = os.path.join(config.DATA_DIR, "evolution_history.json")
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                for item in data[-100:]:
                    self.evolution_log.append(EvolutionLog(**item))
            except Exception as e:
                _logger.error("Erro ao carregar historico: %s", e)

    def _save_history(self):
        path = os.path.join(config.DATA_DIR, "evolution_history.json")
        try:
            with open(path, "w") as f:
                json.dump(
                    [{"timestamp": e.timestamp, "file": e.file,
                      "change_type": e.change_type, "description": e.description,
                      "success": e.success, "diff_preview": e.diff_preview[:200]}
                     for e in self.evolution_log[-200:]],
                    f, indent=2
                )
        except Exception as e:
            _logger.error("Erro ao salvar historico: %s", e)

    def analyze_self(self) -> List[Dict]:
        """Analyze own source code and return improvement suggestions."""
        suggestions = []

        exclude_dirs = {".", "venv", "__pycache__", "models", "node_modules",
                        "downloads", ".git", "evolution_backups", "backups"}
        for root, dirs, files in os.walk(self.base_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()

                    tree = ast.parse(content)
                    issues = self._analyze_ast(tree, fpath, content)
                    suggestions.extend(issues)
                except SyntaxError:
                    suggestions.append({
                        "file": fpath,
                        "line": 0,
                        "type": "syntax_error",
                        "severity": "error",
                        "description": f"Erro de sintaxe em {fname}"
                    })
                except Exception as e:
                    _logger.error("Erro ao analisar %s: %s", fpath, e)

        return suggestions

    def _analyze_ast(self, tree: ast.AST, filepath: str, content: str) -> List[Dict]:
        """Analyze AST for code improvements."""
        issues = []
        filename = os.path.basename(filepath)

        has_fixme = "FIXME" in content or "TODO" in content
        if has_fixme:
            issues.append({
                "file": filepath,
                "line": 0,
                "type": "todo",
                "severity": "info",
                "description": f"{filename} contem TODOs/FIXMEs pendentes"
            })

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                func_lines = len([n for n in ast.walk(node)]) // 5
                if func_lines > 30:
                    issues.append({
                        "file": filepath,
                        "line": node.lineno,
                        "type": "complexity",
                        "severity": "warning",
                        "description": f"Funcao '{node.name}' muito longa ({func_lines} nodes)"
                    })

            elif isinstance(node, ast.Try):
                for handler in node.handlers:
                    if handler.type is None:
                        issues.append({
                            "file": filepath,
                            "line": handler.lineno,
                            "type": "bare_except",
                            "severity": "warning",
                            "description": f"Uso de except: sem tipo em {filename}:{handler.lineno}"
                        })

        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("# TODO") or stripped.startswith("# FIXME"):
                issues.append({
                    "file": filepath,
                    "line": i,
                    "type": "todo_comment",
                    "severity": "info",
                    "description": f"Pendente: {stripped}"
                })

        return issues

    def apply_improvement(self, filepath: str, old_code: str, new_code: str,
                          description: str = "") -> Dict:
        """Apply a code improvement with automatic backup."""
        with self._lock:
            result = {"success": False, "error": "", "backup": ""}

            if not os.path.exists(filepath):
                result["error"] = f"Arquivo nao encontrado: {filepath}"
                return result

            # Create backup before modifying
            backup_path = os.path.join(
                config.DATA_DIR, "evolution_backups",
                f"{os.path.basename(filepath)}.{int(time.time())}.bak"
            )
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            shutil.copy2(filepath, backup_path)
            result["backup"] = backup_path

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    current = f.read()

                if old_code not in current:
                    result["error"] = "Codigo antigo nao encontrado no arquivo"
                    return result

                new_content = current.replace(old_code, new_code, 1)
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(new_content)

                log = EvolutionLog(
                    timestamp=time.time(),
                    file=filepath,
                    change_type="improvement",
                    description=description or f"Auto-evolucao em {os.path.basename(filepath)}",
                    success=True,
                    diff_preview=old_code[:100] + " -> " + new_code[:100],
                )
                self.evolution_log.append(log)
                self._save_history()

                result["success"] = True
                result["message"] = f"Melhoria aplicada em {filepath}"
                return result

            except Exception as e:
                result["error"] = str(e)
                # Restore from backup on failure
                try:
                    shutil.copy2(backup_path, filepath)
                    result["restored"] = True
                except Exception as restore_e:
                    _logger.error("Erro ao restaurar backup %s: %s", backup_path, restore_e)
                return result

    def apply_improvements_batch(self, improvements: List[Dict]) -> List[Dict]:
        """Apply multiple improvements sequentially."""
        results = []
        for imp in improvements:
            res = self.apply_improvement(
                imp.get("file", ""),
                imp.get("old_code", ""),
                imp.get("new_code", ""),
                imp.get("description", ""),
            )
            results.append(res)
            if not res["success"] and imp.get("critical", False):
                break
        return results

    def auto_fix_issues(self) -> Dict:
        """Automatically fix common issues in own code."""
        fixes_applied = 0
        issues_found = 0

        exclude_dirs = {".", "venv", "__pycache__", "models", "node_modules",
                        "downloads", ".git", "evolution_backups", "backups"}
        for root, dirs, files in os.walk(self.base_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()

                    new_content = content
                    # Fix bare except: -> except Exception:
                    if "except:\n" in new_content or "except :\n" in new_content:
                        new_content = new_content.replace("except:\n", "except Exception:\n")
                        new_content = new_content.replace("except :\n", "except Exception:\n")

                    # Add encoding to files that read/write files
                    if ("open(" in new_content and "encoding=" not in new_content
                            and "with open" in new_content):
                        pass  # Complex fix, skip auto

                    if new_content != content:
                        bak = fpath + f".{int(time.time())}.autofix.bak"
                        shutil.copy2(fpath, bak)
                        with open(fpath, "w", encoding="utf-8") as f:
                            f.write(new_content)
                        fixes_applied += 1

                        self.evolution_log.append(EvolutionLog(
                            timestamp=time.time(),
                            file=fpath,
                            change_type="auto_fix",
                            description=f"Auto-fix: bare except corrigido em {fname}",
                            success=True,
                            diff_preview="except: -> except Exception:",
                        ))

                except Exception as e:
                    _logger.error("Erro ao processar %s: %s", fpath, e)

        self._save_history()
        return {
            "fixes_applied": fixes_applied,
            "files_scanned": 1,
            "message": f"Aplicadas {fixes_applied} correcoes automaticas"
        }

    def get_evolution_history(self, limit: int = 20) -> List[Dict]:
        return [
            {"timestamp": e.timestamp, "file": e.file,
             "change_type": e.change_type, "description": e.description,
             "success": e.success}
            for e in self.evolution_log[-limit:]
        ]

    def get_stats(self) -> Dict:
        return {
            "total_evolutions": len(self.evolution_log),
            "successful": sum(1 for e in self.evolution_log if e.success),
            "enabled": self.enabled,
            "recent_changes": [
                {"file": e.file, "change_type": e.change_type,
                 "description": e.description, "success": e.success}
                for e in self.evolution_log[-5:]
            ],
            "backup_dir": os.path.join(config.DATA_DIR, "evolution_backups"),
        }


auto_evolution = AutoEvolution()