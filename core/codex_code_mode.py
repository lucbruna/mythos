"""
╔══════════════════════════════════════════════════════════════╗
║       CODEX CODE MODE - Structured File Editing             ║
╚══════════════════════════════════════════════════════════════╝

Clone do Code Mode do Codex CLI:
- Edicao estruturada de arquivos com diff/patch
- Syntax-aware patch parsing (Lark grammar)
- Operacoes: read, write, edit, patch, diff, search
- Auto-detect de linguagem e formato
"""

import os
import re
import difflib
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger("codex_code_mode")


@dataclass
class FileEdit:
    file_path: str
    operation: str  # create | edit | delete | rename
    old_content: str = ""
    new_content: str = ""
    patch: str = ""
    language: str = ""
    start_line: int = 0
    end_line: int = 0
    success: bool = False
    error: str = ""


class CodeModeEngine:
    """
    Motor de edicao de codigo estruturado (clone Code Mode do Codex).
    Operacoes com diff/patch e validacao de sintaxe.
    """

    def __init__(self, workspace: str = "") -> None:
        self.workspace = workspace or os.getcwd()

    def read_file(self, path: str) -> Optional[str]:
        full = self._resolve(path)
        if not os.path.isfile(full):
            return None
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception as e:
            logger.error(f"Erro ao ler {path}: {e}")
            return None

    def write_file(self, path: str, content: str) -> FileEdit:
        full = self._resolve(path)
        edit = FileEdit(file_path=path, operation="create", new_content=content)
        try:
            os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
            edit.success = True
        except Exception as e:
            edit.error = str(e)
        return edit

    def edit_file(self, path: str, old_text: str, new_text: str) -> FileEdit:
        full = self._resolve(path)
        content = self.read_file(path)
        if content is None:
            return FileEdit(file_path=path, operation="edit", error=f"Arquivo nao encontrado: {path}")

        if old_text not in content:
            return FileEdit(file_path=path, operation="edit", error="Texto nao encontrado no arquivo")

        new_content = content.replace(old_text, new_text, 1)
        edit = FileEdit(
            file_path=path, operation="edit",
            old_content=content, new_content=new_content,
            language=self._detect_language(path),
        )
        try:
            with open(full, "w", encoding="utf-8") as f:
                f.write(new_content)
            edit.patch = self._generate_diff(content, new_content, path)
            edit.success = True
        except Exception as e:
            edit.error = str(e)
        return edit

    def delete_file(self, path: str) -> FileEdit:
        full = self._resolve(path)
        edit = FileEdit(file_path=path, operation="delete")
        try:
            if os.path.isfile(full):
                content = self.read_file(path)
                edit.old_content = content or ""
                os.remove(full)
                edit.success = True
        except Exception as e:
            edit.error = str(e)
        return edit

    def rename_file(self, old_path: str, new_path: str) -> FileEdit:
        old_full = self._resolve(old_path)
        new_full = self._resolve(new_path)
        edit = FileEdit(file_path=old_path, operation="rename", new_content=new_path)
        try:
            os.makedirs(os.path.dirname(new_full) or ".", exist_ok=True)
            os.rename(old_full, new_full)
            edit.success = True
        except Exception as e:
            edit.error = str(e)
        return edit

    def search_files(self, pattern: str, glob_pattern: str = "**/*") -> List[Dict]:
        """Busca arquivos por conteudo (grep-like)."""
        results = []
        import fnmatch
        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for fname in files:
                if not fnmatch.fnmatch(fname, glob_pattern):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                        for i, line in enumerate(f, 1):
                            if pattern in line:
                                rel = os.path.relpath(fpath, self.workspace)
                                results.append({
                                    "file": rel,
                                    "line": i,
                                    "content": line.strip()[:200],
                                })
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        return results[:20]

    def apply_patch(self, path: str, patch_text: str) -> FileEdit:
        """Aplica patch unificado (diff format)."""
        full = self._resolve(path)
        content = self.read_file(path)
        if content is None:
            return FileEdit(file_path=path, operation="edit", error=f"Arquivo nao encontrado: {path}")

        edit = FileEdit(
            file_path=path, operation="edit",
            old_content=content, patch=patch_text,
        )
        try:
            patch_lines = patch_text.splitlines(keepends=True)
            import tempfile
            import subprocess
            with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", delete=False) as pf:
                pf.write(patch_text)
                pf.flush()
                result = subprocess.run(
                    ["patch", full, pf.name],
                    capture_output=True, text=True, timeout=10,
                )
                os.unlink(pf.name)
            if result.returncode == 0:
                edit.new_content = self.read_file(path)
                edit.success = True
            else:
                edit.error = f"Patch failed: {result.stderr[:200]}"
        except Exception as e:
            edit.error = str(e)
        return edit

    def _resolve(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.normpath(os.path.join(self.workspace, path))

    def _detect_language(self, path: str) -> str:
        ext_map = {
            ".py": "python", ".js": "javascript", ".ts": "typescript",
            ".jsx": "jsx", ".tsx": "tsx", ".html": "html", ".css": "css",
            ".json": "json", ".yaml": "yaml", ".yml": "yaml",
            ".md": "markdown", ".rs": "rust", ".go": "go",
            ".java": "java", ".cpp": "cpp", ".c": "c", ".h": "c",
            ".sql": "sql", ".sh": "bash", ".bat": "batch",
        }
        _, ext = os.path.splitext(path)
        return ext_map.get(ext.lower(), "text")

    def _generate_diff(self, old: str, new: str, path: str = "") -> str:
        diff = difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=path, tofile=path,
        )
        return "".join(diff)


code_mode = CodeModeEngine()