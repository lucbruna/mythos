"""
╔══════════════════════════════════════════════════════════════╗
║           CACHE MANAGER - Fast Local Data Access            ║
╚══════════════════════════════════════════════════════════════╝

Sistema de cache rápido para acesso offline:
- Indexa arquivos do workspace automaticamente
- Cache de respostas frequentes
- Indexação de código por linguagem
- Histórico de comandos e resultados
- Carregamento instantâneo ao iniciar
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
import threading
from typing import Optional, Any
from collections import OrderedDict

from core import config


class LRUCache:
    """Cache LRU em memória para acesso rápido."""

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, value: Any):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            if len(self._cache) > self.max_size:
                self._cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self._cache.clear()

    def size(self) -> int:
        return len(self._cache)


class CacheManager:
    """Gerencia cache local para acesso rápido e offline."""

    def __init__(self) -> None:
        self.cache_dir = os.path.join(config.DATA_DIR, "cache")
        self.index_dir = os.path.join(config.DATA_DIR, "index")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.index_dir, exist_ok=True)

        # In-memory LRU caches
        self.response_cache = LRUCache(max_size=500)
        self.file_cache = LRUCache(max_size=200)
        self.code_index_cache = LRUCache(max_size=300)
        self.file_index_cache = LRUCache(max_size=50)

        # Persistent files
        self.response_cache_file = os.path.join(self.cache_dir, "responses.json")
        self.command_history_file = os.path.join(self.cache_dir, "commands.json")
        self.file_index_file = os.path.join(self.index_dir, "files.json")
        self.code_index_file = os.path.join(self.index_dir, "code.json")

        # Load persistent cache into memory
        self._load_persistent_cache()
        self._load_command_history()

    def _load_persistent_cache(self):
        """Carrega cache persistente em memória."""
        if os.path.exists(self.response_cache_file):
            try:
                with open(self.response_cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for key, value in data.items():
                    self.response_cache.put(key, value)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _save_persistent_cache(self):
        """Salva cache em disco."""
        try:
            with open(self.response_cache_file, 'w', encoding='utf-8') as f:
                json.dump(dict(self.response_cache._cache), f, ensure_ascii=False)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _load_command_history(self):
        """Carrega histórico de comandos."""
        self.command_history = []
        if os.path.exists(self.command_history_file):
            try:
                with open(self.command_history_file, 'r', encoding='utf-8') as f:
                    self.command_history = json.load(f)
            except Exception:
                self.command_history = []

    def _save_command_history(self):
        """Salva histórico de comandos."""
        try:
            with open(self.command_history_file, 'w', encoding='utf-8') as f:
                json.dump(self.command_history[-500:], f, ensure_ascii=False)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Response Cache ────────────────────────────────────

    def cache_response(self, query: str, response: str, metadata: dict = None):
        """Cache de respostas para queries similares."""
        key = self._make_key(query)
        entry = {
            "query": query,
            "response": response,
            "timestamp": time.time(),
            "hits": 1,
            "metadata": metadata or {}
        }
        self.response_cache.put(key, entry)
        # Periodic save
        if self.response_cache.size() % 20 == 0:
            self._save_persistent_cache()

    def get_cached_response(self, query: str) -> Optional[dict]:
        """Busca resposta em cache."""
        key = self._make_key(query)
        entry = self.response_cache.get(key)
        if entry:
            entry["hits"] = entry.get("hits", 0) + 1
            return entry
        return None

    # ─── File Indexing ─────────────────────────────────────

    def index_workspace(self) -> dict:
        """Indexa todos os arquivos do workspace para busca rápida."""
        index = {"files": {}, "by_extension": {}, "total": 0, "timestamp": time.time()}

        for root, dirs, files in os.walk(config.WORKSPACE_DIR):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    stat = os.stat(fpath)
                    ext = os.path.splitext(fname)[1].lower()
                    rel_path = os.path.relpath(fpath, config.WORKSPACE_DIR)

                    file_info = {
                        "path": rel_path,
                        "full_path": fpath,
                        "size": stat.st_size,
                        "modified": stat.st_mtime,
                        "extension": ext
                    }
                    index["files"][rel_path] = file_info
                    if ext not in index["by_extension"]:
                        index["by_extension"][ext] = []
                    index["by_extension"][ext].append(rel_path)
                    index["total"] += 1
                except Exception:
                    continue

        self.file_index_cache.put("workspace", index)
        self._save_file_index(index)
        return index

    def _save_file_index(self, index: dict):
        """Salva índice em disco."""
        try:
            with open(self.file_index_file, 'w', encoding='utf-8') as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def get_file_index(self) -> dict:
        """Retorna índice de arquivos (memória ou disco)."""
        cached = self.file_index_cache.get("workspace")
        if cached:
            return cached
        if os.path.exists(self.file_index_file):
            try:
                with open(self.file_index_file, 'r', encoding='utf-8') as f:
                    index = json.load(f)
                self.file_index_cache.put("workspace", index)
                return index
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return self.index_workspace()

    def search_files_index(self, query: str) -> list:
        """Busca rápida no índice de arquivos."""
        index = self.get_file_index()
        query_lower = query.lower()
        results = []
        for path, info in index.get("files", {}).items():
            if query_lower in path.lower():
                results.append(info)
        return results[:20]

    # ─── Code Indexing ─────────────────────────────────────

    def index_code_files(self) -> dict:
        """Indexa conteúdo de arquivos de código."""
        index = {"by_language": {}, "functions": {}, "classes": {}, "timestamp": time.time()}

        code_extensions = {'.py': 'python', '.js': 'javascript', '.ts': 'typescript',
                          '.html': 'html', '.css': 'css', '.java': 'java', '.go': 'go',
                          '.rs': 'rust', '.cpp': 'cpp', '.c': 'c'}

        for root, dirs, files in os.walk(config.WORKSPACE_DIR):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext not in code_extensions:
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                        content = f.read(50000)  # First 50KB

                    lang = code_extensions[ext]
                    if lang not in index["by_language"]:
                        index["by_language"][lang] = []

                    rel_path = os.path.relpath(fpath, config.WORKSPACE_DIR)
                    index["by_language"][lang].append(rel_path)

                    # Extract functions/classes (simple regex)
                    import re
                    if lang == 'python':
                        funcs = re.findall(r'def\s+(\w+)', content)
                        classes = re.findall(r'class\s+(\w+)', content)
                        for fn in funcs:
                            index["functions"][fn] = rel_path
                        for cl in classes:
                            index["classes"][cl] = rel_path
                except Exception:
                    continue

        self.code_index_cache.put("workspace", index)
        self._save_code_index(index)
        return index

    def _save_code_index(self, index: dict):
        try:
            with open(self.code_index_file, 'w', encoding='utf-8') as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def search_code_index(self, query: str) -> dict:
        """Busca rápida no índice de código."""
        cached = self.code_index_cache.get("workspace")
        if not cached:
            if os.path.exists(self.code_index_file):
                try:
                    with open(self.code_index_file, 'r', encoding='utf-8') as f:
                        cached = json.load(f)
                    self.code_index_cache.put("workspace", cached)
                except Exception:
                    cached = self.index_code_files()
            else:
                cached = self.index_code_files()

        results = {"functions": {}, "classes": {}, "files": []}
        query_lower = query.lower()
        for fn, path in cached.get("functions", {}).items():
            if query_lower in fn.lower():
                results["functions"][fn] = path
        for cl, path in cached.get("classes", {}).items():
            if query_lower in cl.lower():
                results["classes"][cl] = path
        for lang, files in cached.get("by_language", {}).items():
            if query_lower in lang.lower():
                results["files"].extend(files)
        return results

    # ─── Command History ───────────────────────────────────

    def log_command(self, command: str, result: dict, tool: str = "shell"):
        """Registra comando no histórico."""
        entry = {
            "command": command,
            "tool": tool,
            "success": result.get("success", False),
            "output_preview": str(result.get("output", ""))[:200],
            "error_preview": str(result.get("error", ""))[:200],
            "timestamp": time.time()
        }
        self.command_history.append(entry)
        if len(self.command_history) > 500:
            self.command_history = self.command_history[-500:]
        self._save_command_history()

    def get_command_history(self, limit: int = 20) -> list:
        """Retorna comandos recentes."""
        return self.command_history[-limit:]

    # ─── Fast Startup ──────────────────────────────────────

    def preload_all(self) -> dict:
        """Pré-carrega tudo para acesso rápido offline."""
        stats = {"files_indexed": 0, "code_indexed": 0, "cache_loaded": 0, "time_ms": 0}
        start = time.time()

        try:
            file_index = self.index_workspace()
            stats["files_indexed"] = file_index.get("total", 0)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        try:
            code_index = self.index_code_files()
            stats["code_indexed"] = sum(
                len(f) for f in code_index.get("by_language", {}).values()
            )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        self._load_persistent_cache()
        stats["cache_loaded"] = self.response_cache.size()
        stats["time_ms"] = round((time.time() - start) * 1000, 1)

        return stats

    # ─── Helpers ───────────────────────────────────────────

    def _make_key(self, text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()

    def get_full_stats(self) -> dict:
        """Retorna todas as estatísticas do cache."""
        return {
            "response_cache_size": self.response_cache.size(),
            "file_index": self.get_file_index().get("total", 0),
            "command_history": len(self.command_history),
            "cache_dir": self.cache_dir,
        }


# Singleton
cache = CacheManager()