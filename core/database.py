"""
╔══════════════════════════════════════════════════════════════╗
║             DATABASE - SQLite Persistence Layer              ║
╚══════════════════════════════════════════════════════════════╝

Sistema de persistência com SQLite:
- Conversas e mensagens
- Base de conhecimento
- Histórico de ações
- Configurações do usuário
- Cache de respostas
- Log de auditoria
- Métricas de uso
"""

import os
import json
import time
import sqlite3
import threading
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager

from core import config


class Database:
    """
    Camada de persistência SQLite thread-safe.
    
    Tabelas:
    - conversations: Sessões de conversa
    - messages: Mensagens individuais
    - knowledge: Base de conhecimento aprendido
    - actions: Histórico de ações do sistema
    - settings: Configurações chave-valor
    - cache: Cache de respostas
    - audit_log: Log de auditoria
    - metrics: Métricas de uso
    """

    def __init__(self) -> None:
        self.db_path = os.path.join(config.DATA_DIR, "fable_ai.db")
        self._local = threading.local()
        self._lock = threading.Lock()
        self._vec_loaded = False
        self._init_db()
        self._init_vector_search()

    def _get_lock(self):
        """Retorna o lock global para transações."""
        return self._lock

    def _get_conn(self) -> sqlite3.Connection:
        """Obtém conexão thread-local."""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                timeout=30
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn.execute("PRAGMA cache_size=-8000")  # 8MB cache
        return self._local.conn

    @contextmanager
    def _transaction(self):
        """Context manager para transações thread-safe."""
        conn = self._get_conn()
        with self._lock:
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _init_db(self):
        """Inicializa o banco de dados com todas as tabelas."""
        with self._transaction() as conn:
            conn.executescript("""
                -- Sessões de conversa
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    message_count INTEGER DEFAULT 0,
                    metadata TEXT DEFAULT '{}',
                    archived INTEGER DEFAULT 0
                );

                -- Mensagens
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_name TEXT DEFAULT '',
                    tool_result TEXT DEFAULT '',
                    timestamp REAL NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                );

                -- Base de conhecimento
                CREATE TABLE IF NOT EXISTS knowledge (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT DEFAULT '[]',
                    confidence REAL DEFAULT 0.5,
                    success_count INTEGER DEFAULT 0,
                    fail_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_used REAL DEFAULT 0,
                    source TEXT DEFAULT ''
                );

                -- Histórico de ações
                CREATE TABLE IF NOT EXISTS actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_type TEXT NOT NULL,
                    agent TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    result TEXT DEFAULT '{}',
                    success INTEGER DEFAULT 1,
                    duration_ms REAL DEFAULT 0,
                    timestamp REAL NOT NULL
                );

                -- Configurações chave-valor
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                -- Cache de respostas
                CREATE TABLE IF NOT EXISTS cache (
                    query_hash TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    hits INTEGER DEFAULT 1,
                    created_at REAL NOT NULL,
                    last_used REAL NOT NULL
                );

                -- Log de auditoria
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    user TEXT DEFAULT 'system',
                    action TEXT NOT NULL,
                    details TEXT DEFAULT '{}',
                    ip_address TEXT DEFAULT '',
                    timestamp REAL NOT NULL
                );

                -- Métricas de uso
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    tags TEXT DEFAULT '{}',
                    timestamp REAL NOT NULL
                );

                -- Tabela para busca vetorial (sqlite-vec)
                CREATE TABLE IF NOT EXISTS vec_embeddings (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding BLOB,
                    category TEXT DEFAULT 'general',
                    created_at REAL NOT NULL
                );

                -- Índices para performance
                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_messages_time ON messages(timestamp);
                CREATE INDEX IF NOT EXISTS idx_knowledge_cat ON knowledge(category);
                CREATE INDEX IF NOT EXISTS idx_actions_time ON actions(timestamp);
                CREATE INDEX IF NOT EXISTS idx_actions_type ON actions(action_type);
                CREATE INDEX IF NOT EXISTS idx_cache_hits ON cache(hits DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_log(timestamp);
                CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(metric_name);
                CREATE INDEX IF NOT EXISTS idx_metrics_time ON metrics(timestamp);
            """)

    # ─── Vector Search (sqlite-vec) ────────────────────────────

    def _init_vector_search(self):
        """Initialize sqlite-vec extension for vector search."""
        try:
            conn = self._get_conn()
            conn.enable_load_extension(True)
            try:
                import sqlite_vec
                sqlite_vec.load(conn)
                self._vec_loaded = True
            except Exception:
                conn.enable_load_extension(False)
                self._vec_loaded = False
        except Exception:
            self._vec_loaded = False

    def store_embedding(self, content: str, embedding: list, category: str = "general") -> bool:
        """Store a text embedding vector for semantic search."""
        import hashlib
        entry_id = hashlib.md5(content.encode()).hexdigest()[:16]
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO vec_embeddings (id, content, embedding, category, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (entry_id, content[:2000], json.dumps(embedding), category, time.time())
                )
            return True
        except Exception:
            return False

    def search_by_vector(self, query_embedding: list, limit: int = 5) -> list:
        """Search for similar content using cosine similarity on stored vectors.
        Uses sqlite-vec native operator if available, falls back to Python computation.
        """
        try:
            if self._vec_loaded:
                # Native sqlite-vec query (O(log n) with index)
                with self._transaction() as conn:
                    import json
                    vec_json = json.dumps(query_embedding)
                    rows = conn.execute(
                        "SELECT id, content, category, "
                        "vec_distance_cosine(embedding, ?) as score "
                        "FROM vec_embeddings "
                        "ORDER BY score ASC LIMIT ?",
                        (vec_json, limit)
                    ).fetchall()
                    return [{
                        "id": r["id"],
                        "content": r["content"],
                        "category": r["category"],
                        "score": round(1.0 - r["score"], 4),
                    } for r in rows if r["score"] is not None]

            # Fallback: Python-side cosine similarity
            with self._transaction() as conn:
                rows = conn.execute(
                    "SELECT id, content, category, embedding FROM vec_embeddings "
                    "ORDER BY created_at DESC LIMIT ?",
                    (limit * 20,)
                ).fetchall()

            if not rows:
                return []

            import numpy as np
            query_np = np.array(query_embedding)
            query_norm = np.linalg.norm(query_np)
            if query_norm == 0:
                return []

            scored = []
            for row in rows:
                try:
                    vec = json.loads(row["embedding"])
                    vec_np = np.array(vec)
                    vec_norm = np.linalg.norm(vec_np)
                    if vec_norm == 0:
                        continue
                    sim = float(np.dot(query_np, vec_np) / (query_norm * vec_norm))
                    scored.append((sim, dict(row)))
                except Exception:
                    continue

            scored.sort(key=lambda x: x[0], reverse=True)
            return [{"score": round(s, 4), **r} for s, r in scored[:limit]]
        except Exception:
            return []

    # ─── Conversations ──────────────────────────────────────

    def create_conversation(self, title: str = "", metadata: dict = None) -> str:
        """Cria uma nova sessão de conversa."""
        import hashlib
        conv_id = f"conv_{hashlib.md5(f'{time.time()}{title}'.encode()).hexdigest()[:12]}"
        now = time.time()

        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at, metadata) VALUES (?, ?, ?, ?, ?)",
                (conv_id, title, now, now, json.dumps(metadata or {}))
            )
        return conv_id

    def add_message(self, conversation_id: str, role: str, content: str,
                    tool_name: str = "", tool_result: str = "",
                    metadata: dict = None) -> int:
        """Adiciona uma mensagem a uma conversa."""
        now = time.time()
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, tool_name, tool_result, timestamp, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, role, content, tool_name, tool_result, now,
                 json.dumps(metadata or {}))
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ?, message_count = message_count + 1 WHERE id = ?",
                (now, conversation_id)
            )
            return cursor.lastrowid

    def get_conversation_messages(self, conversation_id: str, limit: int = 100) -> list:
        """Retorna mensagens de uma conversa."""
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY timestamp DESC LIMIT ?",
                (conversation_id, limit)
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def get_conversations(self, limit: int = 20, archived: bool = False) -> list:
        """Lista conversas."""
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE archived = ? ORDER BY updated_at DESC LIMIT ?",
                (1 if archived else 0, limit)
            ).fetchall()
        return [dict(row) for row in rows]

    def archive_conversation(self, conversation_id: str):
        """Arquiva uma conversa."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE conversations SET archived = 1 WHERE id = ?",
                (conversation_id,)
            )

    def delete_conversation(self, conversation_id: str):
        """Deleta uma conversa e suas mensagens."""
        with self._transaction() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    # ─── Knowledge ──────────────────────────────────────────

    def add_knowledge(self, entry_id: str, category: str, title: str,
                      content: str, tags: list = None, confidence: float = 0.5,
                      source: str = "") -> bool:
        """Adiciona uma entrada de conhecimento."""
        now = time.time()
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO knowledge "
                    "(id, category, title, content, tags, confidence, created_at, last_used, source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (entry_id, category, title, content[:5000],
                     json.dumps(tags or []), confidence, now, now, source)
                )
            return True
        except Exception:
            return False

    def search_knowledge(self, query: str, category: str = None,
                         limit: int = 10) -> list:
        """Busca conhecimento por texto."""
        query_lower = f"%{query.lower()}%"
        with self._transaction() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM knowledge WHERE category = ? AND "
                    "(LOWER(title) LIKE ? OR LOWER(content) LIKE ?) "
                    "ORDER BY confidence DESC, last_used DESC LIMIT ?",
                    (category, query_lower, query_lower, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM knowledge WHERE "
                    "(LOWER(title) LIKE ? OR LOWER(content) LIKE ?) "
                    "ORDER BY confidence DESC, last_used DESC LIMIT ?",
                    (query_lower, query_lower, limit)
                ).fetchall()
        return [dict(row) for row in rows]

    def update_knowledge_usage(self, entry_id: str):
        """Atualiza estatísticas de uso de uma entrada."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE knowledge SET last_used = ?, success_count = success_count + 1 WHERE id = ?",
                (time.time(), entry_id)
            )

    def get_knowledge_stats(self) -> dict:
        """Retorna estatísticas da base de conhecimento."""
        with self._transaction() as conn:
            total = conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
            categories = conn.execute(
                "SELECT category, COUNT(*) as cnt FROM knowledge GROUP BY category"
            ).fetchall()
            avg_conf = conn.execute(
                "SELECT AVG(confidence) FROM knowledge"
            ).fetchone()[0] or 0
        return {
            "total": total,
            "categories": {row["category"]: row["cnt"] for row in categories},
            "avg_confidence": round(avg_conf, 3),
        }

    # ─── Actions ────────────────────────────────────────────

    def log_action(self, action_type: str, agent: str = "",
                   description: str = "", result: dict = None,
                   success: bool = True, duration_ms: float = 0):
        """Registra uma ação no histórico."""
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO actions (action_type, agent, description, result, success, duration_ms, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (action_type, agent, description,
                 json.dumps(result or {}), 1 if success else 0,
                 duration_ms, time.time())
            )

    def get_recent_actions(self, limit: int = 50, action_type: str = None) -> list:
        """Retorna ações recentes."""
        with self._transaction() as conn:
            if action_type:
                rows = conn.execute(
                    "SELECT * FROM actions WHERE action_type = ? ORDER BY timestamp DESC LIMIT ?",
                    (action_type, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM actions ORDER BY timestamp DESC LIMIT ?",
                    (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    # ─── Settings ───────────────────────────────────────────

    def set_setting(self, key: str, value: Any):
        """Define uma configuração."""
        with self._transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value), time.time())
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Obtém uma configuração."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        if row:
            try:
                return json.loads(row["value"])
            except (json.JSONDecodeError, TypeError):
                return row["value"]
        return default

    def get_all_settings(self) -> dict:
        """Retorna todas as configurações."""
        with self._transaction() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        settings = {}
        for row in rows:
            try:
                settings[row["key"]] = json.loads(row["value"])
            except (json.JSONDecodeError, TypeError):
                settings[row["key"]] = row["value"]
        return settings

    # ─── Cache ──────────────────────────────────────────────

    def cache_set(self, query: str, response: str, metadata: dict = None):
        """Armazena uma resposta em cache."""
        import hashlib
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
        now = time.time()
        with self._transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache "
                "(query_hash, query, response, metadata, hits, created_at, last_used) "
                "VALUES (?, ?, ?, ?, 1, ?, ?)",
                (query_hash, query[:500], response[:10000],
                 json.dumps(metadata or {}), now, now)
            )

    def cache_get(self, query: str) -> Optional[dict]:
        """Busca uma resposta em cache."""
        import hashlib
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM cache WHERE query_hash = ?", (query_hash,)
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE cache SET hits = hits + 1, last_used = ? WHERE query_hash = ?",
                    (time.time(), query_hash)
                )
                return dict(row)
        return None

    def cache_cleanup(self, max_age_days: int = 30):
        """Remove entradas de cache antigas."""
        cutoff = time.time() - (max_age_days * 86400)
        with self._transaction() as conn:
            conn.execute("DELETE FROM cache WHERE last_used < ?", (cutoff,))

    # ─── Audit Log ──────────────────────────────────────────

    def audit(self, event_type: str, action: str, user: str = "system",
              details: dict = None, ip_address: str = ""):
        """Registra evento de auditoria."""
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO audit_log (event_type, user, action, details, ip_address, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event_type, user, action, json.dumps(details or {}),
                 ip_address, time.time())
            )

    def get_audit_log(self, limit: int = 100, event_type: str = None) -> list:
        """Retorna log de auditoria."""
        with self._transaction() as conn:
            if event_type:
                rows = conn.execute(
                    "SELECT * FROM audit_log WHERE event_type = ? ORDER BY timestamp DESC LIMIT ?",
                    (event_type, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?",
                    (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    # ─── Metrics ────────────────────────────────────────────

    def record_metric(self, name: str, value: float, tags: dict = None):
        """Registra uma métrica."""
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO metrics (metric_name, metric_value, tags, timestamp) VALUES (?, ?, ?, ?)",
                (name, value, json.dumps(tags or {}), time.time())
            )

    def get_metrics(self, name: str, hours: int = 24) -> list:
        """Retorna métricas de um período."""
        cutoff = time.time() - (hours * 3600)
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE metric_name = ? AND timestamp > ? ORDER BY timestamp",
                (name, cutoff)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_metric_summary(self, hours: int = 24) -> dict:
        """Retorna resumo de métricas."""
        cutoff = time.time() - (hours * 3600)
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT metric_name, AVG(metric_value) as avg_val, "
                "MIN(metric_value) as min_val, MAX(metric_value) as max_val, "
                "COUNT(*) as count FROM metrics WHERE timestamp > ? "
                "GROUP BY metric_name",
                (cutoff,)
            ).fetchall()
        return {
            row["metric_name"]: {
                "avg": round(row["avg_val"], 3),
                "min": row["min_val"],
                "max": row["max_val"],
                "count": row["count"],
            }
            for row in rows
        }

    # ─── Stats ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Retorna estatísticas gerais do banco."""
        with self._transaction() as conn:
            conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            knowledge_count = conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
            action_count = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
            cache_count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            audit_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
            metric_count = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]

        db_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0

        return {
            "db_path": self.db_path,
            "db_size_mb": round(db_size / (1024 * 1024), 2),
            "conversations": conv_count,
            "messages": msg_count,
            "knowledge": knowledge_count,
            "actions": action_count,
            "cache_entries": cache_count,
            "audit_entries": audit_count,
            "metrics": metric_count,
        }

    def vacuum(self):
        """Otimiza o banco de dados."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("VACUUM")

    def close(self):
        """Fecha todas as conexões."""
        with self._lock:
            if hasattr(self._local, 'conn') and self._local.conn:
                self._local.conn.close()
                self._local.conn = None


# Singleton
db = Database()