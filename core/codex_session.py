"""
╔══════════════════════════════════════════════════════════════╗
║          CODEX SESSION - Thread/Turn/Item Model             ║
╚══════════════════════════════════════════════════════════════╝

Clone do modelo de sessoes do OpenAI Codex:
- Thread: conversa persistente em SQLite (sobrevive a restart)
- Turn: um ciclo requisicao-agente
- Item: eventos granulares (mensagens, tools, edicoes, raciocinio)
- Fork/rollback de threads
"""

import json
import time
import uuid
import sqlite3
import os
import threading
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict
from core import config
from core.log_manager import log_manager

logger = logging.getLogger("codex_session")

local = threading.local()


@dataclass
class Item:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: str = "message"  # message | tool_call | tool_result | file_edit | reasoning | compaction
    role: str = "agent"    # user | agent | tool | system
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None
    turn_id: Optional[str] = None
    thread_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    status: str = "completed"  # pending | streaming | completed | failed


@dataclass
class Turn:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    thread_id: str = ""
    user_input: str = ""
    assistant_response: str = ""
    items: List[Item] = field(default_factory=list)
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    status: str = "active"  # active | completed | failed | rolled_back
    error: Optional[str] = None


@dataclass
class Thread:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "Nova thread"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    turns: List[Turn] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None  # for forked threads
    is_archived: bool = False


class ThreadStore:
    """SQLite-backed thread store (clone do modelo SQLite do Codex)."""

    def __init__(self, db_path: str = None) -> None:
        self.db_path = db_path or os.path.join(
            config.DATA_DIR, "codex_threads.db"
        )
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()
        self._cache: Dict[str, Thread] = {}
        self._lock = threading.Lock()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(local, "conn") or local.conn is None:
            local.conn = sqlite3.connect(self.db_path)
            local.conn.row_factory = sqlite3.Row
            local.conn.execute("PRAGMA journal_mode=WAL")
            local.conn.execute("PRAGMA synchronous=OFF")
        return local.conn

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS threads (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'Nova thread',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT DEFAULT '{}',
                parent_id TEXT,
                is_archived INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS turns (
                id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                user_input TEXT DEFAULT '',
                assistant_response TEXT DEFAULT '',
                model TEXT DEFAULT '',
                tokens_in INTEGER DEFAULT 0,
                tokens_out INTEGER DEFAULT 0,
                started_at REAL NOT NULL,
                finished_at REAL,
                status TEXT DEFAULT 'active',
                error TEXT,
                FOREIGN KEY (thread_id) REFERENCES threads(id)
            );
            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY,
                turn_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                type TEXT NOT NULL DEFAULT 'message',
                role TEXT DEFAULT 'agent',
                content TEXT DEFAULT '',
                metadata TEXT DEFAULT '{}',
                parent_id TEXT,
                created_at REAL NOT NULL,
                status TEXT DEFAULT 'completed',
                FOREIGN KEY (turn_id) REFERENCES turns(id),
                FOREIGN KEY (thread_id) REFERENCES threads(id)
            );
            CREATE INDEX IF NOT EXISTS idx_turns_thread ON turns(thread_id);
            CREATE INDEX IF NOT EXISTS idx_items_turn ON items(turn_id);
            CREATE INDEX IF NOT EXISTS idx_items_thread ON items(thread_id);
        """)
        conn.commit()

    def create_thread(self, title: str = "Nova thread", parent_id: str = None) -> Thread:
        thread = Thread(title=title, parent_id=parent_id)
        conn = self._get_conn()
        conn.execute(
            "INSERT INTO threads (id, title, created_at, updated_at, metadata, parent_id, is_archived) VALUES (?,?,?,?,?,?,?)",
            (thread.id, thread.title, thread.created_at, thread.updated_at,
             json.dumps(thread.metadata), parent_id, 0)
        )
        conn.commit()
        self._cache[thread.id] = thread
        return thread

    def get_thread(self, thread_id: str) -> Optional[Thread]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM threads WHERE id=?", (thread_id,)).fetchone()
        if not row:
            self._cache.pop(thread_id, None)
            return None
        thread = Thread(
            id=row["id"], title=row["title"],
            created_at=row["created_at"], updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"] or "{}"),
            parent_id=row["parent_id"],
            is_archived=bool(row["is_archived"]),
        )
        turns = conn.execute(
            "SELECT * FROM turns WHERE thread_id=? ORDER BY started_at ASC",
            (thread_id,)
        ).fetchall()
        for t in turns:
            turn = Turn(
                id=t["id"], thread_id=t["thread_id"],
                user_input=t["user_input"], assistant_response=t["assistant_response"],
                model=t["model"] or "",
                tokens_in=t["tokens_in"] or 0, tokens_out=t["tokens_out"] or 0,
                started_at=t["started_at"], finished_at=t["finished_at"],
                status=t["status"], error=t["error"],
            )
            items = conn.execute(
                "SELECT * FROM items WHERE turn_id=? ORDER BY created_at ASC",
                (t["id"],)
            ).fetchall()
            for it in items:
                turn.items.append(Item(
                    id=it["id"], turn_id=it["turn_id"], thread_id=it["thread_id"],
                    type=it["type"], role=it["role"], content=it["content"],
                    metadata=json.loads(it["metadata"] or "{}"),
                    parent_id=it["parent_id"], created_at=it["created_at"],
                    status=it["status"],
                ))
            thread.turns.append(turn)
        self._cache[thread_id] = thread
        return thread

    def add_turn(self, thread_id: str, turn: Turn) -> Turn:
        conn = self._get_conn()
        conn.execute(
            "INSERT INTO turns (id, thread_id, user_input, assistant_response, model, tokens_in, tokens_out, started_at, finished_at, status, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (turn.id, thread_id, turn.user_input, turn.assistant_response,
             turn.model, turn.tokens_in, turn.tokens_out,
             turn.started_at, turn.finished_at, turn.status, turn.error)
        )
        conn.execute("UPDATE threads SET updated_at=? WHERE id=?", (time.time(), thread_id))
        conn.commit()
        # Update cache
        if thread_id in self._cache:
            self._cache[thread_id].turns.append(turn)
            self._cache[thread_id].updated_at = time.time()
        return turn

    def add_item(self, turn_id: str, thread_id: str, item: Item) -> Item:
        conn = self._get_conn()
        conn.execute(
            "INSERT INTO items (id, turn_id, thread_id, type, role, content, metadata, parent_id, created_at, status) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (item.id, turn_id, thread_id, item.type, item.role, item.content,
             json.dumps(item.metadata), item.parent_id, item.created_at, item.status)
        )
        conn.commit()
        return item

    def fork_thread(self, thread_id: str, title: str = None) -> Optional[Thread]:
        """Fork a thread - cria uma copia a partir de um ponto (clone do modelo Codex)."""
        original = self.get_thread(thread_id)
        if not original:
            return None
        new_title = title or f"Fork: {original.title}"
        forked = self.create_thread(title=new_title, parent_id=thread_id)
        # Copia os turns e itens
        for turn in original.turns:
            new_turn = Turn(
                thread_id=forked.id,
                user_input=turn.user_input,
                assistant_response=turn.assistant_response,
                model=turn.model,
                tokens_in=turn.tokens_in,
                tokens_out=turn.tokens_out,
                started_at=turn.started_at,
                status=turn.status,
            )
            for item in turn.items:
                new_item = Item(
                    turn_id=new_turn.id, thread_id=forked.id,
                    type=item.type, role=item.role, content=item.content,
                    metadata=item.metadata, status=item.status,
                )
                new_turn.items.append(new_item)
            self.add_turn(forked.id, new_turn)
        return forked

    def list_threads(self, include_archived: bool = False) -> List[Dict]:
        conn = self._get_conn()
        query = "SELECT id, title, created_at, updated_at, parent_id, is_archived FROM threads"
        if not include_archived:
            query += " WHERE is_archived=0"
        query += " ORDER BY updated_at DESC LIMIT 50"
        rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]

    def archive_thread(self, thread_id: str):
        conn = self._get_conn()
        conn.execute("UPDATE threads SET is_archived=1 WHERE id=?", (thread_id,))
        conn.commit()
        if thread_id in self._cache:
            self._cache[thread_id].is_archived = True

    def delete_thread(self, thread_id: str):
        conn = self._get_conn()
        conn.execute("DELETE FROM items WHERE thread_id=?", (thread_id,))
        conn.execute("DELETE FROM turns WHERE thread_id=?", (thread_id,))
        conn.execute("DELETE FROM threads WHERE id=?", (thread_id,))
        conn.commit()
        self._cache.pop(thread_id, None)

    def get_thread_stats(self, thread_id: str) -> Dict:
        # Force fresh reload from DB for accurate counts
        self._cache.pop(thread_id, None)
        thread = self.get_thread(thread_id)
        if not thread:
            return {}
        total_tokens_in = sum(t.tokens_in for t in thread.turns)
        total_tokens_out = sum(t.tokens_out for t in thread.turns)
        total_items = sum(len(t.items) for t in thread.turns)
        return {
            "id": thread.id,
            "title": thread.title,
            "turns": len(thread.turns),
            "items": total_items,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "total_tokens": total_tokens_in + total_tokens_out,
            "created_at": thread.created_at,
            "updated_at": thread.updated_at,
        }


codex_session = ThreadStore()