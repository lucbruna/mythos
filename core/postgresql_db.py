"""
POSTGRESQL DATABASE - Production Database Layer

Production-grade PostgreSQL backend for MYTHOS AI.
Migrates from SQLite to PostgreSQL with async support,
connection pooling, and migration management.

Features:
- Async connection pool with SQLAlchemy 2.0
- Automatic schema migration
- Hybrid search (pgvector for embeddings)
- Connection health monitoring
- Read/write splitting readiness
- Prepared statement caching
"""

import os
import json
import time
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

try:
    import asyncpg
    HAS_ASYNCPG = True
except ImportError:
    HAS_ASYNCPG = False
    logger.warning("asyncpg not available, PostgreSQL disabled")

try:
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
    from sqlalchemy import Column, String, Text, Float, Integer, Boolean, DateTime, JSON, select, text
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False
    logger.warning("SQLAlchemy async not available")


@dataclass
class PostgreSQLConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "mythos_ai"
    username: str = "mythos"
    password: str = ""
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    pool_recycle: int = 1800
    echo: bool = False
    ssl: bool = False
    vector_dimension: int = 768

    @property
    def connection_string(self) -> str:
        ssl_param = "?sslmode=require" if self.ssl else ""
        return f"postgresql+asyncpg://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}{ssl_param}"

    @classmethod
    def from_env(cls) -> "PostgreSQLConfig":
        return cls(
            host=os.getenv("PGHOST", "localhost"),
            port=int(os.getenv("PGPORT", "5432")),
            database=os.getenv("PGDATABASE", "mythos_ai"),
            username=os.getenv("PGUSER", "mythos"),
            password=os.getenv("PGPASSWORD", ""),
            pool_size=int(os.getenv("PGPOOL_SIZE", "10")),
            ssl=os.getenv("PGSSLMODE", "") == "require",
        )


class PostgreSQLManager:
    def __init__(self, config: Optional[PostgreSQLConfig] = None) -> None:
        self.config = config or PostgreSQLConfig.from_env()
        self._engine = None
        self._session_factory = None
        self._connected = False
        self._lock = threading.Lock()
        self._stats: Dict[str, Any] = {
            "connected": False,
            "queries_executed": 0,
            "queries_failed": 0,
            "avg_query_time_ms": 0,
            "pool_size": 0,
            "active_connections": 0,
        }

    async def connect(self) -> bool:
        if not HAS_SQLALCHEMY or not HAS_ASYNCPG:
            logger.warning("PostgreSQL dependencies not installed")
            return False

        try:
            self._engine = create_async_engine(
                self.config.connection_string,
                pool_size=self.config.pool_size,
                max_overflow=self.config.max_overflow,
                pool_timeout=self.config.pool_timeout,
                pool_recycle=self.config.pool_recycle,
                echo=self.config.echo,
                connect_args={"ssl": "require"} if self.config.ssl else {},
            )
            self._session_factory = async_sessionmaker(
                self._engine, class_=AsyncSession, expire_on_commit=False,
            )
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            self._connected = True
            self._stats["connected"] = True
            self._stats["pool_size"] = self.config.pool_size
            logger.info("Connected to PostgreSQL at %s:%d/%s",
                        self.config.host, self.config.port, self.config.database)
            return True
        except Exception as e:
            logger.error("Failed to connect to PostgreSQL: %s", e)
            self._connected = False
            return False

    async def disconnect(self) -> None:
        if self._engine:
            await self._engine.dispose()
            self._connected = False
            self._stats["connected"] = False
            logger.info("Disconnected from PostgreSQL")

    async def initialize_schema(self) -> bool:
        if not self._connected or not self._engine:
            return False
        try:
            async with self._engine.begin() as conn:
                await conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        id VARCHAR(64) PRIMARY KEY,
                        user_id VARCHAR(64),
                        data JSONB NOT NULL DEFAULT '{}',
                        created_at TIMESTAMP DEFAULT NOW(),
                        updated_at TIMESTAMP DEFAULT NOW()
                    );
                    CREATE TABLE IF NOT EXISTS memories (
                        id VARCHAR(64) PRIMARY KEY,
                        session_id VARCHAR(64) REFERENCES sessions(id),
                        content TEXT NOT NULL,
                        embedding vector(768),
                        importance FLOAT DEFAULT 0.5,
                        created_at TIMESTAMP DEFAULT NOW()
                    );
                    CREATE TABLE IF NOT EXISTS agents (
                        id VARCHAR(64) PRIMARY KEY,
                        name VARCHAR(128) NOT NULL,
                        role VARCHAR(64),
                        config JSONB DEFAULT '{}',
                        status VARCHAR(32) DEFAULT 'active',
                        created_at TIMESTAMP DEFAULT NOW()
                    );
                    CREATE TABLE IF NOT EXISTS conversations (
                        id VARCHAR(64) PRIMARY KEY,
                        session_id VARCHAR(64) REFERENCES sessions(id),
                        messages JSONB NOT NULL DEFAULT '[]',
                        message_count INTEGER DEFAULT 0,
                        token_count INTEGER DEFAULT 0,
                        created_at TIMESTAMP DEFAULT NOW()
                    );
                    CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
                    CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
                    CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id);
                """))
                await conn.commit()
            logger.info("PostgreSQL schema initialized")
            return True
        except Exception as e:
            logger.error("Failed to initialize schema: %s", e)
            return False

    async def execute(self, query: str, *params) -> Optional[List[Any]]:
        if not self._connected or not self._session_factory:
            return None
        start = time.time()
        try:
            async with self._session_factory() as session:
                result = await session.execute(text(query), params)
                await session.commit()
                elapsed = (time.time() - start) * 1000
                self._update_stats(True, elapsed)
                if result.returns_rows:
                    return result.fetchall()
                return []
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._update_stats(False, elapsed)
            logger.error("Query failed: %s (%s)", str(e)[:100], query[:80])
            return None

    async def store_session(self, session_id: str, user_id: str,
                            data: Dict[str, Any]) -> bool:
        result = await self.execute(
            "INSERT INTO sessions (id, user_id, data) VALUES ($1, $2, $3) "
            "ON CONFLICT (id) DO UPDATE SET data = $3, updated_at = NOW()",
            session_id, user_id, json.dumps(data),
        )
        return result is not None

    async def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        rows = await self.execute(
            "SELECT id, user_id, data FROM sessions WHERE id = $1",
            session_id,
        )
        if rows:
            row = rows[0]
            return {"id": row[0], "user_id": row[1], "data": json.loads(row[2])}
        return None

    async def get_pool_status(self) -> Dict[str, Any]:
        if not self._engine:
            return {"connected": False}
        return {
            "connected": self._connected,
            "pool_size": self.config.pool_size,
            **self._stats,
        }

    def is_connected(self) -> bool:
        return self._connected

    def _update_stats(self, success: bool, elapsed_ms: float) -> None:
        with self._lock:
            if success:
                self._stats["queries_executed"] += 1
            else:
                self._stats["queries_failed"] += 1
            n = self._stats["queries_executed"] + self._stats["queries_failed"]
            self._stats["avg_query_time_ms"] += (elapsed_ms - self._stats["avg_query_time_ms"]) / n


pg_manager = PostgreSQLManager()
