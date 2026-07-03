"""
╔══════════════════════════════════════════════════════════════╗
║     AGENT OBSERVABILITY - Tracing & Monitoring Engine        ║
╚══════════════════════════════════════════════════════════════╝

Inspirado em LangSmith, Braintrust e Anthropic evaluation systems.
Rastreia cada ação do agente com tracing baseado em spans,
mede latência, uso de tokens, custos, exporta para OpenTelemetry,
gera dados para dashboard e detecta anomalias.
"""

import os
import re
import json
import time
import uuid
import math
import sqlite3
import logging
import threading
import statistics
from typing import Optional, Dict, Any, List, Tuple, Set
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from datetime import datetime, timedelta
from contextlib import contextmanager

from core import config_v4 as config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════

@dataclass
class TraceSpan:
    id: str = ""
    parent_id: Optional[str] = None
    name: str = ""
    type: str = "generic"  # llm | tool | agent | delegation | function
    start_time: float = 0.0
    end_time: float = 0.0
    duration_ms: float = 0.0
    status: str = "pending"  # pending | success | error | cancelled
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    children: List['TraceSpan'] = field(default_factory=list)

    def close(self, status: str = "success", metadata: Dict = None, error: str = ""):
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        self.status = status
        self.error = error
        if metadata:
            self.metadata.update(metadata)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "name": self.name,
            "type": self.type,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "error": self.error,
            "metadata": {k: v for k, v in self.metadata.items()
                         if not k.startswith("_")},
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class AgentTrace:
    trace_id: str = ""
    root_span_id: str = ""
    session_id: str = ""
    agent_name: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    total_duration_ms: float = 0.0
    spans: List[TraceSpan] = field(default_factory=list)
    status: str = "pending"
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_span(self, span: TraceSpan):
        self.spans.append(span)

    def to_dict(self) -> Dict:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "status": self.status,
            "score": self.score,
            "span_count": len(self.spans),
            "metadata": self.metadata,
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass
class LLMCallRecord:
    id: str = ""
    trace_id: str = ""
    span_id: str = ""
    model: str = ""
    backend: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cost: float = 0.0
    timestamp: float = 0.0
    success: bool = True
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    id: str = ""
    trace_id: str = ""
    span_id: str = ""
    tool_name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    result: str = ""
    latency_ms: float = 0.0
    timestamp: float = 0.0
    success: bool = True
    error: str = ""


@dataclass
class AgentActionRecord:
    id: str = ""
    trace_id: str = ""
    span_id: str = ""
    agent_name: str = ""
    action: str = ""
    result: str = ""
    latency_ms: float = 0.0
    timestamp: float = 0.0
    success: bool = True
    error: str = ""


# ═══════════════════════════════════════════════════════════════
# PRICING TABLE (USD per 1K tokens)
# ═══════════════════════════════════════════════════════════════

MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    # (input_per_1k, output_per_1k)
    "gpt-4o": (0.0025, 0.0100),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-3.5-turbo": (0.0010, 0.0020),
    "claude-3-opus": (0.015, 0.075),
    "claude-3-sonnet": (0.003, 0.015),
    "claude-3-haiku": (0.00025, 0.00125),
    "claude-3-5-sonnet": (0.003, 0.015),
    "llama-3-8b": (0.0005, 0.0005),
    "llama-3-70b": (0.0015, 0.0015),
    "llama-3.1-8b": (0.0005, 0.0005),
    "llama-3.1-70b": (0.0015, 0.0015),
    "mixtral-8x7b": (0.0006, 0.0006),
    "phi-4": (0.0003, 0.0003),
    "qwen-1.7b": (0.00015, 0.00015),
    "qwen-0.6b": (0.00008, 0.00008),
    "gemini-1.5-pro": (0.0035, 0.0105),
    "gemini-1.5-flash": (0.00035, 0.00105),
    "deepseek-v3": (0.0005, 0.0020),
    "mistral-large": (0.004, 0.012),
    "local": (0.0, 0.0),
}

DEFAULT_INPUT_PRICE = 0.001
DEFAULT_OUTPUT_PRICE = 0.002

# ═══════════════════════════════════════════════════════════════
# QUALITY SCORING
# ═══════════════════════════════════════════════════════════════

QUALITY_KEYWORDS: Dict[str, float] = {
    "positive": 0.15,
    "excelente": 0.15, "ótimo": 0.15, "bom": 0.10,
    "correto": 0.12, "preciso": 0.12, "claro": 0.10,
    "útil": 0.10, "ajudou": 0.10, "resolveu": 0.12,
    "obrigado": 0.08, "perfeito": 0.15, "maravilhoso": 0.15,
}

NEGATIVE_KEYWORDS: Dict[str, float] = {
    "negative": -0.15,
    "errado": -0.12, "incorreto": -0.12, "ruim": -0.10,
    "péssimo": -0.15, "horrível": -0.15, "não ajuda": -0.12,
    "não funciona": -0.12, "incompleto": -0.08, "confuso": -0.08,
}

# ═══════════════════════════════════════════════════════════════
# OBSERVABILITY ENGINE
# ═══════════════════════════════════════════════════════════════

class ObservabilityEngine:
    """Motor central de observabilidade com tracing span-based.

    Singleton thread-safe que coleta, armazena e exporta métricas
    de todas as operações dos agentes: chamadas LLM, ferramentas,
    delegações, e ações arbitrárias.
    """

    _instance: Optional['ObservabilityEngine'] = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self._lock = threading.Lock()
        self._traces: Dict[str, AgentTrace] = {}
        self._active_spans: Dict[str, TraceSpan] = {}
        self._llm_records: List[LLMCallRecord] = []
        self._tool_records: List[ToolCallRecord] = []
        self._action_records: List[AgentActionRecord] = []
        self._sessions: Dict[str, Dict] = {}

        self._event_listeners: Dict[str, List[callable]] = defaultdict(list)
        self._socketio = None
        self._alerts: List[Dict] = []

        self._db_path = os.path.join(config.DATA_DIR, "observability.db")
        self._init_database()

        self._anomaly_thresholds = {
            "max_latency_ms": 30000,
            "max_error_rate": 0.3,
            "max_loops": 15,
            "max_cost_per_hour": 5.0,
        }

        self._cost_totals: Dict[str, float] = defaultdict(float)
        self._token_totals: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"in": 0, "out": 0}
        )
        self._agent_stats: Dict[str, Dict] = defaultdict(
            lambda: {"calls": 0, "success": 0, "error": 0,
                     "total_latency": 0.0, "total_cost": 0.0}
        )

        logger.info("ObservabilityEngine initialized")

    # ─── Database ──────────────────────────────────────────────

    def _init_database(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    root_span_id TEXT,
                    session_id TEXT,
                    agent_name TEXT,
                    start_time REAL,
                    end_time REAL,
                    total_duration_ms REAL,
                    status TEXT,
                    score REAL,
                    metadata TEXT
                );
                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    parent_id TEXT,
                    name TEXT,
                    type TEXT,
                    start_time REAL,
                    end_time REAL,
                    duration_ms REAL,
                    status TEXT,
                    error TEXT,
                    metadata TEXT,
                    FOREIGN KEY(trace_id) REFERENCES traces(trace_id)
                );
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    span_id TEXT,
                    model TEXT,
                    backend TEXT,
                    tokens_in INTEGER,
                    tokens_out INTEGER,
                    total_tokens INTEGER,
                    latency_ms REAL,
                    cost REAL,
                    timestamp REAL,
                    success INTEGER,
                    error TEXT,
                    metadata TEXT,
                    FOREIGN KEY(trace_id) REFERENCES traces(trace_id)
                );
                CREATE TABLE IF NOT EXISTS tool_calls (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    span_id TEXT,
                    tool_name TEXT,
                    params TEXT,
                    result TEXT,
                    latency_ms REAL,
                    timestamp REAL,
                    success INTEGER,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS agent_actions (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    span_id TEXT,
                    agent_name TEXT,
                    action TEXT,
                    result TEXT,
                    latency_ms REAL,
                    timestamp REAL,
                    success INTEGER,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    type TEXT,
                    severity TEXT,
                    message TEXT,
                    details TEXT,
                    timestamp REAL,
                    acknowledged INTEGER DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
                CREATE INDEX IF NOT EXISTS idx_llm_timestamp ON llm_calls(timestamp);
                CREATE INDEX IF NOT EXISTS idx_tool_timestamp ON tool_calls(timestamp);
                CREATE INDEX IF NOT EXISTS idx_actions_timestamp ON agent_actions(timestamp);
                CREATE INDEX IF NOT EXISTS idx_traces_agent ON traces(agent_name);
                CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(status);
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to init observability database: {e}")

    def _get_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    # ─── Span Management ───────────────────────────────────────

    def start_span(self, name: str, span_type: str = "generic",
                   parent_id: Optional[str] = None,
                   metadata: Dict = None) -> TraceSpan:
        span = TraceSpan(
            id=uuid.uuid4().hex[:16],
            parent_id=parent_id,
            name=name,
            type=span_type,
            start_time=time.time(),
            status="pending",
            metadata=metadata or {},
        )
        with self._lock:
            self._active_spans[span.id] = span
        self._emit("span_started", {"span_id": span.id, "name": name,
                                     "type": span_type, "parent_id": parent_id})
        return span

    def end_span(self, span_id: str, status: str = "success",
                 metadata: Dict = None, error: str = ""):
        with self._lock:
            span = self._active_spans.pop(span_id, None)
            if span is None:
                logger.warning(f"Tried to end unknown span: {span_id}")
                return None
            span.close(status, metadata, error)
            if span.parent_id and span.parent_id in self._active_spans:
                parent = self._active_spans[span.parent_id]
                parent.children.append(span)
        self._emit("span_ended", {"span_id": span_id, "status": status,
                                   "duration_ms": span.duration_ms})
        return span

    @contextmanager
    def span(self, name: str, span_type: str = "generic",
             parent_id: Optional[str] = None, metadata: Dict = None):
        span = self.start_span(name, span_type, parent_id, metadata)
        try:
            yield span
        except Exception as e:
            self.end_span(span.id, "error", metadata, str(e))
            raise
        else:
            self.end_span(span.id, "success", metadata)

    def get_active_span(self, span_id: str) -> Optional[TraceSpan]:
        with self._lock:
            return self._active_spans.get(span_id)

    # ─── LLM Call Recording ────────────────────────────────────

    def record_llm_call(self, model: str, tokens_in: int, tokens_out: int,
                        latency_ms: float, cost: Optional[float] = None,
                        backend: str = "local",
                        trace_id: str = "", span_id: str = "",
                        success: bool = True, error: str = "",
                        metadata: Dict = None) -> LLMCallRecord:
        if cost is None:
            cost = self._estimate_cost(model, tokens_in, tokens_out)
        total_tokens = tokens_in + tokens_out
        ts = time.time()

        record = LLMCallRecord(
            id=uuid.uuid4().hex[:16],
            trace_id=trace_id,
            span_id=span_id,
            model=model,
            backend=backend,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            cost=cost,
            timestamp=ts,
            success=success,
            error=error,
            metadata=metadata or {},
        )

        with self._lock:
            self._llm_records.append(record)
            if len(self._llm_records) > 10000:
                self._llm_records = self._llm_records[-5000:]
            self._cost_totals[backend] += cost
            self._token_totals[backend]["in"] += tokens_in
            self._token_totals[backend]["out"] += tokens_out

        self._persist_llm_call(record)
        self._emit("llm_call", {
            "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
            "latency_ms": latency_ms, "cost": cost, "backend": backend,
            "success": success,
        })
        return record

    def _estimate_cost(self, model: str, tokens_in: int, tokens_out: int) -> float:
        model_lower = model.lower()
        pricing = MODEL_PRICING.get(model_lower)
        if pricing:
            in_price, out_price = pricing
            return (tokens_in / 1000 * in_price) + (tokens_out / 1000 * out_price)
        for key, pricing in MODEL_PRICING.items():
            if key in model_lower:
                in_price, out_price = pricing
                return (tokens_in / 1000 * in_price) + (tokens_out / 1000 * out_price)
        return (tokens_in / 1000 * DEFAULT_INPUT_PRICE) + \
               (tokens_out / 1000 * DEFAULT_OUTPUT_PRICE)

    # ─── Tool Call Recording ───────────────────────────────────

    def record_tool_call(self, tool_name: str, params: Dict, result: Any,
                         latency_ms: float, success: bool = True,
                         error: str = "", trace_id: str = "",
                         span_id: str = "") -> ToolCallRecord:
        result_str = str(result)[:2000] if result else ""
        ts = time.time()
        record = ToolCallRecord(
            id=uuid.uuid4().hex[:16],
            trace_id=trace_id,
            span_id=span_id,
            tool_name=tool_name,
            params=params,
            result=result_str,
            latency_ms=latency_ms,
            timestamp=ts,
            success=success,
            error=error,
        )
        with self._lock:
            self._tool_records.append(record)
            if len(self._tool_records) > 10000:
                self._tool_records = self._tool_records[-5000:]
        self._persist_tool_call(record)
        self._emit("tool_call", {
            "tool_name": tool_name, "latency_ms": latency_ms, "success": success,
        })
        return record

    # ─── Agent Action Recording ────────────────────────────────

    def record_agent_action(self, agent_name: str, action: str, result: Any,
                            latency_ms: float, success: bool = True,
                            error: str = "", trace_id: str = "",
                            span_id: str = "") -> AgentActionRecord:
        result_str = str(result)[:2000] if result else ""
        ts = time.time()
        record = AgentActionRecord(
            id=uuid.uuid4().hex[:16],
            trace_id=trace_id,
            span_id=span_id,
            agent_name=agent_name,
            action=action,
            result=result_str,
            latency_ms=latency_ms,
            timestamp=ts,
            success=success,
            error=error,
        )
        with self._lock:
            self._action_records.append(record)
            if len(self._action_records) > 10000:
                self._action_records = self._action_records[-5000:]
            stats = self._agent_stats[agent_name]
            stats["calls"] += 1
            stats["total_latency"] += latency_ms
            if success:
                stats["success"] += 1
            else:
                stats["error"] += 1
        self._persist_agent_action(record)
        self._emit("agent_action", {
            "agent_name": agent_name, "action": action,
            "latency_ms": latency_ms, "success": success,
        })
        return record

    # ─── Trace Management ──────────────────────────────────────

    def create_trace(self, agent_name: str, session_id: str = "",
                     metadata: Dict = None) -> AgentTrace:
        trace_id = uuid.uuid4().hex[:16]
        ts = time.time()
        trace = AgentTrace(
            trace_id=trace_id,
            session_id=session_id,
            agent_name=agent_name,
            start_time=ts,
            status="active",
            metadata=metadata or {},
        )
        with self._lock:
            self._traces[trace_id] = trace
        self._emit("trace_started", {
            "trace_id": trace_id, "agent_name": agent_name,
        })
        return trace

    def end_trace(self, trace_id: str, status: str = "success",
                  score: Optional[float] = None, metadata: Dict = None):
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                logger.warning(f"Unknown trace: {trace_id}")
                return
            trace.end_time = time.time()
            trace.total_duration_ms = (trace.end_time - trace.start_time) * 1000
            trace.status = status
            if score is not None:
                trace.score = score
            if metadata:
                trace.metadata.update(metadata)
        self._persist_trace(trace)
        self._emit("trace_ended", {
            "trace_id": trace_id, "status": status,
            "duration_ms": trace.total_duration_ms, "score": score,
        })

    def add_span_to_trace(self, trace_id: str, span: TraceSpan):
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace:
                trace.add_span(span)

    # ─── Quality Scoring ──────────────────────────────────────

    def score_conversation(self, messages: List[Dict]) -> float:
        """Avalia qualidade da conversa baseado em feedback explícito
        e análise de sentimento das mensagens do usuário."""
        if not messages:
            return 0.0

        score = 0.5
        user_messages = [m for m in messages if m.get("role") == "user"]
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]

        for msg in user_messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    c.get("text", "") for c in content if isinstance(c, dict)
                )
            content_lower = content.lower()
            for word, boost in QUALITY_KEYWORDS.items():
                if word in content_lower:
                    score += boost
            for word, penalty in NEGATIVE_KEYWORDS.items():
                if word in content_lower:
                    score += penalty

        if assistant_messages:
            avg_length = sum(
                len(m.get("content", "")) for m in assistant_messages
            ) / len(assistant_messages)
            if 50 <= avg_length <= 1000:
                score += 0.1
            if any(m.get("content") for m in assistant_messages):
                score += 0.05

        score = max(0.0, min(1.0, score))
        return round(score, 3)

    # ─── Persistence ──────────────────────────────────────────

    def _persist_trace(self, trace: AgentTrace):
        try:
            conn = self._get_db()
            conn.execute("""
                INSERT OR REPLACE INTO traces
                (trace_id, root_span_id, session_id, agent_name,
                 start_time, end_time, total_duration_ms, status, score, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trace.trace_id, trace.root_span_id, trace.session_id,
                trace.agent_name, trace.start_time, trace.end_time,
                trace.total_duration_ms, trace.status, trace.score,
                json.dumps(trace.metadata, default=str),
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to persist trace: {e}")

    def _persist_llm_call(self, record: LLMCallRecord):
        try:
            conn = self._get_db()
            conn.execute("""
                INSERT OR REPLACE INTO llm_calls
                (id, trace_id, span_id, model, backend, tokens_in, tokens_out,
                 total_tokens, latency_ms, cost, timestamp, success, error, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.id, record.trace_id, record.span_id,
                record.model, record.backend, record.tokens_in, record.tokens_out,
                record.total_tokens, record.latency_ms, record.cost,
                record.timestamp, int(record.success), record.error,
                json.dumps(record.metadata, default=str),
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to persist LLM call: {e}")

    def _persist_tool_call(self, record: ToolCallRecord):
        try:
            conn = self._get_db()
            conn.execute("""
                INSERT OR REPLACE INTO tool_calls
                (id, trace_id, span_id, tool_name, params, result,
                 latency_ms, timestamp, success, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.id, record.trace_id, record.span_id,
                record.tool_name, json.dumps(record.params, default=str),
                record.result, record.latency_ms, record.timestamp,
                int(record.success), record.error,
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to persist tool call: {e}")

    def _persist_agent_action(self, record: AgentActionRecord):
        try:
            conn = self._get_db()
            conn.execute("""
                INSERT OR REPLACE INTO agent_actions
                (id, trace_id, span_id, agent_name, action, result,
                 latency_ms, timestamp, success, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.id, record.trace_id, record.span_id,
                record.agent_name, record.action, record.result,
                record.latency_ms, record.timestamp,
                int(record.success), record.error,
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to persist agent action: {e}")

    # ─── Dashboard Data ───────────────────────────────────────

    def get_dashboard_data(self, hours: int = 24) -> Dict:
        since = time.time() - (hours * 3600)
        with self._lock:
            recent_llm = [r for r in self._llm_records
                          if r.timestamp >= since]
            recent_tools = [r for r in self._tool_records
                            if r.timestamp >= since]
            recent_actions = [r for r in self._action_records
                              if r.timestamp >= since]
            recent_traces = [t for t in self._traces.values()
                             if t.start_time >= since]

        llm_count = len(recent_llm)
        tool_count = len(recent_tools)
        action_count = len(recent_actions)
        trace_count = len(recent_traces)

        llm_latencies = [r.latency_ms for r in recent_llm if r.success]
        avg_llm_latency = statistics.mean(llm_latencies) if llm_latencies else 0.0
        tool_latencies = [r.latency_ms for r in recent_tools if r.success]
        avg_tool_latency = statistics.mean(tool_latencies) if tool_latencies else 0.0

        total_tokens_in = sum(r.tokens_in for r in recent_llm)
        total_tokens_out = sum(r.tokens_out for r in recent_llm)
        total_cost = sum(r.cost for r in recent_llm)

        llm_errors = sum(1 for r in recent_llm if not r.success)
        tool_errors = sum(1 for r in recent_tools if not r.success)
        action_errors = sum(1 for r in recent_actions if not r.success)
        total_errors = llm_errors + tool_errors + action_errors
        total_requests = llm_count + tool_count + action_count
        error_rate = total_errors / total_requests if total_requests > 0 else 0.0

        completed_traces = [t for t in recent_traces if t.status != "active"]
        avg_trace_duration = statistics.mean(
            [t.total_duration_ms for t in completed_traces]
        ) if completed_traces else 0.0

        success_traces = sum(1 for t in recent_traces if t.status == "success")
        trace_success_rate = success_traces / len(recent_traces) \
            if recent_traces else 1.0

        # Per-backend breakdown
        backend_stats: Dict[str, Dict] = {}
        for r in recent_llm:
            bk = r.backend
            if bk not in backend_stats:
                backend_stats[bk] = {"calls": 0, "tokens_in": 0, "tokens_out": 0,
                                     "cost": 0.0, "latency_ms": []}
            backend_stats[bk]["calls"] += 1
            backend_stats[bk]["tokens_in"] += r.tokens_in
            backend_stats[bk]["tokens_out"] += r.tokens_out
            backend_stats[bk]["cost"] += r.cost
            if r.success:
                backend_stats[bk]["latency_ms"].append(r.latency_ms)

        for bk in backend_stats:
            lat = backend_stats[bk]["latency_ms"]
            backend_stats[bk]["avg_latency_ms"] = statistics.mean(lat) if lat else 0.0
            del backend_stats[bk]["latency_ms"]

        # Time series (hourly buckets)
        buckets: Dict[int, Dict] = {}
        for i in range(hours):
            bucket_start = since + (i * 3600)
            bucket_end = bucket_start + 3600
            buckets[i] = {
                "hour": datetime.fromtimestamp(bucket_start).isoformat(),
                "llm_calls": 0, "tool_calls": 0, "errors": 0, "cost": 0.0,
            }

        for r in recent_llm:
            idx = min(hours - 1, int((r.timestamp - since) / 3600))
            buckets[idx]["llm_calls"] += 1
            buckets[idx]["cost"] += r.cost
            if not r.success:
                buckets[idx]["errors"] += 1

        for r in recent_tools:
            idx = min(hours - 1, int((r.timestamp - since) / 3600))
            buckets[idx]["tool_calls"] += 1
            if not r.success:
                buckets[idx]["errors"] += 1

        return {
            "period_hours": hours,
            "summary": {
                "llm_calls": llm_count,
                "tool_calls": tool_count,
                "agent_actions": action_count,
                "traces": trace_count,
                "total_tokens_in": total_tokens_in,
                "total_tokens_out": total_tokens_out,
                "total_cost": round(total_cost, 6),
                "avg_llm_latency_ms": round(avg_llm_latency, 2),
                "avg_tool_latency_ms": round(avg_tool_latency, 2),
                "avg_trace_duration_ms": round(avg_trace_duration, 2),
                "error_rate": round(error_rate, 4),
                "trace_success_rate": round(trace_success_rate, 4),
                "total_errors": total_errors,
            },
            "backend_stats": backend_stats,
            "time_series": list(buckets.values()),
            "alerts": self._alerts[-20:][::-1],
            "generated_at": time.time(),
        }

    # ─── Agent Stats ──────────────────────────────────────────

    def get_agent_stats(self, agent_name: Optional[str] = None) -> Dict:
        with self._lock:
            if agent_name:
                stats = dict(self._agent_stats.get(agent_name, {}))
                if not stats:
                    return {"agent": agent_name, "calls": 0, "success_rate": 0}
                success_rate = stats["success"] / stats["calls"] \
                    if stats["calls"] > 0 else 0
                avg_latency = stats["total_latency"] / stats["calls"] \
                    if stats["calls"] > 0 else 0
                return {
                    "agent": agent_name,
                    "calls": stats["calls"],
                    "success": stats["success"],
                    "errors": stats["error"],
                    "success_rate": round(success_rate, 4),
                    "avg_latency_ms": round(avg_latency, 2),
                    "total_cost": round(stats["total_cost"], 6),
                }
            else:
                result = {}
                for name, stats in self._agent_stats.items():
                    success_rate = stats["success"] / stats["calls"] \
                        if stats["calls"] > 0 else 0
                    avg_latency = stats["total_latency"] / stats["calls"] \
                        if stats["calls"] > 0 else 0
                    result[name] = {
                        "calls": stats["calls"],
                        "success": stats["success"],
                        "errors": stats["error"],
                        "success_rate": round(success_rate, 4),
                        "avg_latency_ms": round(avg_latency, 2),
                        "total_cost": round(stats["total_cost"], 6),
                    }
                return result

    # ─── Recent Traces ────────────────────────────────────────

    def get_recent_traces(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            sorted_traces = sorted(
                self._traces.values(),
                key=lambda t: t.start_time,
                reverse=True,
            )
            return [t.to_dict() for t in sorted_traces[:limit]]

    def get_trace(self, trace_id: str) -> Optional[Dict]:
        with self._lock:
            trace = self._traces.get(trace_id)
            return trace.to_dict() if trace else None

    def get_llm_calls(self, limit: int = 100) -> List[Dict]:
        with self._lock:
            sorted_calls = sorted(
                self._llm_records, key=lambda r: r.timestamp, reverse=True
            )
            return [
                {
                    "id": r.id, "model": r.model, "backend": r.backend,
                    "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
                    "total_tokens": r.total_tokens,
                    "latency_ms": round(r.latency_ms, 2),
                    "cost": round(r.cost, 6),
                    "timestamp": r.timestamp,
                    "success": r.success, "error": r.error,
                }
                for r in sorted_calls[:limit]
            ]

    # ─── Token & Cost Usage ───────────────────────────────────

    def get_token_usage(self, backend: Optional[str] = None) -> Dict:
        with self._lock:
            if backend:
                tokens = dict(self._token_totals.get(backend, {}))
                cost = self._cost_totals.get(backend, 0.0)
                return {
                    "backend": backend,
                    "tokens_in": tokens.get("in", 0),
                    "tokens_out": tokens.get("out", 0),
                    "total_tokens": tokens.get("in", 0) + tokens.get("out", 0),
                    "cost": round(cost, 6),
                }
            result = {}
            for bk in set(list(self._token_totals.keys()) +
                          list(self._cost_totals.keys())):
                tokens = self._token_totals.get(bk, {})
                cost = self._cost_totals.get(bk, 0.0)
                result[bk] = {
                    "tokens_in": tokens.get("in", 0),
                    "tokens_out": tokens.get("out", 0),
                    "total_tokens": tokens.get("in", 0) + tokens.get("out", 0),
                    "cost": round(cost, 6),
                }
            return result

    def get_total_cost(self) -> float:
        with self._lock:
            return round(sum(self._cost_totals.values()), 6)

    # ─── Anomaly Detection ─────────────────────────────────────

    def detect_anomalies(self) -> List[Dict]:
        alerts = []
        now = time.time()
        hour_ago = now - 3600
        thresholds = self._anomaly_thresholds

        with self._lock:
            recent_llm = [r for r in self._llm_records
                          if r.timestamp >= hour_ago]
            recent_tools = [r for r in self._tool_records
                            if r.timestamp >= hour_ago]
            recent_traces = [t for t in self._traces.values()
                             if t.start_time >= hour_ago]

        # High latency
        high_latency = [r for r in recent_llm
                        if r.latency_ms > thresholds["max_latency_ms"]]
        if high_latency:
            max_lat = max(r.latency_ms for r in high_latency)
            alerts.append({
                "id": uuid.uuid4().hex[:12],
                "type": "high_latency",
                "severity": "warning",
                "message": f"LLM calls exceeding {thresholds['max_latency_ms']}ms "
                           f"threshold ({len(high_latency)} calls, max: {max_lat:.0f}ms)",
                "details": {
                    "count": len(high_latency),
                    "max_latency_ms": max_lat,
                    "threshold": thresholds["max_latency_ms"],
                    "affected_models": list(set(r.model for r in high_latency)),
                },
                "timestamp": now,
            })

        # Error spike
        if recent_llm:
            llm_errors = sum(1 for r in recent_llm if not r.success)
            error_rate = llm_errors / len(recent_llm)
            if error_rate > thresholds["max_error_rate"]:
                alerts.append({
                    "id": uuid.uuid4().hex[:12],
                    "type": "error_spike",
                    "severity": "critical",
                    "message": f"LLM error rate spike: {error_rate:.1%} "
                               f"(threshold: {thresholds['max_error_rate']:.0%})",
                    "details": {
                        "error_rate": round(error_rate, 4),
                        "threshold": thresholds["max_error_rate"],
                        "errors": llm_errors,
                        "total": len(recent_llm),
                    },
                    "timestamp": now,
                })

        if recent_tools:
            tool_errors = sum(1 for r in recent_tools if not r.success)
            tool_error_rate = tool_errors / len(recent_tools)
            if tool_error_rate > thresholds["max_error_rate"]:
                alerts.append({
                    "id": uuid.uuid4().hex[:12],
                    "type": "tool_error_spike",
                    "severity": "warning",
                    "message": f"Tool error rate spike: {tool_error_rate:.1%}",
                    "details": {
                        "error_rate": round(tool_error_rate, 4),
                        "errors": tool_errors,
                        "total": len(recent_tools),
                    },
                    "timestamp": now,
                })

        # Looping agents (too many actions in a single trace)
        with self._lock:
            for tid, trace in list(self._traces.items()):
                if trace.start_time >= hour_ago and trace.status == "active":
                    action_spans = [
                        s for s in trace.spans if s.type == "agent"
                    ]
                    if len(action_spans) > thresholds["max_loops"]:
                        alerts.append({
                            "id": uuid.uuid4().hex[:12],
                            "type": "agent_looping",
                            "severity": "warning",
                            "message": f"Agent '{trace.agent_name}' may be looping: "
                                       f"{len(action_spans)} actions in trace {tid}",
                            "details": {
                                "trace_id": tid,
                                "agent": trace.agent_name,
                                "action_count": len(action_spans),
                                "threshold": thresholds["max_loops"],
                                "duration_ms": trace.total_duration_ms,
                            },
                            "timestamp": now,
                        })

        # Cost spike
        total_cost_hour = sum(r.cost for r in recent_llm)
        if total_cost_hour > thresholds["max_cost_per_hour"]:
            alerts.append({
                "id": uuid.uuid4().hex[:12],
                "type": "cost_spike",
                "severity": "warning",
                "message": f"Cost spike: ${total_cost_hour:.4f} in last hour "
                           f"(threshold: ${thresholds['max_cost_per_hour']:.2f})",
                "details": {
                    "cost": round(total_cost_hour, 6),
                    "threshold": thresholds["max_cost_per_hour"],
                    "period_hours": 1,
                },
                "timestamp": now,
            })

        # Persist alerts
        for alert in alerts:
            self._persist_alert(alert)
            self._emit("anomaly_detected", alert)

        with self._lock:
            self._alerts.extend(alerts)
            if len(self._alerts) > 500:
                self._alerts = self._alerts[-500:]

        return alerts

    def _persist_alert(self, alert: Dict):
        try:
            conn = self._get_db()
            conn.execute("""
                INSERT OR REPLACE INTO alerts
                (id, type, severity, message, details, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                alert["id"], alert["type"], alert["severity"],
                alert["message"], json.dumps(alert["details"], default=str),
                alert["timestamp"],
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to persist alert: {e}")

    def get_anomaly_thresholds(self) -> Dict:
        return dict(self._anomaly_thresholds)

    def set_anomaly_threshold(self, key: str, value: float):
        if key in self._anomaly_thresholds:
            self._anomaly_thresholds[key] = value

    # ─── Export ────────────────────────────────────────────────

    def export_traces_json(self, limit: int = 100) -> List[Dict]:
        return self.get_recent_traces(limit)

    def export_dashboard_json(self, hours: int = 24) -> str:
        return json.dumps(self.get_dashboard_data(hours), indent=2,
                          ensure_ascii=False, default=str)

    def export_to_opentelemetry(self, trace_id: str = "") -> List[Dict]:
        """Exporta traces no formato OpenTelemetry JSON."""
        with self._lock:
            if trace_id:
                traces = [self._traces.get(trace_id)]
            else:
                traces = list(self._traces.values())[-50:]

        otel_spans = []
        for trace in traces:
            if trace is None:
                continue
            for span in trace.spans:
                otel_span = {
                    "traceId": trace.trace_id,
                    "spanId": span.id,
                    "parentSpanId": span.parent_id or "",
                    "name": span.name,
                    "kind": self._otel_kind(span.type),
                    "startTimeUnixNano": int(span.start_time * 1_000_000_000),
                    "endTimeUnixNano": int((span.end_time or span.start_time)
                                           * 1_000_000_000),
                    "status": {
                        "code": 1 if span.status == "success" else 2,
                        "message": span.error if span.error else "",
                    },
                    "attributes": [
                        {"key": "span.type", "value": {"stringValue": span.type}},
                        {"key": "span.status", "value": {"stringValue": span.status}},
                        {"key": "span.duration_ms",
                         "value": {"doubleValue": span.duration_ms}},
                    ],
                    "events": [],
                }
                for k, v in span.metadata.items():
                    if isinstance(v, str):
                        otel_span["attributes"].append({
                            "key": f"span.metadata.{k}",
                            "value": {"stringValue": v},
                        })
                    elif isinstance(v, (int, float)):
                        otel_span["attributes"].append({
                            "key": f"span.metadata.{k}",
                            "value": {"doubleValue": float(v)},
                        })
                otel_spans.append(otel_span)

        return otel_spans

    def _otel_kind(self, span_type: str) -> int:
        mapping = {
            "llm": 2,         # CLIENT
            "tool": 3,        # PRODUCER
            "agent": 1,       # INTERNAL
            "delegation": 4,  # CONSUMER
            "function": 2,    # CLIENT
        }
        return mapping.get(span_type, 1)

    # ─── Socket.IO Integration ─────────────────────────────────

    def set_socketio(self, sio):
        self._socketio = sio

    def _emit(self, event: str, data: Dict):
        if self._socketio:
            try:
                self._socketio.emit(f"observability:{event}", data)
            except Exception as e:
                logger.debug(f"SocketIO emit failed ({event}): {e}")
        with self._lock:
            for cb in self._event_listeners.get(event, []):
                try:
                    cb(data)
                except Exception as e:
                    logger.warning(f"Listener failed for {event}: {e}")

    def on_event(self, event: str, callback: callable):
        with self._lock:
            self._event_listeners[event].append(callback)

    def off_event(self, event: str, callback: callable):
        with self._lock:
            try:
                self._event_listeners[event].remove(callback)
            except ValueError:
                logger.warning("except ValueError suppressed", exc_info=True)

    # ─── Alert Management ──────────────────────────────────────

    def get_alerts(self, limit: int = 50, unacknowledged_only: bool = False) -> List[Dict]:
        try:
            conn = self._get_db()
            query = "SELECT * FROM alerts"
            if unacknowledged_only:
                query += " WHERE acknowledged = 0"
            query += " ORDER BY timestamp DESC LIMIT ?"
            rows = conn.execute(query, (limit,)).fetchall()
            conn.close()
            return [
                {
                    "id": r["id"], "type": r["type"], "severity": r["severity"],
                    "message": r["message"],
                    "details": json.loads(r["details"]) if r["details"] else {},
                    "timestamp": r["timestamp"],
                    "acknowledged": bool(r["acknowledged"]),
                }
                for r in rows
            ]
        except Exception as e:
            logger.error(f"Failed to get alerts: {e}")
            return []

    def acknowledge_alert(self, alert_id: str) -> bool:
        try:
            conn = self._get_db()
            conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?",
                         (alert_id,))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Failed to ack alert: {e}")
            return False

    # ─── Cleanup ────────────────────────────────────────────────

    def cleanup_old_data(self, days: int = 30):
        cutoff = time.time() - (days * 86400)
        try:
            conn = self._get_db()
            conn.execute("DELETE FROM traces WHERE start_time < ?", (cutoff,))
            conn.execute("DELETE FROM llm_calls WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM tool_calls WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM agent_actions WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM alerts WHERE timestamp < ?", (cutoff,))
            conn.commit()
            conn.close()
            logger.info(f"Cleaned up observability data older than {days} days")
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")

    # ─── Reports ───────────────────────────────────────────────

    def generate_report(self, hours: int = 24) -> Dict:
        data = self.get_dashboard_data(hours)
        alerts = self.detect_anomalies()
        return {
            "report_id": f"obs_{int(time.time())}",
            "generated_at": datetime.now().isoformat(),
            "period_hours": hours,
            "dashboard": data["summary"],
            "backend_stats": data["backend_stats"],
            "time_series": data["time_series"],
            "anomalies": alerts,
            "total_cost_all_time": self.get_total_cost(),
            "token_usage": self.get_token_usage(),
        }

    # ─── Health Check ─────────────────────────────────────────

    def health_check(self) -> Dict:
        try:
            conn = self._get_db()
            conn.execute("SELECT 1")
            conn.close()
            db_ok = True
        except Exception:
            db_ok = False

        with self._lock:
            return {
                "status": "healthy" if db_ok else "degraded",
                "database": "connected" if db_ok else "error",
                "active_spans": len(self._active_spans),
                "traces_stored": len(self._traces),
                "llm_cords_cached": len(self._llm_records),
                "tool_calls_cached": len(self._tool_records),
                "agent_actions_cached": len(self._action_records),
                "alerts_active": len(self._alerts),
                "listeners": len(self._event_listeners),
                "socketio_connected": self._socketio is not None,
                "uptime_seconds": time.time() - self._start_time
                    if hasattr(self, "_start_time") else 0,
            }


# ═══════════════════════════════════════════════════════════════
# SINGLETON INSTANCE
# ═══════════════════════════════════════════════════════════════

observability: ObservabilityEngine = ObservabilityEngine()