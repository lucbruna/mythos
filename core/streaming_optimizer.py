"""
MYTHOS AI v4.0 - Streaming & Response Optimizer
Real-time token streaming, buffering, and WebSocket acceleration
"""

import asyncio, json, time, threading, logging
from typing import Optional, AsyncGenerator, Generator, List, Dict, Any, Callable
from dataclasses import dataclass, field

from core import config_v4 as config

logger = logging.getLogger(__name__)

@dataclass
class StreamChunk:
    token: str = ""
    is_final: bool = False
    is_error: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[Dict] = field(default_factory=list)


class TokenBuffer:
    def __init__(self, flush_threshold: int = 4, max_delay: float = 0.05):
        self._buffer: List[str] = []
        self._flush_threshold = flush_threshold
        self._max_delay = max_delay
        self._last_flush = time.perf_counter()
        self._lock = threading.Lock()

    def add(self, token: str) -> Optional[str]:
        with self._lock:
            self._buffer.append(token)
            now = time.perf_counter()
            if len(self._buffer) >= self._flush_threshold or (now - self._last_flush) >= self._max_delay:
                return self._flush()
        return None

    def _flush(self) -> str:
        text = "".join(self._buffer)
        self._buffer.clear()
        self._last_flush = time.perf_counter()
        return text

    def flush(self) -> str:
        with self._lock:
            return self._flush()

    def clear(self):
        with self._lock:
            self._buffer.clear()


class StreamingResponseBuilder:
    def __init__(self):
        self._content = ""
        self._tool_calls: List[Dict] = []
        self._thinking = ""
        self._in_think = False
        self._finished = False
        self._callbacks: List[Callable] = []

    def add_token(self, token: str):
        self._content += token
        if "<think>" in self._content and not self._in_think:
            idx = self._content.index("<think>")
            self._thinking = self._content[idx + 7:]
            self._content = self._content[:idx]
            self._in_think = True
        if "</think>" in self._content and self._in_think:
            idx = self._content.index("</think>")
            self._thinking += self._content[:idx]
            self._content = self._content[idx + 8:]
            self._in_think = False

    def add_tool_call(self, tc: Dict):
        self._tool_calls.append(tc)

    def get_current_text(self) -> str:
        return self._content

    def get_thinking(self) -> str:
        return self._thinking

    def get_tool_calls(self) -> List[Dict]:
        return list(self._tool_calls)

    def to_chunk(self, is_final: bool = False, is_error: bool = False) -> StreamChunk:
        return StreamChunk(
            token=self._content,
            is_final=is_final or self._finished,
            is_error=is_error,
            metadata={"has_tool_calls": len(self._tool_calls) > 0},
            tool_calls=self._tool_calls,
        )

    def on_chunk(self, callback: Callable):
        self._callbacks.append(callback)

    def finish(self) -> str:
        self._finished = True
        for cb in self._callbacks:
            try:
                cb(self.to_chunk(is_final=True))
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return self._content


class WebSocketStreamer:
    def __init__(self) -> None:
        self._connections: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def register(self, sid: str, send_func: Callable):
        with self._lock:
            self._connections[sid] = send_func

    def unregister(self, sid: str):
        with self._lock:
            self._connections.pop(sid, None)

    async def broadcast(self, event: str, data: Any):
        with self._lock:
            connections = list(self._connections.values())
        for send in connections:
            try:
                await send(event, data)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    async def stream_to(self, sid: str, chunks: AsyncGenerator[StreamChunk, None]):
        async for chunk in chunks:
            with self._lock:
                send = self._connections.get(sid)
            if send:
                try:
                    await send("stream_chunk", {
                        "token": chunk.token,
                        "is_final": chunk.is_final,
                        "is_error": chunk.is_error,
                        "tool_calls": chunk.tool_calls,
                    })
                except Exception:
                    break

    def count(self) -> int:
        with self._lock:
            return len(self._connections)


ws_streamer = WebSocketStreamer()


async def async_stream_wrapper(gen) -> AsyncGenerator[StreamChunk, None]:
    buffer = TokenBuffer(flush_threshold=config.WEB_UI_STREAM_BUFFER_SIZE)
    builder = StreamingResponseBuilder()
    for token in gen:
        builder.add_token(token)
        flushed = buffer.add(token)
        if flushed:
            yield StreamChunk(token=flushed)
    remaining = buffer.flush()
    if remaining:
        yield StreamChunk(token=remaining)
    final = builder.finish()
    yield StreamChunk(token=final if not remaining else "", is_final=True)