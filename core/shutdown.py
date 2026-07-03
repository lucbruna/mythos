"""Graceful shutdown: signal handlers, cleanup, connection draining."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import threading
from typing import Any, Callable, List

logger = logging.getLogger(__name__)

_shutdown_callbacks: List[Callable] = []
_shutting_down = False


def register_shutdown_callback(fn: Callable) -> None:
    """Register a function to be called during graceful shutdown."""
    _shutdown_callbacks.append(fn)


def is_shutting_down() -> bool:
    return _shutting_down


async def shutdown_handler(sig: int, frame: Any = None) -> None:
    """Graceful shutdown: run all callbacks, drain connections, exit."""
    global _shutting_down
    if _shutting_down:
        return
    _shutting_down = True

    sig_name = signal.Signals(sig).name if sig in signal.Signals._value2member_map_ else str(sig)
    logger.warning("Received %s, initiating graceful shutdown...", sig_name)

    for fn in _shutdown_callbacks:
        try:
            if asyncio.iscoroutinefunction(fn):
                await asyncio.wait_for(fn(), timeout=10)
            else:
                fn()
        except Exception as exc:
            logger.error("Shutdown callback error: %s", exc)

    logger.info("Shutdown complete")
    sys.exit(0)


def setup_signal_handlers() -> None:
    """Install signal handlers for SIGTERM and SIGINT."""
    if threading.current_thread() is not threading.main_thread():
        return
    if sys.platform == "win32":
        return
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(
                sig,
                lambda s=sig: asyncio.create_task(shutdown_handler(s)),
            )
            logger.debug("Signal handler installed for %s", sig)
        except (NotImplementedError, ValueError) as exc:
            logger.warning("Could not install signal handler for %s: %s", sig, exc)
