"""Sentry error tracking integration."""
from __future__ import annotations

import logging
import os
from typing import Optional

import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

logger = logging.getLogger(__name__)

_sentry_initialized = False


def init_sentry(dsn: Optional[str] = None, environment: Optional[str] = None) -> bool:
    """Initialize Sentry SDK. Returns True if initialized."""
    global _sentry_initialized
    if _sentry_initialized:
        return True

    dsn = dsn or os.getenv("SENTRY_DSN", "")
    if not dsn:
        logger.warning("SENTRY_DSN not set — Sentry disabled")
        return False

    environment = environment or os.getenv("SENTRY_ENVIRONMENT", "development")

    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.2")),
        profiles_sample_rate=float(os.getenv("SENTRY_PROFILES_SAMPLE_RATE", "0.1")),
        integrations=[
            FastApiIntegration(),
            LoggingIntegration(level=logging.WARNING, event_level=logging.ERROR),
        ],
        send_default_pii=False,
    )

    _sentry_initialized = True
    logger.info("Sentry initialized for environment=%s", environment)
    return True


def capture_exception(error: Exception, context: Optional[dict] = None) -> None:
    """Capture an exception with optional context."""
    if not _sentry_initialized:
        return
    with sentry_sdk.push_scope() as scope:
        if context:
            for key, value in context.items():
                scope.set_extra(key, value)
        sentry_sdk.capture_exception(error)


def capture_message(message: str, level: str = "info", context: Optional[dict] = None) -> None:
    """Capture a message with optional context."""
    if not _sentry_initialized:
        return
    with sentry_sdk.push_scope() as scope:
        if context:
            for key, value in context.items():
                scope.set_extra(key, value)
        sentry_sdk.capture_message(message, level=level)


def set_user(user_id: str, username: Optional[str] = None, email: Optional[str] = None) -> None:
    """Set user context for Sentry."""
    if not _sentry_initialized:
        return
    sentry_sdk.set_user({"id": user_id, "username": username, "email": email})
