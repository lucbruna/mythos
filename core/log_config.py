"""
Logging Estruturado
===================
- Logging com rotação por tamanho
- Níveis: DEBUG, INFO, WARNING, ERROR, CRITICAL
- Formato JSON para machine parsing
- Console + arquivo simultâneo
- Contexto automático (timestamp, caller)
"""

import os
import sys
import json
import logging
import logging.handlers
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_LEVEL = os.environ.get("MYTHOS_LOG_LEVEL", "INFO").upper()
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info),
            }
        if hasattr(record, "extra_data"):
            log_entry["extra"] = record.extra_data
        return json.dumps(log_entry, ensure_ascii=False)


class SafeStreamHandler(logging.StreamHandler):
    """StreamHandler that replaces unencodable characters instead of crashing."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)
        except UnicodeEncodeError:
            try:
                msg = self.format(record)
                safe = msg.encode(self.stream.encoding or 'utf-8', errors='replace').decode(self.stream.encoding or 'utf-8')
                self.stream.write(safe + self.terminator)
                self.flush()
            except Exception:
                self.handleError(record)


class ColoredConsoleFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[41m\033[37m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        msg = super().format(record)
        return f"{color}{msg}{self.RESET}"


def setup_logging(name: str = "mythos", level: Optional[str] = None):
    # Configure root logger so ALL modules benefit from safe encoding
    root = logging.getLogger()
    root.setLevel((level or LOG_LEVEL))

    # Remove any default handlers that may not handle emoji
    for h in list(root.handlers):
        root.removeHandler(h)

    # Ensure stdout uses utf-8 encoding for emoji-safe logging
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass

    # Console handler (colored, human-readable, safe encoding)
    console = SafeStreamHandler(sys.stdout)
    console.setLevel(getattr(logging, LOG_LEVEL))
    console.setFormatter(ColoredConsoleFormatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    ))
    root.addHandler(console)

    # File handler (JSON, rotated)
    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, f"{name}.log"),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter())
    root.addHandler(file_handler)

    # Error file handler (only ERROR+)
    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, f"{name}_error.log"),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(JSONFormatter())
    root.addHandler(error_handler)

    logger = logging.getLogger(name)
    return logger


def get_logger(name: str = "mythos") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logging(name)
    return logger


logger = get_logger("mythos")
