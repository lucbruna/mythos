"""Safe execution utilities: replaces bare except:pass with structured logging."""

import logging
import functools
from typing import Any, Callable, Optional, Type

logger = logging.getLogger(__name__)


def safe_exec(
    fallback: Optional[Callable] = None,
    exc_types: tuple = (Exception,),
    log_level: int = logging.WARNING,
    message: str = "Operation failed",
) -> Callable:
    """Decorator: wraps a function with exception handling + logging.

    Args:
        fallback: Optional callable to invoke on exception (e.g., lambda: None)
        exc_types: Tuple of exception types to catch
        log_level: Logging level for the error
        message: Log message template (receives {exc} and {func} format vars)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except exc_types as e:
                logger.log(log_level, f"{message}: func={func.__name__}, exc={e}")
                if fallback:
                    return fallback()
                return None
        return wrapper
    return decorator


class SafeContext:
    """Context manager that logs instead of silently passing exceptions."""

    def __init__(
        self,
        message: str = "Operation failed",
        log_level: int = logging.WARNING,
        exc_types: tuple = (Exception,),
        fallback: Optional[Callable] = None,
    ):
        self.message = message
        self.log_level = log_level
        self.exc_types = exc_types
        self.fallback = fallback

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None and issubclass(exc_type, self.exc_types):
            logger.log(self.log_level, f"{self.message}: {exc_val}")
            if self.fallback:
                self.fallback()
            return True  # Suppress the exception
        return False  # Don't suppress other exceptions
