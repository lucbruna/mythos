"""
Rate Limiter (Token Bucket)
============================
Proteção contra abuso das APIs:
- Token bucket por IP/sessão
- Taxas configuráveis por rota
- Expiração automática de buckets inativos
"""

import os
import json
import time
import threading
from typing import Dict, Optional, Tuple
from collections import defaultdict


class TokenBucket:
    def __init__(self, capacity: int, refill_rate: float, refill_period: float = 1.0):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.refill_period = refill_period
        self.tokens = float(capacity)
        self.last_refill = time.time()

    def consume(self, tokens: int = 1) -> bool:
        now = time.time()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * (self.refill_rate / self.refill_period))
        self.last_refill = now
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False


class RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._buckets: Dict[str, Tuple[TokenBucket, float]] = {}
        self._default_limits = {
            "chat": (10, 1.0),
            "photo_edit": (5, 1.0),
            "api": (30, 1.0),
            "search": (10, 1.0),
            "upload": (3, 1.0),
        }
        self._cleanup_interval = 300
        self._last_cleanup = time.time()

    def check(self, key: str, route_type: str = "api", tokens: int = 1) -> bool:
        with self._lock:
            self._cleanup()
            capacity, refill = self._default_limits.get(route_type, (20, 1.0))
            bucket_key = f"{route_type}:{key}"
            if bucket_key not in self._buckets:
                self._buckets[bucket_key] = (TokenBucket(capacity, refill), time.time())
            bucket, _ = self._buckets[bucket_key]
            result = bucket.consume(tokens)
            self._buckets[bucket_key] = (bucket, time.time())
            return result

    def get_remaining(self, key: str, route_type: str = "api") -> Tuple[int, float]:
        with self._lock:
            bucket_key = f"{route_type}:{key}"
            if bucket_key not in self._buckets:
                capacity, _ = self._default_limits.get(route_type, (20, 1.0))
                return capacity, 0.0
            bucket, last = self._buckets[bucket_key]
            return int(bucket.tokens), time.time() - last

    def _cleanup(self):
        now = time.time()
        if now - self._last_cleanup < self._cleanup_interval:
            return
        expired = [
            k for k, (_, last) in self._buckets.items()
            if now - last > 3600
        ]
        for k in expired:
            del self._buckets[k]
        self._last_cleanup = now

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "active_buckets": len(self._buckets),
                "limits": self._default_limits,
            }


rate_limiter = RateLimiter()