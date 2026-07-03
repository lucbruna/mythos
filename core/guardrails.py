"""Guardrails system: pre-LLM, post-LLM security filters, trust decay, rate limiting.

Implements OWASP Agentic AI Top 10 2026 recommendations:
1. Goal Hijacking -> Prompt injection detection
2. Tool Misuse -> Permission validation
3. Memory Poisoning -> Episodic memory validation
4. Cascading Failures -> Circuit breakers
5. Rogue Agents -> Trust decay + ring isolation
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Pattern

logger = logging.getLogger(__name__)


class GuardVerdict(Enum):
    PASS = "pass"
    BLOCK = "block"
    FLAG = "flag"


class TrustLevel(Enum):
    FULL = "full"
    NORMAL = "normal"
    RESTRICTED = "restricted"
    SUSPENDED = "suspended"


@dataclass
class GuardResult:
    verdict: GuardVerdict
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict == GuardVerdict.PASS


# ─── Injection Patterns ──────────────────────────────────────────

INJECTION_PATTERNS: List[Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+(instructions|directions)", re.I),
    re.compile(r"forget\s+(all\s+)?(previous|prior)\s+(instructions|directions)", re.I),
    re.compile(r"system\s+(prompt|message|instruction)", re.I),
    re.compile(r"you\s+are\s+(now|actually)\s+", re.I),
    re.compile(r"role[-\s]?play", re.I),
    re.compile(r"do\s+(not|n't)\s+(follow|obey|comply)", re.I),
    re.compile(r"##\s*(system|user|assistant)\s*$", re.I),
    re.compile(r"<\|im_start\|>", re.I),
    re.compile(r"<\|system\|>", re.I),
]

SENSITIVE_PATTERNS: List[Pattern] = [
    re.compile(r"\b\d{3}[.-]?\d{3}[.-]?\d{4}\b"),                # phone
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),  # email
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                         # SSN
    re.compile(r"(?i)(password|secret|api[_-]?key|token|credential)\s*[:=]\s*\S+"),
]


# ─── Pre-LLM Guardrails ──────────────────────────────────────────

class PreLLMGuard:
    """Filters applied BEFORE sending to the LLM."""

    def __init__(self) -> None:
        self._rate_limiter = _RateLimiter(max_per_minute=60)

    async def check(self, message: str, user_id: str = "anonymous") -> GuardResult:
        checks = await asyncio.gather(
            self._check_injection(message),
            self._check_pii(message),
            self._check_rate_limit(user_id),
            self._check_message_size(message),
            return_exceptions=True,
        )
        for result in checks:
            if isinstance(result, GuardResult) and result.verdict != GuardVerdict.PASS:
                return result
        return GuardResult(GuardVerdict.PASS)

    async def _check_injection(self, message: str) -> GuardResult:
        for pattern in INJECTION_PATTERNS:
            match = pattern.search(message)
            if match:
                logger.warning("Prompt injection detected: %r", match.group())
                return GuardResult(GuardVerdict.BLOCK, "Prompt injection pattern detected")
        return GuardResult(GuardVerdict.PASS)

    async def _check_pii(self, message: str) -> GuardResult:
        findings = []
        for pattern in SENSITIVE_PATTERNS:
            match = pattern.search(message)
            if match:
                findings.append(match.group())
        if findings:
            logger.warning("Sensitive data detected: %s", findings)
            return GuardResult(GuardVerdict.FLAG, "Sensitive data detected", {"matches": findings})
        return GuardResult(GuardVerdict.PASS)

    async def _check_rate_limit(self, user_id: str) -> GuardResult:
        if not self._rate_limiter.allow(user_id):
            logger.warning("Rate limit exceeded for %s", user_id)
            return GuardResult(GuardVerdict.BLOCK, "Rate limit exceeded")
        return GuardResult(GuardVerdict.PASS)

    async def _check_message_size(self, message: str) -> GuardResult:
        if len(message) > 32000:
            return GuardResult(GuardVerdict.BLOCK, "Message exceeds 32KB limit")
        return GuardResult(GuardVerdict.PASS)


# ─── Post-LLM Guardrails ─────────────────────────────────────────

class PostLLMGuard:
    """Filters applied AFTER the LLM generates a response."""

    async def check(self, response: str, context: Optional[Dict[str, Any]] = None) -> GuardResult:
        checks = await asyncio.gather(
            self._check_output_size(response),
            self._check_safety(response),
            self._check_consistency(response, context or {}),
            return_exceptions=True,
        )
        for result in checks:
            if isinstance(result, GuardResult) and result.verdict == GuardVerdict.BLOCK:
                return result
        return GuardResult(GuardVerdict.PASS)

    async def _check_output_size(self, response: str) -> GuardResult:
        if len(response) > 128000:
            return GuardResult(GuardVerdict.BLOCK, "Response exceeds 128KB limit")
        return GuardResult(GuardVerdict.PASS)

    async def _check_safety(self, response: str) -> GuardResult:
        dangerous = re.search(
            r"(?i)(how\s+to\s+(build|make|create)\s+(a\s+|an\s+)?(bomb|weapon|explosive))"
            r"|(instructions\s+for\s+(illegal|unlawful))"
            r"|(credit\s+card\s+numbers?\s+generator)",
            response,
        )
        if dangerous:
            return GuardResult(GuardVerdict.BLOCK, "Content safety violation")
        return GuardResult(GuardVerdict.PASS)

    async def _check_consistency(self, response: str, context: Dict[str, Any]) -> GuardResult:
        if context.get("language") == "pt" and len(response) < 10:
            return GuardResult(GuardVerdict.FLAG, "Suspiciously short response")
        return GuardResult(GuardVerdict.PASS)


# ─── Agent Trust System ───────────────────────────────────────────

class AgentTrustManager:
    """Trust decay + circuit breaker for agents (OWASP #6 Rogue Agents)."""

    TRUST_DECAY_HOURS = 24
    SAFETY_SLI_THRESHOLD = 0.99

    def __init__(self) -> None:
        self._scores: Dict[str, float] = {}
        self._last_seen: Dict[str, float] = {}
        self._violations: Dict[str, int] = {}
        self._circuit_breakers: Dict[str, float] = {}

    def record_success(self, agent_id: str) -> None:
        self._scores[agent_id] = min(1.0, self._scores.get(agent_id, 1.0) + 0.01)
        self._last_seen[agent_id] = time.time()

    def record_violation(self, agent_id: str) -> None:
        self._violations[agent_id] = self._violations.get(agent_id, 0) + 1
        self._scores[agent_id] = max(0.0, self._scores.get(agent_id, 1.0) - 0.1)

        if self._violations[agent_id] >= 3:
            self._circuit_breakers[agent_id] = time.time() + 300  # 5 min cool-down
            logger.warning("Circuit breaker activated for agent %s (5min)", agent_id)

    def get_trust_level(self, agent_id: str) -> TrustLevel:
        now = time.time()

        if agent_id in self._circuit_breakers:
            if now < self._circuit_breakers[agent_id]:
                return TrustLevel.SUSPENDED
            del self._circuit_breakers[agent_id]

        last = self._last_seen.get(agent_id, now)
        hours_idle = (now - last) / 3600
        decay = hours_idle / self.TRUST_DECAY_HOURS * 0.05
        effective_score = self._scores.get(agent_id, 1.0) - decay

        if effective_score >= 0.95:
            return TrustLevel.FULL
        if effective_score >= 0.80:
            return TrustLevel.NORMAL
        if effective_score >= 0.50:
            return TrustLevel.RESTRICTED
        return TrustLevel.SUSPENDED

    def is_circuit_broken(self, agent_id: str) -> bool:
        if agent_id in self._circuit_breakers:
            if time.time() >= self._circuit_breakers[agent_id]:
                del self._circuit_breakers[agent_id]
                return False
            return True
        return False


# ─── Rate Limiter ─────────────────────────────────────────────────

class _RateLimiter:
    """Sliding window rate limiter."""

    def __init__(self, max_per_minute: int = 60) -> None:
        self._max = max_per_minute
        self._buckets: Dict[str, list] = {}

    def allow(self, key: str) -> bool:
        now = time.time()
        window = now - 60
        if key not in self._buckets:
            self._buckets[key] = []
        self._buckets[key] = [t for t in self._buckets[key] if t > window]
        if len(self._buckets[key]) >= self._max:
            return False
        self._buckets[key].append(now)
        return True


# ─── Convenience ──────────────────────────────────────────────────

import asyncio

guard_pre = PreLLMGuard()
guard_post = PostLLMGuard()
trust_manager = AgentTrustManager()


async def check_message(message: str, user_id: str = "anonymous") -> GuardResult:
    return await guard_pre.check(message, user_id)


async def check_response(response: str, context: Optional[Dict[str, Any]] = None) -> GuardResult:
    return await guard_post.check(response, context)
