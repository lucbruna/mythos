"""
╔══════════════════════════════════════════════════════════════╗
║     DYNAMIC ROUTER - Smart Escalation (Fable 5-style)        ║
╚══════════════════════════════════════════════════════════════╝

Roteamento dinâmico com escalonamento inteligente estilo Fable 5.

O Fable 5 usava um padrão brilhante:
1. Tenta primeiro com o modelo MAIS BARATO (Groq, Google)
2. Se a confiança < threshold OU o resultado for insuficiente
3. Escalona automaticamente para o modelo MAIS CAPAZ (SGLang, OpenAI, Anthropic)

Isso otimiza:
- Custo: tarefas simples vão para modelos baratos
- Qualidade: tarefas complexas escalonam automaticamente
- Velocidade: sem overthinking em tarefas triviais
"""

import json
import time
import threading
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("dynamic_router")


class EscalationLevel(Enum):
    CHEAP = "cheap"          # Groq, Google - tarefas simples/rápidas
    STANDARD = "standard"    # DeepSeek - tarefas de codificação
    PREMIUM = "premium"      # OpenAI - tarefas que precisam de qualidade
    REASONING = "reasoning"  # Anthropic/SGLang - raciocínio profundo


@dataclass
class EscalationResult:
    content: str
    backend: str
    confidence: float
    escalated: bool
    escalation_level: str = "cheap"
    latency_ms: float = 0
    tokens_used: int = 0
    error: Optional[str] = None
    reflection_used: bool = False

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.content)


class DynamicRouter:
    """
    Roteador dinâmico estilo Fable 5 com escalonamento automático.

    Fluxo:
    1. Tenta backend 'cheap' (Groq) com temperatura otimizada
    2. Verifica confiança da resposta (via LLM se necessário)
    3. Se confiança < threshold OU resposta insuficiente:
       a. Escalona para 'standard' (DeepSeek) com contexto do erro
       b. Se ainda insuficiente, escalona para 'premium' (OpenAI)
       c. Se raciocínio profundo necessário, escalona para 'reasoning' (SGLang/Anthropic)
    """

    def __init__(self, default_confidence_threshold: float = 0.7) -> None:
        self._lock = threading.Lock()
        self._router = None
        self._threshold = default_confidence_threshold
        self._stats = {
            "total_calls": 0,
            "escalated": 0,
            "by_level": {"cheap": 0, "standard": 0, "premium": 0, "reasoning": 0},
            "by_backend": {},
            "avg_latency_ms": 0,
            "errors": 0,
            "reflections_used": 0,
        }

        # Escalation chain: cheap -> standard -> premium -> reasoning
        self._escalation_chain = {
            EscalationLevel.CHEAP: {
                "backends": ["groq", "google"],
                "description": "Modelos rápidos e baratos",
                "max_tokens": 2048,
                "temperature": 0.5,
            },
            EscalationLevel.STANDARD: {
                "backends": ["deepseek"],
                "description": "Modelos de codificação e análise",
                "max_tokens": 4096,
                "temperature": 0.3,
            },
            EscalationLevel.PREMIUM: {
                "backends": ["openai"],
                "description": "Modelos premium de propósito geral",
                "max_tokens": 8192,
                "temperature": 0.5,
            },
            EscalationLevel.REASONING: {
                "backends": ["anthropic", "sglang"],
                "description": "Raciocínio profundo e orquestração",
                "max_tokens": 16384,
                "temperature": 0.3,
            },
        }

        # Task type -> starting level mapping
        self._task_level = {
            "quick": EscalationLevel.CHEAP,
            "general": EscalationLevel.CHEAP,
            "research": EscalationLevel.CHEAP,
            "coding": EscalationLevel.STANDARD,
            "creative": EscalationLevel.STANDARD,
            "planning": EscalationLevel.PREMIUM,
            "analysis": EscalationLevel.PREMIUM,
            "orchestration": EscalationLevel.REASONING,
            "reasoning": EscalationLevel.REASONING,
        }

    def _get_router(self):
        """Lazy-load the LLM router."""
        if self._router is None:
            try:
                from llm.llm_router import router as llm_router
                self._router = llm_router
            except ImportError:
                return None
        return self._router

    def get_starting_level(self, task_type: str) -> EscalationLevel:
        """Get the starting escalation level for a task type."""
        return self._task_level.get(task_type, EscalationLevel.CHEAP)

    def execute(self, messages: list, task_type: str = "general",
                agent_role: str = None, max_escalations: int = 3,
                confidence_threshold: float = None) -> EscalationResult:
        """
        Execute a chat completion with automatic escalation.
        Starts cheap, escalates if confidence is low.

        Args:
            messages: Chat messages
            task_type: Type of task
            agent_role: Agent role for backend selection
            max_escalations: Max number of escalations (0 = no escalation)
            confidence_threshold: Override default confidence threshold
        """
        threshold = confidence_threshold or self._threshold
        router = self._get_router()
        if router is None:
            return EscalationResult(
                content="", backend="none", confidence=0,
                escalated=False, error="Router not available"
            )

        start_level = self.get_starting_level(task_type)
        current_level = start_level
        attempt = 0
        error_context = ""
        reflection_context = ""

        while attempt <= max_escalations:
            attempt += 1
            level_config = self._escalation_chain[current_level]
            backends = level_config["backends"]
            max_tokens = level_config["max_tokens"]
            temperature = level_config["temperature"]

            # Try each backend at this level
            result = self._try_backends(
                router, backends, messages, task_type, agent_role,
                max_tokens, temperature, error_context, reflection_context
            )

            if result.success:
                # Check confidence
                if result.confidence >= threshold or current_level == EscalationLevel.REASONING:
                    # Good enough or already at max level
                    return self._record_result(result, current_level, attempt > 1)
                else:
                    # Low confidence - escalate
                    logger.info("[DynamicRouter] Low confidence (%.2f < %.2f), escalating %s -> %s",
                                result.confidence, threshold, current_level.value,
                                self._next_level(current_level).value)
                    error_context = f"Result had low confidence ({result.confidence:.2f}). Original result: {result.content[:200]}"
                    reflection_context = f"Previous attempt had confidence {result.confidence:.2f}. Try to improve."
            else:
                # Failed - escalate with error context
                logger.info("[DynamicRouter] Backend failed (%s), escalating %s -> %s",
                            result.error, current_level.value,
                            self._next_level(current_level).value)
                error_context = f"Previous attempt failed: {result.error}"
                reflection_context = f"Previous attempt failed. Try a different approach."

            # Escalate to next level
            next_level = self._next_level(current_level)
            if next_level is None:
                break
            current_level = next_level

        # All escalation levels exhausted
        return EscalationResult(
            content=result.content if result else "",
            backend=result.backend if result else "none",
            confidence=result.confidence if result else 0,
            escalated=True,
            escalation_level="max_exhausted",
            error=f"All {max_escalations + 1} escalation levels exhausted",
        )

    def _try_backends(self, router, backends: list, messages: list,
                      task_type: str, agent_role: str,
                      max_tokens: int, temperature: float,
                      error_context: str = "",
                      reflection_context: str = "") -> EscalationResult:
        """Try each backend at a given escalation level."""
        for backend in backends:
            if not router.available_backends.get(backend, False):
                continue

            # Build messages with error/reflection context if escalating
            augmented_messages = messages.copy()
            if error_context:
                augmented_messages.append({
                    "role": "system",
                    "content": f"## Previous Error Context\n{error_context}\n\n"
                               f"## Reflection\n{reflection_context}\n"
                               f"Please learn from the previous attempt and try a better approach."
                })

            start = time.time()
            try:
                content = router.chat(
                    messages=augmented_messages,
                    backend=backend,
                    task_type=task_type,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                latency = (time.time() - start) * 1000
                confidence = self._estimate_confidence(content)

                return EscalationResult(
                    content=content,
                    backend=backend,
                    confidence=confidence,
                    escalated=False,
                    escalation_level="",
                    latency_ms=latency,
                )
            except Exception as e:
                logger.warning("[DynamicRouter] Backend %s failed: %s", backend, e)
                continue

        return EscalationResult(
            content="", backend="none", confidence=0,
            escalated=False, error=f"No backend available at this level"
        )

    def _estimate_confidence(self, content: str) -> float:
        """
        Estimate confidence in the response quality.
        Uses heuristics (Fable 5-style confidence estimation).
        """
        if not content or len(content) < 10:
            return 0.0

        confidence = 0.5  # Base

        # Length bonus
        if len(content) > 100:
            confidence += 0.1
        if len(content) > 500:
            confidence += 0.1
        if len(content) > 2000:
            confidence += 0.05

        # Structure bonus
        if "\n" in content:
            confidence += 0.05  # Has structure
        if ":" in content:
            confidence += 0.05  # Has explanations

        # Error indicators (penalties)
        error_phrases = [
            "I don't know", "I'm not sure", "I cannot", "I'm sorry",
            "não sei", "não tenho certeza", "não posso",
            "desculpe", "não entendi", "erro", "error",
        ]
        for phrase in error_phrases:
            if phrase.lower() in content.lower():
                confidence -= 0.15

        # Truncation penalty
        if content.endswith("...") or content.endswith("…"):
            confidence -= 0.1

        # Too short penalty
        words = content.split()
        if len(words) < 5:
            confidence *= 0.5

        return max(0.0, min(1.0, confidence))

    def _next_level(self, current: EscalationLevel) -> Optional[EscalationLevel]:
        """Get the next escalation level."""
        order = [
            EscalationLevel.CHEAP,
            EscalationLevel.STANDARD,
            EscalationLevel.PREMIUM,
            EscalationLevel.REASONING,
        ]
        try:
            idx = order.index(current)
            if idx < len(order) - 1:
                return order[idx + 1]
        except ValueError:
            logger.warning("except ValueError suppressed", exc_info=True)
        return None

    def execute_with_reflection(self, task: dict, agent,
                                 max_reflections: int = 2) -> Dict:
        """
        Execute a task with Fable 5-style reflection + escalation.
        This combines reflection (try again with insight) with
        escalation (try a better model if needed).
        """
        # Try with current level first
        result = agent.receive_task(task)

        for attempt in range(max_reflections):
            if result.get("success"):
                return result

            error = result.get("error", "Unknown error")

            # Fable 5-style reflection: analyze error
            if hasattr(agent, 'think'):
                reflection = agent.think(
                    f"Task failed. Error: {error}\n"
                    f"Original task: {task.get('description', '')}\n"
                    f"Analyze and suggest correction.",
                    task_type="analysis"
                )
                task["params"]["reflection"] = reflection
                task["params"]["attempt"] = attempt + 1

            result = agent.receive_task(task)

        return result

    def _record_result(self, result: EscalationResult, level: EscalationLevel,
                       was_escalated: bool) -> EscalationResult:
        """Record stats and return the result."""
        with self._lock:
            self._stats["total_calls"] += 1
            self._stats["by_level"][level.value] = self._stats["by_level"].get(level.value, 0) + 1
            self._stats["by_backend"][result.backend] = self._stats["by_backend"].get(result.backend, 0) + 1
            if was_escalated:
                self._stats["escalated"] += 1
                result.escalated = True
            result.escalation_level = level.value

            total = self._stats["total_calls"]
            self._stats["avg_latency_ms"] = (
                (self._stats["avg_latency_ms"] * (total - 1) + result.latency_ms) / total
            )

        return result

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._stats)
            stats["escalation_rate"] = round(
                stats["escalated"] / max(stats["total_calls"], 1), 3
            )
            return stats


# ─── Singleton ───────────────────────────────────────────────

dynamic_router = DynamicRouter()