"""
╔══════════════════════════════════════════════════════════════╗
║          GPT ROUTER - Smart Model Selection Engine          ║
╚══════════════════════════════════════════════════════════════╝

Classifies input type and selects the optimal model, reasoning level,
and parameter configuration. Inspired by GPT-5 Router.
"""

import re
import time
import logging
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("router")


class TaskType(Enum):
    CHAT = "chat"
    CODE = "code"
    CREATIVE = "creative"
    ANALYSIS = "analysis"
    SEARCH = "search"
    PLANNING = "planning"
    CODING_COMPLEX = "coding_complex"
    RESEARCH = "research"
    MATH = "math"
    SUMMARIZATION = "summarization"


class ReasoningLevel(Enum):
    NONE = "none"
    STANDARD = "standard"
    HIGH = "high"
    MAX = "max"
    DEEP = "deep"


@dataclass
class ModelConfig:
    model_id: str
    reasoning_level: ReasoningLevel
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    cost_per_1k: float = 0.0
    speed_priority: str = "balanced"

    def to_dict(self) -> Dict:
        return {
            "model_id": self.model_id,
            "reasoning": self.reasoning_level.value,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }


class TaskClassifier:
    CODE_PATTERNS = [
        re.compile(r"(def |class |import |from |function |const |let |var )"),
        re.compile(r"(```\w*\n)"),
        re.compile(r"(return |if __name__|print\()"),
        re.compile(r"(#include|package |using namespace)"),
        re.compile(r"(<html|<div|<script)"),
        re.compile(r"(SELECT |INSERT |UPDATE |DELETE |CREATE TABLE)"),
        re.compile(r"(git |npm |pip |docker |kubectl )"),
    ]

    MATH_PATTERNS = [
        re.compile(r"[0-9+\-*/%=()]+"),
        re.compile(r"(integrate|derivative|sum|equation|solve)"),
        re.compile(r"(\\sum|\\int|\\frac|\\sqrt)"),
    ]

    RESEARCH_PATTERNS = [
        re.compile(r"(pesquisar|search|find|research|explore|investigate)", re.IGNORECASE),
        re.compile(r"(what is|who is|how does|why does|tell me about)", re.IGNORECASE),
        re.compile(r"(artigo|paper|article|source|reference)"),
    ]

    PLANNING_PATTERNS = [
        re.compile(r"(plano|planejar|strategy|roadmap|steps|passos)"),
        re.compile(r"(primeiro|depois|entao|finalmente|em seguida)"),
        re.compile(r"(arquitetura|architecture|design|schema)"),
    ]

    CREATIVE_PATTERNS = [
        re.compile(r"(poema|poem|story|historia|creative|criativo)"),
        re.compile(r"(escreva|write|compose|crie|create)"),
        re.compile(r"(metafora|metaphor|analogy|imagina|imagine)"),
    ]

    ANALYSIS_PATTERNS = [
        re.compile(r"(analise|analyze|compare|contrast|evaluate|review)"),
        re.compile(r"(pros|cons|vantagens|desvantagens|benefits|drawbacks)"),
        re.compile(r"(resumo|summary|synopsis|overview)"),
    ]

    CODE_HEAVY_KEYWORDS = {
        "debug", "compile", "refactor", "optimize", "implement",
        "function", "classe", "module", "api", "endpoint",
        "bug", "error", "exception", "traceback",
    }

    @classmethod
    def classify(cls, user_input: str, conversation_history: str = "") -> TaskType:
        text = user_input.lower()
        full = f"{conversation_history} {text}".lower()

        code_count = sum(1 for p in cls.CODE_PATTERNS if p.search(text))
        math_count = sum(1 for p in cls.MATH_PATTERNS if p.search(text))
        research_count = sum(1 for p in cls.RESEARCH_PATTERNS if p.search(text))
        planning_count = sum(1 for p in cls.PLANNING_PATTERNS if p.search(text))
        creative_count = sum(1 for p in cls.CREATIVE_PATTERNS if p.search(text))
        analysis_count = sum(1 for p in cls.ANALYSIS_PATTERNS if p.search(text))

        code_keywords = sum(1 for kw in cls.CODE_HEAVY_KEYWORDS if kw in text or kw in full)

        if code_count >= 3 or code_keywords >= 2:
            if len(text) > 300:
                return TaskType.CODING_COMPLEX
            return TaskType.CODE

        if math_count >= 2:
            return TaskType.MATH

        if research_count >= 2:
            return TaskType.RESEARCH

        if analysis_count >= 2:
            return TaskType.ANALYSIS

        if planning_count >= 2:
            return TaskType.PLANNING

        if creative_count >= 2:
            return TaskType.CREATIVE

        if len(text) > 200:
            return TaskType.SUMMARIZATION

        return TaskType.CHAT

    @classmethod
    def estimate_complexity(cls, user_input: str) -> float:
        length_score = min(len(user_input) / 500, 1.0)
        code_score = min(sum(1 for p in cls.CODE_PATTERNS if p.search(user_input)) / 5, 1.0)
        keyword_score = min(
            sum(1 for kw in cls.CODE_HEAVY_KEYWORDS if kw in user_input.lower()) / 5,
            1.0,
        )
        unique_words = len(set(user_input.lower().split()))
        vocab_score = min(unique_words / 100, 1.0)
        return (length_score * 0.3 + code_score * 0.3 + keyword_score * 0.2 + vocab_score * 0.2)


class Router:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._classifier = TaskClassifier()
        self._task_type_routes: Dict[TaskType, ModelConfig] = {}
        self._model_registry: Dict[str, ModelConfig] = {}
        self._route_history: List[Dict] = []
        self._max_history = 100
        self._stats = {
            "routes": 0,
            "classifications": {},
        }
        self._setup_defaults()

    def _setup_defaults(self):
        defaults = {
            TaskType.CHAT: ModelConfig("qwen3-1.7b", ReasoningLevel.NONE, 2048, 0.8, 0.9, speed_priority="fast"),
            TaskType.CODE: ModelConfig("qwen3-1.7b", ReasoningLevel.STANDARD, 4096, 0.3, 0.95, speed_priority="fast"),
            TaskType.CREATIVE: ModelConfig("qwen3-1.7b", ReasoningLevel.STANDARD, 4096, 0.9, 0.95, speed_priority="balanced"),
            TaskType.ANALYSIS: ModelConfig("qwen3-1.7b", ReasoningLevel.HIGH, 4096, 0.4, 0.9, speed_priority="balanced"),
            TaskType.SEARCH: ModelConfig("qwen3-1.7b", ReasoningLevel.STANDARD, 2048, 0.5, 0.9, speed_priority="fast"),
            TaskType.PLANNING: ModelConfig("qwen3-1.7b", ReasoningLevel.HIGH, 4096, 0.5, 0.9, speed_priority="balanced"),
            TaskType.CODING_COMPLEX: ModelConfig("qwen3-1.7b", ReasoningLevel.DEEP, 8192, 0.2, 0.95, speed_priority="thorough"),
            TaskType.RESEARCH: ModelConfig("qwen3-1.7b", ReasoningLevel.DEEP, 8192, 0.4, 0.9, speed_priority="thorough"),
            TaskType.MATH: ModelConfig("qwen3-1.7b", ReasoningLevel.HIGH, 4096, 0.2, 0.95, speed_priority="balanced"),
            TaskType.SUMMARIZATION: ModelConfig("qwen3-1.7b", ReasoningLevel.STANDARD, 2048, 0.4, 0.9, speed_priority="fast"),
        }

        for task_type, config in defaults.items():
            self._task_type_routes[task_type] = config
            self._model_registry[f"{task_type.value}_{config.model_id}"] = config
            self._stats["classifications"][task_type.value] = 0

    def route(self, user_input: str, conversation_history: str = "") -> ModelConfig:
        task_type = self._classifier.classify(user_input, conversation_history)
        complexity = self._classifier.estimate_complexity(user_input)

        config = self._task_type_routes.get(task_type, self._task_type_routes[TaskType.CHAT])

        if task_type in (TaskType.CHAT, TaskType.SUMMARIZATION):
            if len(user_input) < 50 and complexity < 0.3:
                config = ModelConfig(config.model_id, ReasoningLevel.NONE, config.max_tokens, 0.8, 0.9)
            elif complexity > 0.6:
                config = ModelConfig(config.model_id, ReasoningLevel.STANDARD, config.max_tokens, 0.6, 0.9)

        self._route_history.append({
            "input_length": len(user_input),
            "task_type": task_type.value,
            "complexity": round(complexity, 3),
            "model": config.model_id,
            "reasoning": config.reasoning_level.value,
            "timestamp": time.time(),
        })
        if len(self._route_history) > self._max_history:
            self._route_history.pop(0)

        self._stats["routes"] += 1
        self._stats["classifications"][task_type.value] = (
            self._stats["classifications"].get(task_type.value, 0) + 1
        )

        logger.debug(
            "Rota: %s -> %s (complexidade=%.2f, razao=%s)",
            task_type.value, config.model_id, complexity, config.reasoning_level.value,
        )
        return config

    def route_raw(self, user_input: str, history: str = "") -> Tuple[TaskType, ModelConfig]:
        task_type = self._classifier.classify(user_input, history)
        config = self.route(user_input, history)
        return task_type, config

    def set_model_for_task(self, task_type: TaskType, model_config: ModelConfig):
        self._task_type_routes[task_type] = model_config
        self._model_registry[f"{task_type.value}_{model_config.model_id}"] = model_config

    def get_route_history(self, limit: int = 10) -> List[Dict]:
        return self._route_history[-limit:]

    def get_stats(self) -> Dict:
        return dict(self._stats)

    def get_reasoning_level(self, task_type: TaskType) -> ReasoningLevel:
        config = self._task_type_routes.get(task_type)
        return config.reasoning_level if config else ReasoningLevel.STANDARD


router = Router()