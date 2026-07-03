"""
╔══════════════════════════════════════════════════════════════╗
║   ADAPTIVE REASONING EFFORT - Dynamic Compute Adjustment    ║
║                                                              ║
║ Inspired by Claude's Adaptive Reasoning (standard→high→max): ║
║ - Classifies task complexity in real-time                    ║
║ - Adjusts max_tokens, temperature, tool count, etc.         ║
║ - Simple tasks → fast, cheap response                        ║
║ - Complex tasks → deep reasoning, more tools, higher tokens  ║
╚══════════════════════════════════════════════════════════════╝
"""

import re
import logging
import threading
from typing import Dict, Optional
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ReasoningLevel(Enum):
    MINIMAL = "minimal"    # Greetings, simple facts
    STANDARD = "standard"  # Normal questions, explanations
    HIGH = "high"          # Complex reasoning, multi-step tasks
    MAX = "max"            # Critical tasks, deep analysis


@dataclass
class ReasoningProfile:
    """Compute parameters for a given reasoning level."""
    level: ReasoningLevel
    max_tokens: int
    temperature: float
    max_tool_rounds: int
    max_tools: int
    use_rag: bool
    use_episodic_memory: bool
    use_verification: bool
    timeout_seconds: float
    max_iterations: int = 3  # Max thinking/tool loop iterations
    max_corrections: int = 2  # Max error correction attempts


# ─── Predefined Profiles ─────────────────────────────────────

PROFILES = {
    ReasoningLevel.MINIMAL: ReasoningProfile(
        level=ReasoningLevel.MINIMAL,
        max_tokens=128,
        temperature=0.5,
        max_tool_rounds=0,
        max_tools=0,
        use_rag=False,
        use_episodic_memory=False,
        use_verification=False,
        timeout_seconds=10,
        max_iterations=1,
        max_corrections=0,
    ),
    ReasoningLevel.STANDARD: ReasoningProfile(
        level=ReasoningLevel.STANDARD,
        max_tokens=1024,
        temperature=0.7,
        max_tool_rounds=2,
        max_tools=5,
        use_rag=True,
        use_episodic_memory=True,
        use_verification=False,
        timeout_seconds=30,
        max_iterations=3,
        max_corrections=2,
    ),
    ReasoningLevel.HIGH: ReasoningProfile(
        level=ReasoningLevel.HIGH,
        max_tokens=2048,
        temperature=0.7,
        max_tool_rounds=3,
        max_tools=8,
        use_rag=True,
        use_episodic_memory=True,
        use_verification=True,
        timeout_seconds=60,
        max_iterations=5,
        max_corrections=3,
    ),
    ReasoningLevel.MAX: ReasoningProfile(
        level=ReasoningLevel.MAX,
        max_tokens=4096,
        temperature=0.6,
        max_tool_rounds=5,
        max_tools=10,
        use_rag=True,
        use_episodic_memory=True,
        use_verification=True,
        timeout_seconds=120,
        max_iterations=8,
        max_corrections=5,
    ),
}


# ─── Complexity Signals ──────────────────────────────────────

COMPLEXITY_KEYWORDS = {
    ReasoningLevel.MINIMAL: [
        r'\b(oi|ola|hello|hi|hey|bom dia|boa tarde|boa noite)\b',
        r'\b(obrigado|valeu|ok|blz|beleza)\b',
        r'\b(qual.*hora|que horas|data)\b',
    ],
    ReasoningLevel.HIGH: [
        r'\b(analise|analyse|compare|contraste|avaliere?|avalie)\b',
        r'\b(implemente|implement|desenvolva|develop|construa|build)\b',
        r'\b(debug|debuque|corrija|fix|refatore|refactor)\b',
        r'\b(explique.*por.*que|why.*does|por.*que.*acontece)\b',
        r'\b(passo.*a.*passo|step.*by.*step|tutorial|guia)\b',
        r'\b(arquitetura|architecture|design.*pattern|padrao.*de.*projeto)\b',
        r'\b(multi.*file|multipl.*pagina|projeto.*inteiro|full.*project)\b',
    ],
    ReasoningLevel.MAX: [
        r'\b(clone.*completo|full.*clone|recrie.*todo|rebuild.*entire)\b',
        r'\b(sistema.*completo|complete.*system|plano.*detalhado|detailed.*plan)\b',
        r'\b(otimize|optimize|performance.*critical|producao|production)\b',
        r'\b(seguranca|security|auditoria|audit|vulnerabilidade|vulnerability)\b',
        r'\b(migracao|migration|refatoracao.*massiva|large.*refactor)\b',
    ],
}


class AdaptiveReasoning:
    """
    Dynamically adjusts compute parameters based on task complexity.
    
    Instead of using the same max_tokens/temperature/tool_count for
    everything, this system:
    1. Analyzes the user's request for complexity signals
    2. Selects the appropriate reasoning level
    3. Returns optimized parameters for that level
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = {
            "total_classifications": 0,
            "by_level": {level.value: 0 for level in ReasoningLevel},
        }

    def classify(self, task: str, task_type: str = None) -> ReasoningLevel:
        """
        Classify task complexity and return appropriate reasoning level.
        
        Args:
            task: The user's task description
            task_type: Pre-classified task type (coding, creative, etc.)
            
        Returns:
            ReasoningLevel enum value
        """
        task_lower = task.lower()
        task_len = len(task)
        
        # Score-based classification
        score = 0
        
        # Signal 1: Task length (longer = more complex)
        if task_len > 500:
            score += 3
        elif task_len > 200:
            score += 2
        elif task_len > 50:
            score += 1
        
        # Signal 2: Keyword matching
        for level, patterns in COMPLEXITY_KEYWORDS.items():
            for pattern in patterns:
                if re.search(pattern, task_lower):
                    if level == ReasoningLevel.HIGH:
                        score += 2
                    elif level == ReasoningLevel.MAX:
                        score += 4
                    elif level == ReasoningLevel.MINIMAL:
                        score -= 2
        
        # Signal 3: Task type influence
        if task_type:
            if task_type in ("coding", "analysis", "planning"):
                score += 2
            elif task_type in ("creative", "research"):
                score += 1
            elif task_type == "general":
                score -= 1
        
        # Signal 4: Multi-step indicators
        step_indicators = [
            'primeiro', 'depois', 'entao', 'finalmente',
            'step 1', 'step 2', 'first', 'then', 'finally',
            '1.', '2.', '3.',
        ]
        if any(ind in task_lower for ind in step_indicators):
            score += 2
        
        # Signal 5: Code blocks indicate complexity
        if '```' in task:
            score += 1
        
        # Determine level from score
        if score <= -1:
            level = ReasoningLevel.MINIMAL
        elif score <= 2:
            level = ReasoningLevel.STANDARD
        elif score <= 5:
            level = ReasoningLevel.HIGH
        else:
            level = ReasoningLevel.MAX
        
        # Update stats
        with self._lock:
            self._stats["total_classifications"] += 1
            self._stats["by_level"][level.value] += 1
        
        logger.debug(
            "Task classified as %s (score=%d, len=%d, type=%s)",
            level.value, score, task_len, task_type,
        )
        
        return level

    def get_profile(self, task: str, task_type: str = None) -> ReasoningProfile:
        """
        Get the optimal compute profile for a task.
        
        Returns:
            ReasoningProfile with tuned parameters
        """
        level = self.classify(task, task_type)
        return PROFILES[level]

    def get_params(self, task: str, task_type: str = None) -> Dict:
        """
        Get compute parameters as a dict for easy injection.
        
        Returns:
            Dict with max_tokens, temperature, max_tool_rounds, etc.
        """
        profile = self.get_profile(task, task_type)
        return {
            "reasoning_level": profile.level.value,
            "max_tokens": profile.max_tokens,
            "temperature": profile.temperature,
            "max_tool_rounds": profile.max_tool_rounds,
            "max_tools": profile.max_tools,
            "use_rag": profile.use_rag,
            "use_episodic_memory": profile.use_episodic_memory,
            "use_verification": profile.use_verification,
            "timeout_seconds": profile.timeout_seconds,
            "max_iterations": profile.max_iterations,
            "max_corrections": profile.max_corrections,
        }

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


# Singleton
adaptive_reasoning = AdaptiveReasoning()