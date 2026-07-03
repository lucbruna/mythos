"""
CONTINUAL LEARNING ENGINE - Online Learning from Interactions

Inspired by: DeepMind's Titans architecture, Hassabis continual learning vision,
Liquid AI's adaptive models, and memory-centric architectures.

Unlike traditional LLMs with frozen weights, this module enables:
- Online learning from user interactions
- Pattern extraction from conversations
- Skill acquisition without full retraining
- Adaptive behavior based on experience
- Memory consolidation without catastrophic forgetting

Architecture: Nested Learning + Titans-style memory augmentation
"""

import json
import time
import hashlib
import logging
import threading
import random
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
import math

logger = logging.getLogger(__name__)


class LearningType(Enum):
    PATTERN = "pattern"
    PREFERENCE = "preference"
    SKILL = "skill"
    KNOWLEDGE = "knowledge"
    BEHAVIOR = "behavior"
    CORRECTION = "correction"


@dataclass
class LearningExample:
    id: str
    type: LearningType
    input_text: str
    output_text: str
    feedback: float
    context: Dict[str, Any] = field(default_factory=dict)
    source: str = "interaction"
    confidence: float = 0.5
    weight: float = 1.0
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    last_accessed: float = 0
    consolidated: bool = False


@dataclass
class Pattern:
    id: str
    trigger: str
    response: str
    type: str
    strength: float = 0.5
    occurrences: int = 1
    last_observed: float = field(default_factory=time.time)
    category: str = "general"


@dataclass
class Skill:
    id: str
    name: str
    description: str
    procedure: List[str]
    proficiency: float = 0.3
    practice_count: int = 0
    source: str = "acquired"
    created_at: float = field(default_factory=time.time)


@dataclass
class UserPreference:
    key: str
    value: Any
    confidence: float = 0.5
    source: str = "observed"
    updated_at: float = field(default_factory=time.time)
    override_count: int = 0


class ContinualLearner:
    def __init__(self, consolidation_interval: int = 3600,
                 pattern_threshold: int = 3) -> None:
        self._lock = threading.Lock()
        self._examples: Dict[str, LearningExample] = {}
        self._patterns: Dict[str, Pattern] = {}
        self._skills: Dict[str, Skill] = {}
        self._preferences: Dict[str, UserPreference] = {}
        self._session_memory: deque = deque(maxlen=200)
        self._consolidation_interval = consolidation_interval
        self._pattern_threshold = pattern_threshold
        self._last_consolidation = time.time()
        self._total_interactions = 0
        self._learning_rate = 0.1
        self._stats: Dict[str, Any] = {
            "total_examples": 0,
            "total_patterns": 0,
            "total_skills": 0,
            "total_preferences": 0,
            "consolidations_run": 0,
            "learning_rate": self._learning_rate,
        }

    def observe(self, input_text: str, output_text: str,
                feedback: float = 0.0,
                context: Optional[Dict] = None,
                source: str = "interaction") -> LearningExample:
        ex_id = f"ex_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        example = LearningExample(
            id=ex_id,
            type=self._classify_interaction(input_text, output_text),
            input_text=input_text[:500],
            output_text=output_text[:500],
            feedback=feedback,
            context=context or {},
            source=source,
            weight=1.0 + abs(feedback) * 0.2,
        )
        with self._lock:
            self._examples[ex_id] = example
            self._session_memory.append(ex_id)
            self._total_interactions += 1
            self._stats["total_examples"] = len(self._examples)
            self._extract_pattern(input_text, output_text, feedback)
            if feedback > 0.5:
                self._update_preferences(input_text, output_text, feedback)
            self._maybe_consolidate()
        return example

    def get_relevant_patterns(self, input_text: str, top_k: int = 5) -> List[Pattern]:
        input_lower = input_text.lower()
        scored = []
        with self._lock:
            for pattern in self._patterns.values():
                if pattern.trigger.lower() in input_lower:
                    score = pattern.strength * (1 + 0.1 * math.log(pattern.occurrences + 1))
                    scored.append((score, pattern))
        scored.sort(key=lambda x: -x[0])
        return [p for _, p in scored[:top_k]]

    def get_relevant_examples(self, input_text: str, top_k: int = 3) -> List[LearningExample]:
        input_lower = input_text.lower()
        scored = []
        with self._lock:
            for example in self._examples.values():
                if not example.consolidated:
                    continue
                relevance = self._compute_relevance(input_lower, example)
                if relevance > 0.3:
                    example.access_count += 1
                    example.last_accessed = time.time()
                    scored.append((relevance, example))
        scored.sort(key=lambda x: -x[0])
        return [ex for _, ex in scored[:top_k]]

    def get_preference(self, key: str, default: Any = None) -> Any:
        with self._lock:
            pref = self._preferences.get(key)
            if pref and pref.confidence > 0.3:
                return pref.value
            return default

    def set_preference(self, key: str, value: Any, source: str = "explicit") -> None:
        with self._lock:
            if key in self._preferences:
                pref = self._preferences[key]
                if pref.value != value:
                    pref.override_count += 1
                pref.value = value
                pref.confidence = min(1.0, pref.confidence + 0.2)
                pref.source = source
                pref.updated_at = time.time()
            else:
                self._preferences[key] = UserPreference(
                    key=key, value=value, confidence=0.7, source=source,
                )
                self._stats["total_preferences"] = len(self._preferences)

    def learn_skill(self, name: str, description: str,
                    procedure: List[str]) -> Skill:
        skill_id = f"skill_{int(time.time() * 1000)}"
        skill = Skill(
            id=skill_id,
            name=name,
            description=description,
            procedure=procedure,
        )
        with self._lock:
            self._skills[skill_id] = skill
            self._stats["total_skills"] = len(self._skills)
        logger.info("ContinualLearner acquired new skill: %s", name)
        return skill

    def practice_skill(self, skill_id: str) -> float:
        with self._lock:
            skill = self._skills.get(skill_id)
            if not skill:
                return 0.0
            skill.practice_count += 1
            skill.proficiency = min(1.0, skill.proficiency + self._learning_rate * 0.1)
            return skill.proficiency

    def correct(self, input_text: str, wrong_output: str,
                correct_output: str) -> LearningExample:
        example = self.observe(input_text, correct_output,
                               feedback=1.0,
                               context={"correction_of": wrong_output[:100]},
                               source="correction")
        example.type = LearningType.CORRECTION
        with self._lock:
            correction_key = hashlib.md5(input_text.encode()).hexdigest()[:16]
            self._preferences[f"correction_{correction_key}"] = UserPreference(
                key=f"correction_{correction_key}",
                value={"input": input_text[:200], "correct": correct_output[:200]},
                confidence=0.9,
                source="correction",
            )
        return example

    def get_learned_skills(self, min_proficiency: float = 0.0) -> List[Skill]:
        with self._lock:
            return [s for s in self._skills.values() if s.proficiency >= min_proficiency]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            stats["patterns_learning"] = sum(
                1 for p in self._patterns.values() if p.occurrences < self._pattern_threshold
            )
            stats["patterns_mature"] = sum(
                1 for p in self._patterns.values() if p.occurrences >= self._pattern_threshold
            )
            return stats

    def consolidate(self) -> Dict[str, Any]:
        start = time.time()
        consolidated = 0
        with self._lock:
            for ex_id, example in self._examples.items():
                if not example.consolidated and example.feedback != 0:
                    if time.time() - example.timestamp > 300:
                        example.consolidated = True
                        example.weight *= 1.1
                        consolidated += 1
            for pattern in self._patterns.values():
                if pattern.occurrences >= self._pattern_threshold:
                    pattern.strength = min(1.0, pattern.strength + 0.05)
            self._stats["consolidations_run"] += 1
            self._last_consolidation = time.time()
        elapsed = time.time() - start
        logger.info("Consolidation: %d examples consolidated in %.2fs", consolidated, elapsed)
        return {"consolidated": consolidated, "elapsed": elapsed}

    def _classify_interaction(self, inp: str, out: str) -> LearningType:
        inp_lower = inp.lower()
        if any(w in inp_lower for w in ["lembre", "guarde", "memorize", "remember"]):
            return LearningType.KNOWLEDGE
        if any(w in inp_lower for w in ["prefiro", "gosto", "quero", "prefer"]):
            return LearningType.PREFERENCE
        if any(w in inp_lower for w in ["aprenda", "skill", "habilidade", "como fazer"]):
            return LearningType.SKILL
        if any(w in inp_lower for w in ["corrija", "errado", "incorreto"]):
            return LearningType.CORRECTION
        return LearningType.PATTERN

    def _extract_pattern(self, inp: str, out: str, feedback: float) -> None:
        words = inp.lower().split()
        for word in words[:5]:
            if len(word) > 3:
                pattern_key = hashlib.md5(f"{word}:{out[:30]}".encode()).hexdigest()[:16]
                if pattern_key in self._patterns:
                    pattern = self._patterns[pattern_key]
                    pattern.occurrences += 1
                    pattern.strength = min(1.0, pattern.strength + 0.1 * (1 + feedback))
                    pattern.last_observed = time.time()
                else:
                    self._patterns[pattern_key] = Pattern(
                        id=pattern_key,
                        trigger=word,
                        response=out[:100],
                        type="word_association",
                        strength=0.3 + abs(feedback) * 0.2,
                    )
        self._stats["total_patterns"] = len(self._patterns)

    def _update_preferences(self, inp: str, out: str, feedback: float) -> None:
        for keyword in ["estilo", "tom", "formato", "linguagem", "idioma", "modelo"]:
            if keyword in inp.lower():
                pref_value = out[:100]
                self._preferences[f"style_{keyword}"] = UserPreference(
                    key=f"style_{keyword}",
                    value=pref_value,
                    confidence=0.5 + feedback * 0.3,
                    source="inferred",
                )
                self._stats["total_preferences"] = len(self._preferences)

    def _compute_relevance(self, input_lower: str, example: LearningExample) -> float:
        shared = len(set(input_lower.split()) & set(example.input_text.lower().split()))
        if shared == 0:
            return 0.0
        return min(1.0, shared / max(len(input_lower.split()), 1) * 1.5)

    def _maybe_consolidate(self) -> None:
        if time.time() - self._last_consolidation > self._consolidation_interval:
            self.consolidate()
        if len(self._examples) > 1000:
            with self._lock:
                old = [eid for eid, ex in self._examples.items()
                       if ex.consolidated and time.time() - ex.timestamp > 86400 * 7
                       and ex.access_count < 3]
                for eid in old[:100]:
                    del self._examples[eid]
                self._stats["total_examples"] = len(self._examples)


continual_learner = ContinualLearner()
