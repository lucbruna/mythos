"""
    SELF-IMPROVING AGENT SYSTEM
    Agents that learn, adapt, and improve autonomously.
    Inspired by Hermes Agent, Reflexion, and AutoGPT patterns.
"""

import time
import json
import logging
import threading
import os
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class Skill:
    id: str = ""
    name: str = ""
    description: str = ""
    pattern: str = ""
    success_rate: float = 0.0
    times_used: int = 0
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0
    code: str = ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "pattern": self.pattern,
            "success_rate": self.success_rate,
            "times_used": self.times_used,
            "created_at": self.created_at,
            "last_used": self.last_used,
            "code": self.code[:500],
            "tags": self.tags,
        }


@dataclass
class LearningMemory:
    episodic: List[Dict] = field(default_factory=list)
    semantic: Dict[str, Any] = field(default_factory=dict)
    procedural: List[Skill] = field(default_factory=list)
    preferences: Dict[str, Any] = field(default_factory=dict)
    patterns: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    max_episodic: int = 500
    max_procedural: int = 200


class SelfImprovingAgent:
    """
    Agent that continuously learns and improves from experience.

    Key features:
    1. Skill distillation - extracts reusable patterns from successful actions
    2. Learning loop - stores feedback and improves responses
    3. Pattern recognition - identifies recurring task patterns
    4. Preference learning - adapts to user preferences over time
    5. Procedural memory - remembers how to do things, not just facts
    """

    def __init__(self, agent_name: str = "default", data_dir: str = None):
        self.agent_name = agent_name
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "agent_memory", agent_name
        )
        os.makedirs(self.data_dir, exist_ok=True)

        self.memory = LearningMemory()
        self._lock = threading.RLock()
        self._total_interactions = 0
        self._recent_feedback: List[Dict] = []

        self._load_state()
        logger.info("SelfImprovingAgent '%s' initialized with %d skills, %d memories",
                     agent_name, len(self.memory.procedural), len(self.memory.episodic))

    def learn_from_interaction(self, task: str, action: str,
                                result: str, success: bool, feedback: str = ""):
        with self._lock:
            self._total_interactions += 1
            episode = {
                "timestamp": time.time(),
                "task": task[:200],
                "action": action[:200],
                "result": result[:200],
                "success": success,
                "feedback": feedback[:200],
                "id": hashlib.md5(f"{task}{time.time()}".encode()).hexdigest()[:8],
            }
            self.memory.episodic.append(episode)
            if len(self.memory.episodic) > self.memory.max_episodic:
                self.memory.episodic = self.memory.episodic[-self.memory.max_episodic:]

            task_type = self._classify_task(task)
            self.memory.patterns[task_type] += 1

            if success and self._is_high_quality(result):
                self._distill_skill(task, action, result, task_type)

            if feedback:
                self._learn_from_feedback(task, feedback)

            self._save_state()

    def _classify_task(self, task: str) -> str:
        task_lower = task.lower()
        if any(w in task_lower for w in ["code", "function", "class", "implement", "write"]):
            return "coding"
        if any(w in task_lower for w in ["search", "find", "lookup", "research"]):
            return "research"
        if any(w in task_lower for w in ["analyze", "review", "audit", "check"]):
            return "analysis"
        if any(w in task_lower for w in ["create", "design", "draw", "generate"]):
            return "creative"
        if any(w in task_lower for w in ["plan", "strategy", "roadmap"]):
            return "planning"
        return "general"

    def _is_high_quality(self, result: str) -> bool:
        quality_signals = 0
        if len(result) > 100:
            quality_signals += 1
        if any(marker in result for marker in ["success", "completed", "done"]):
            quality_signals += 1
        return quality_signals >= 2

    def _distill_skill(self, task: str, action: str, result: str, task_type: str):
        skill_id = hashlib.md5(f"{task}{action}".encode()).hexdigest()[:12]
        existing = [s for s in self.memory.procedural if s.id == skill_id]
        if existing:
            skill = existing[0]
            skill.times_used += 1
            skill.last_used = time.time()
            skill.success_rate = (skill.success_rate * (skill.times_used - 1) + 1.0) / skill.times_used
            return

        skill = Skill(
            id=skill_id,
            name=f"{task_type}_pattern_{len(self.memory.procedural) + 1}",
            description=f"Learned pattern from task: {task[:80]}",
            pattern=task_type,
            success_rate=1.0,
            times_used=1,
            created_at=time.time(),
            last_used=time.time(),
            code=action[:300],
            tags=[task_type, "auto_learned"],
        )
        self.memory.procedural.append(skill)
        if len(self.memory.procedural) > self.memory.max_procedural:
            self.memory.procedural.sort(key=lambda s: s.success_rate * s.times_used, reverse=True)
            self.memory.procedural = self.memory.procedural[:self.memory.max_procedural]

    def _learn_from_feedback(self, task: str, feedback: str):
        feedback_entry = {
            "timestamp": time.time(),
            "task": task[:200],
            "feedback": feedback[:200],
        }
        self._recent_feedback.append(feedback_entry)
        self._recent_feedback = self._recent_feedback[-100:]

        if "don't" in feedback.lower() or "not" in feedback.lower() or "avoid" in feedback.lower():
            self.memory.preferences[f"avoid:{task[:50]}"] = feedback[:200]
        elif "always" in feedback.lower() or "prefer" in feedback.lower():
            self.memory.preferences[f"prefer:{task[:50]}"] = feedback[:200]

    def get_relevant_skills(self, task: str, limit: int = 5) -> List[Skill]:
        task_type = self._classify_task(task)
        relevant = [s for s in self.memory.procedural if s.pattern == task_type]
        relevant.sort(key=lambda s: s.success_rate * s.times_used, reverse=True)
        return relevant[:limit]

    def get_similar_past_tasks(self, task: str, limit: int = 5) -> List[Dict]:
        task_words = set(task.lower().split())
        scored = []
        for episode in self.memory.episodic:
            episode_words = set(episode["task"].lower().split())
            overlap = len(task_words & episode_words)
            if overlap > 2:
                scored.append((overlap, episode))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    def suggest_approach(self, task: str) -> Dict:
        with self._lock:
            skills = self.get_relevant_skills(task)
            similar = self.get_similar_past_tasks(task)
            task_type = self._classify_task(task)

            suggestion = {
                "task_type": task_type,
                "similar_tasks_found": len(similar),
                "relevant_skills": len(skills),
                "best_skill": skills[0].name if skills else None,
                "past_success_rate": skills[0].success_rate if skills else 0,
                "preferences": [
                    v for k, v in self.memory.preferences.items()
                    if task_type in k or any(w in k for w in task.split()[:3])
                ],
            }

            if self._total_interactions > 0:
                recent_successes = sum(1 for e in self.memory.episodic[-50:] if e["success"])
                suggestion["recent_success_rate"] = recent_successes / min(len(self.memory.episodic[-50:]), 50)

            return suggestion

    def prepare_context(self, task: str) -> Dict:
        context = {
            "agent_name": self.agent_name,
            "total_interactions": self._total_interactions,
            "known_patterns": dict(sorted(self.memory.patterns.items(), key=lambda x: -x[1])[:10]),
            "suggested_approach": self.suggest_approach(task),
            "recent_skills": [s.to_dict() for s in self.memory.procedural[-5:]],
        }

        if self.memory.preferences:
            context["user_preferences"] = dict(list(self.memory.preferences.items())[-10:])

        return context

    def get_statistics(self) -> Dict:
        with self._lock:
            successful = sum(1 for e in self.memory.episodic if e["success"])
            total = len(self.memory.episodic)
            return {
                "agent_name": self.agent_name,
                "total_interactions": self._total_interactions,
                "episodic_memories": total,
                "success_rate": successful / max(total, 1),
                "skills_learned": len(self.memory.procedural),
                "patterns_recognized": len(self.memory.patterns),
                "preferences_stored": len(self.memory.preferences),
                "recent_feedback": len(self._recent_feedback),
                "top_patterns": dict(sorted(self.memory.patterns.items(), key=lambda x: -x[1])[:5]),
            }

    def _load_state(self):
        state_file = os.path.join(self.data_dir, "learning_state.json")
        if os.path.exists(state_file):
            try:
                with open(state_file, "r") as f:
                    data = json.load(f)
                with self._lock:
                    self._total_interactions = data.get("total_interactions", 0)
                    self.memory.preferences = data.get("preferences", {})
                    self.memory.patterns = defaultdict(int, data.get("patterns", {}))
                    self.memory.episodic = data.get("episodic", [])
                    for s_data in data.get("procedural", []):
                        skill = Skill(**{k: v for k, v in s_data.items() if k in Skill.__annotations__})
                        self.memory.procedural.append(skill)
                    self._recent_feedback = data.get("recent_feedback", [])
            except Exception as e:
                logger.error("Error loading learning state: %s", e)

    def _save_state(self):
        state_file = os.path.join(self.data_dir, "learning_state.json")
        try:
            with self._lock:
                data = {
                    "total_interactions": self._total_interactions,
                    "preferences": self.memory.preferences,
                    "patterns": dict(self.memory.patterns),
                    "episodic": self.memory.episodic[-200:],
                    "procedural": [s.to_dict() for s in self.memory.procedural[-50:]],
                    "recent_feedback": self._recent_feedback[-50:],
                    "updated_at": time.time(),
                }
            with open(state_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error("Error saving learning state: %s", e)


learning_agents: Dict[str, SelfImprovingAgent] = {}


def get_learning_agent(name: str = "default") -> SelfImprovingAgent:
    if name not in learning_agents:
        learning_agents[name] = SelfImprovingAgent(agent_name=name)
    return learning_agents[name]
