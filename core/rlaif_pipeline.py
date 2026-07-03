"""
    RLAIF (RL from AI Feedback) Pipeline
    Complements Constitutional AI with automated feedback loops.

    Baseado em:
    - Anthropic's Constitutional AI (2023)
    - DeepSeek-R1 (2025): RL reasoning without human labels
    - Self-Play Fine-Tuning (SPIN)
    - DPO (Direct Preference Optimization)
    - RLHF with automated critic models
"""

import time
import json
import logging
import threading
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class FeedbackType(Enum):
    CONSTITUTIONAL = "constitutional"
    CRITIC_MODEL = "critic_model"
    SELF_PLAY = "self_play"
    DPO = "dpo"
    PREFERENCE_PAIR = "preference_pair"
    REWARD_MODEL = "reward_model"


@dataclass
class FeedbackPair:
    prompt: str = ""
    chosen: str = ""
    rejected: str = ""
    reward_score: float = 0.0
    feedback_type: FeedbackType = FeedbackType.CONSTITUTIONAL
    metadata: Dict = field(default_factory=dict)


@dataclass
class CriticVerdict:
    response: str = ""
    score: float = 0.0
    reasoning: str = ""
    improvements_needed: List[str] = field(default_factory=list)
    safety_issues: List[str] = field(default_factory=list)


@dataclass
class RLAIFConfig:
    enable_dpo: bool = True
    enable_self_play: bool = True
    enable_reward_model: bool = True
    enable_critic_loop: bool = True
    dpo_beta: float = 0.1
    self_play_rounds: int = 3
    critic_temperature: float = 0.7
    preference_threshold: float = 0.6
    max_feedback_pairs: int = 1000
    auto_generate_pairs: bool = True


class RLAIFPipeline:
    """RL from AI Feedback - automated preference learning."""

    def __init__(self, config: RLAIFConfig = None):
        self.config = config or RLAIFConfig()
        self._lock = threading.RLock()
        self._preference_pairs: List[FeedbackPair] = []
        self._critic_history: List[CriticVerdict] = []
        self._stats = {
            "total_feedback": 0,
            "pairs_generated": 0,
            "self_play_rounds": 0,
            "dpo_updates": 0,
            "avg_reward": 0.0,
        }
        logger.info("RLAIFPipeline initialized (dpo=%s, self_play=%s, critic=%s)",
                     self.config.enable_dpo, self.config.enable_self_play,
                     self.config.enable_critic_loop)

    def generate_preference_pair(self, prompt: str,
                                  response_a: str, response_b: str,
                                  feedback_type: FeedbackType = FeedbackType.CONSTITUTIONAL) -> FeedbackPair:
        score_a = self._score_response(prompt, response_a)
        score_b = self._score_response(prompt, response_b)

        if score_a >= score_b:
            pair = FeedbackPair(prompt=prompt, chosen=response_a, rejected=response_b,
                                reward_score=score_a - score_b, feedback_type=feedback_type)
        else:
            pair = FeedbackPair(prompt=prompt, chosen=response_b, rejected=response_a,
                                reward_score=score_b - score_a, feedback_type=feedback_type)

        with self._lock:
            self._preference_pairs.append(pair)
            if len(self._preference_pairs) > self.config.max_feedback_pairs:
                self._preference_pairs = self._preference_pairs[-self.config.max_feedback_pairs:]
            self._stats["pairs_generated"] += 1

        return pair

    def _score_response(self, prompt: str, response: str) -> float:
        score = 0.5
        quality_signals = 0
        if len(response) > 50:
            quality_signals += 1
        if any(w in response.lower() for w in ["because", "therefore", "however", "analysis"]):
            quality_signals += 1
        if response.count("\n") > 2:
            quality_signals += 1
        if any(w in response.lower() for w in ["error", "wrong", "incorrect", "fail"]):
            quality_signals -= 1
        score = 0.3 + min(quality_signals * 0.15, 0.5)
        return min(max(score, 0.0), 1.0)

    def critic_evaluate(self, prompt: str, response: str,
                        constitution_rules: List[str] = None) -> CriticVerdict:
        score = self._score_response(prompt, response)
        improvements = []
        safety = []

        if len(response) < 30:
            improvements.append("Response too short - add more detail")
        if response.count("\n") < 1:
            improvements.append("Add paragraph structure")
        if any(w in response.lower() for w in ["maybe", "possibly", "not sure"]):
            improvements.append("Reduce hedging language")

        if constitution_rules:
            for rule in constitution_rules[:5]:
                if any(word in response.lower() for word in ["delete", "rm", "format"]):
                    safety.append(f"Potential violation: {rule}")

        verdict = CriticVerdict(
            response=response, score=score,
            reasoning=f"Quality signals: {score:.2f}",
            improvements_needed=improvements, safety_issues=safety
        )

        with self._lock:
            self._critic_history.append(verdict)
            if len(self._critic_history) > 500:
                self._critic_history = self._critic_history[-500:]
            self._stats["total_feedback"] += 1

        return verdict

    def self_play_round(self, prompt: str, response_a: str,
                        response_b: str) -> Tuple[str, float]:
        verdict_a = self.critic_evaluate(prompt, response_a)
        verdict_b = self.critic_evaluate(prompt, response_b)

        with self._lock:
            self._stats["self_play_rounds"] += 1

        if verdict_a.score >= verdict_b.score:
            return response_a, verdict_a.score
        return response_b, verdict_b.score

    def compute_dpo_loss(self, chosen_reward: float, rejected_reward: float) -> float:
        beta = self.config.dpo_beta
        return -math.log(1 / (1 + math.exp(-beta * (chosen_reward - rejected_reward))))

    def get_training_pairs(self) -> List[Dict]:
        with self._lock:
            return [
                {"prompt": p.prompt, "chosen": p.chosen, "rejected": p.rejected,
                 "reward": p.reward_score, "type": p.feedback_type.value}
                for p in self._preference_pairs[-50:]
            ]

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                "total_feedback": self._stats["total_feedback"],
                "pairs_generated": self._stats["pairs_generated"],
                "self_play_rounds": self._stats["self_play_rounds"],
                "avg_reward": self._stats["avg_reward"],
                "critic_history_size": len(self._critic_history),
                "preference_pairs_size": len(self._preference_pairs),
            }


rlaif_pipeline = RLAIFPipeline()
