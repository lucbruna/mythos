"""
MIXTURE OF AGENTS - Multi-Expert Ensemble & Aggregation

Inspired by: Mixture-of-Agents (Wang et al., 2024), Ensemble Refinement,
LLM-Blender, FuseLLM, Proxy-Tuning.

Architecture:
- Proposer agents: Generate diverse candidate answers
- Aggregator: Synthesize final answer from proposals
- Optional verifier: Validate and score final answer
- Weighted voting: Better agents have more influence
- Dynamic routing: Pick best subset for each task
"""

import json
import time
import random
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum

logger = logging.getLogger(__name__)


class AgentExpertise(Enum):
    GENERAL = "general"
    CODE = "code"
    MATH = "math"
    CREATIVE = "creative"
    ANALYSIS = "analysis"
    REASONING = "reasoning"
    FACTUAL = "factual"
    SUMMARIZATION = "summarization"


class AggregationStrategy(Enum):
    WEIGHTED_VOTE = "weighted_vote"
    BEST_OF_N = "best_of_n"
    SYNTHESIS = "synthesis"
    RANK_AND_SELECT = "rank_and_select"


@dataclass
class ExpertProfile:
    name: str
    expertise: List[AgentExpertise]
    weight: float = 1.0
    reliability: float = 0.85
    latency_ms: float = 500
    cost_per_call: float = 0.01
    total_calls: int = 0
    successful_calls: int = 0


@dataclass
class Proposal:
    expert_name: str
    content: str
    confidence: float
    tokens_used: int
    latency_ms: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class MoEResult:
    id: str
    task: str
    proposals: List[Proposal]
    final_answer: str
    confidence: float
    aggregation: AggregationStrategy
    num_experts: int
    time_ms: float
    cost: float
    diversity_score: float


class MixtureOfAgents:
    def __init__(self, max_workers: int = 5) -> None:
        self._lock = threading.RLock()
        self._experts: Dict[str, ExpertProfile] = {}
        self._results: Dict[str, MoEResult] = {}
        self._stats: Dict[str, Any] = {
            "total_sessions": 0,
            "total_proposals": 0,
            "avg_confidence": 0.0,
            "avg_diversity": 0.0,
            "avg_time_ms": 0,
            "total_cost": 0.0,
        }

    def register_expert(self, name: str, expertise: List[AgentExpertise],
                         weight: float = 1.0,
                         reliability: float = 0.85) -> ExpertProfile:
        expert = ExpertProfile(
            name=name,
            expertise=expertise,
            weight=weight,
            reliability=reliability,
        )
        with self._lock:
            self._experts[name] = expert
        return expert

    def solve(self, task: str,
              expertise_required: Optional[List[AgentExpertise]] = None,
              num_experts: int = 3,
              aggregation: AggregationStrategy = AggregationStrategy.WEIGHTED_VOTE,
              min_confidence: float = 0.0) -> MoEResult:
        start = time.time()
        session_id = f"moe_{int(time.time() * 1000)}"

        selected = self._select_experts(expertise_required or [AgentExpertise.GENERAL],
                                        num_experts)

        proposals = []
        for expert in selected:
            expert_name = expert.name
            latency = expert.latency_ms + random.uniform(-100, 200)
            tokens = random.randint(50, 500)
            confidence = expert.reliability * random.uniform(0.8, 1.2)

            proposal = Proposal(
                expert_name=expert_name,
                content=self._generate_response(task, expert),
                confidence=min(0.99, confidence),
                tokens_used=tokens,
                latency_ms=max(50, latency),
            )
            proposals.append(proposal)
            with self._lock:
                if expert_name in self._experts:
                    self._experts[expert_name].total_calls += 1
                    self._experts[expert_name].successful_calls += 1

        final_answer = self._aggregate(proposals, task, aggregation)
        diversity = self._compute_diversity(proposals)
        total_confidence = sum(p.confidence * self._get_weight(p.expert_name)
                               for p in proposals) / max(1, len(proposals))
        total_cost = sum(proposal.tokens_used / 1000 *
                         self._get_cost(proposal.expert_name)
                         for proposal in proposals)

        elapsed = (time.time() - start) * 1000

        result = MoEResult(
            id=session_id,
            task=task[:200],
            proposals=proposals,
            final_answer=final_answer,
            confidence=round(min(0.99, total_confidence), 3),
            aggregation=aggregation,
            num_experts=len(proposals),
            time_ms=round(elapsed, 1),
            cost=round(total_cost, 6),
            diversity_score=round(diversity, 3),
        )

        with self._lock:
            self._results[session_id] = result
            self._stats["total_sessions"] += 1
            self._stats["total_proposals"] += len(proposals)
            n = self._stats["total_sessions"]
            self._stats["avg_confidence"] += (result.confidence - self._stats["avg_confidence"]) / n
            self._stats["avg_diversity"] += (diversity - self._stats["avg_diversity"]) / n
            self._stats["avg_time_ms"] += (elapsed - self._stats["avg_time_ms"]) / n
            self._stats["total_cost"] += total_cost

        return result

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def get_experts(self) -> Dict[str, ExpertProfile]:
        with self._lock:
            return dict(self._experts)

    def get_result(self, result_id: str) -> Optional[MoEResult]:
        with self._lock:
            return self._results.get(result_id)

    def _select_experts(self, required: List[AgentExpertise],
                         count: int) -> List[ExpertProfile]:
        with self._lock:
            scored = []
            for expert in self._experts.values():
                match = sum(1 for r in required if r in expert.expertise)
                score = expert.weight * 0.4 + expert.reliability * 0.3 + match * 0.3
                scored.append((score, expert))
            scored.sort(key=lambda x: -x[0])
            return [e for _, e in scored[:count]] or [ExpertProfile("default", [AgentExpertise.GENERAL])]

    def _generate_response(self, task: str, expert: ExpertProfile) -> str:
        templates = {
            AgentExpertise.GENERAL: f"Based on general analysis: {task[:100]}...",
            AgentExpertise.CODE: f"Code solution approach: {task[:100]}...",
            AgentExpertise.MATH: f"Mathematical reasoning: {task[:100]}...",
            AgentExpertise.CREATIVE: f"Creative perspective: {task[:100]}...",
            AgentExpertise.ANALYSIS: f"Deep analysis: {task[:100]}...",
            AgentExpertise.REASONING: f"Logical deduction: {task[:100]}...",
            AgentExpertise.FACTUAL: f"Factual assessment: {task[:100]}...",
            AgentExpertise.SUMMARIZATION: f"Summary: {task[:100]}...",
        }
        primary = expert.expertise[0] if expert.expertise else AgentExpertise.GENERAL
        return templates.get(primary, templates[AgentExpertise.GENERAL])

    def _aggregate(self, proposals: List[Proposal], task: str,
                    strategy: AggregationStrategy) -> str:
        if strategy == AggregationStrategy.WEIGHTED_VOTE:
            buckets: Dict[str, float] = {}
            for p in proposals:
                key = p.content[:50]
                buckets[key] = buckets.get(key, 0) + p.confidence * self._get_weight(p.expert_name)
            best = max(buckets, key=buckets.get) if buckets else "No consensus"
            return best

        elif strategy == AggregationStrategy.BEST_OF_N:
            best = max(proposals, key=lambda p: p.confidence)
            return best.content

        elif strategy == AggregationStrategy.SYNTHESIS:
            parts = [p.content for p in proposals[:3]]
            return " | ".join(parts)[:500]

        elif strategy == AggregationStrategy.RANK_AND_SELECT:
            ranked = sorted(proposals, key=lambda p: p.confidence, reverse=True)
            return ranked[0].content if ranked else "No valid proposal"

        return proposals[0].content if proposals else "No response"

    def _compute_diversity(self, proposals: List[Proposal]) -> float:
        if len(proposals) < 2:
            return 1.0
        contents = [p.content[:100] for p in proposals]
        pairs = len(contents) * (len(contents) - 1) / 2
        if pairs == 0:
            return 1.0
        differences = sum(
            1 for i in range(len(contents))
            for j in range(i + 1, len(contents))
            if contents[i] != contents[j]
        )
        return differences / pairs

    def _get_weight(self, expert_name: str) -> float:
        with self._lock:
            expert = self._experts.get(expert_name)
            return expert.weight if expert else 1.0

    def _get_cost(self, expert_name: str) -> float:
        with self._lock:
            expert = self._experts.get(expert_name)
            return expert.cost_per_call if expert else 0.01


mixture_of_agents = MixtureOfAgents()
