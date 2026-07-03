"""
    INTELLIGENCE HUB
    Central integration point connecting all intelligence systems.
    Wires together SuperIntelligence, Self-Improving Agents, Crew orchestration,
    Memory systems, and external AI tools into one cohesive brain.

    Referencia: Claude Opus 4.7, GPT-5.5, DeepSeek V4, Gemini 3.1 Pro, Grok 4.20
"""

import time
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from collections import defaultdict

logger = logging.getLogger(__name__)

from core.super_intelligence import (
    super_intelligence, SuperIntelligenceEngine, ReasoningPattern,
    SuperIntelligenceConfig, ReasoningTrace, StatefulSession
)
from core.self_improving_agent import (
    SelfImprovingAgent, get_learning_agent, Skill
)
from core.crew_integration import (
    CrewOrchestrator, CrewAgent, CrewTask, get_crew
)


class IntelligenceHub:
    """
    Central brain that coordinates all AI capabilities.

    Arquitetura integrada (2026):
    - SuperIntelligence: multi-pattern reasoning (CoT, ToT, MCTS, Reflexion)
    - SelfImprovingAgent: continuous learning from interactions
    - CrewOrchestrator: multi-agent team coordination
    - StatefulSessions: persistent context across conversations
    - Kairos dreaming: nightly memory consolidation
    - Tool call state: tracking and optimization
    """

    def __init__(self):
        self.super = super_intelligence
        self.learning_agents: Dict[str, SelfImprovingAgent] = {}
        self.crews: Dict[str, CrewOrchestrator] = {}
        self._lock = threading.RLock()
        self._stats = defaultdict(int)
        self._start_time = time.time()

        logger.info("=" * 60)
        logger.info("INTELLIGENCE HUB INITIALIZED")
        logger.info("Patterns available: %d", len(ReasoningPattern))
        logger.info("=" * 60)

    def process(self, input_text: str,
                context: Optional[Dict] = None,
                agent_name: str = "default") -> Dict[str, Any]:
        start = time.time()
        context = context or {}

        learning_agent = get_learning_agent(agent_name)
        approach = learning_agent.suggest_approach(input_text)

        pattern = self._select_best_pattern(input_text, approach)
        trace = self.super.reason(input_text, pattern=pattern, context=context)

        crew_task = CrewTask(
            description=input_text[:100],
            agent_role=approach.get("task_type", "general"),
            context={"trace": trace.to_dict(), "approach": approach},
        )

        session = self.super.create_session()
        session.workflow_state["last_trace"] = trace.id
        session.project_context["last_task"] = input_text[:100]

        self._stats["total_processed"] += 1
        self._stats[f"pattern:{pattern.value}"] += 1

        latency = (time.time() - start) * 1000

        result = {
            "trace": trace.to_dict(),
            "pattern_used": pattern.value,
            "confidence": trace.confidence,
            "quality_score": trace.quality_score,
            "approach": approach,
            "session_id": session.session_id,
            "latency_ms": latency,
            "suggestions": self.super.suggest_improvements(input_text),
            "agent_context": learning_agent.prepare_context(input_text),
        }

        learning_agent.learn_from_interaction(
            task=input_text,
            action=pattern.value,
            result=trace.final_answer,
            success=trace.confidence > 0.7,
        )

        return result

    def _select_best_pattern(self, input_text: str,
                               approach: Dict) -> ReasoningPattern:
        task_type = approach.get("task_type", "general")

        if task_type == "coding":
            return ReasoningPattern.REACT
        elif task_type == "analysis":
            return ReasoningPattern.ADVERSARIAL_REVIEW
        elif task_type == "planning":
            return ReasoningPattern.PLAN_SOLVE
        elif task_type == "research":
            return ReasoningPattern.MULTI_AGENT_DEBATE
        elif task_type == "creative":
            return ReasoningPattern.TREE_OF_THOUGHT
        else:
            return ReasoningPattern.CHAIN_OF_THOUGHT

    def delegate_to_crew(self, task_description: str,
                          crew_name: str = "research") -> Dict:
        crew = self._get_or_create_crew(crew_name)
        if not crew.agents:
            crew.create_default_crew()

        subtasks = self._decompose_for_crew(task_description)
        result = crew.run_sequential(subtasks)
        return {
            "crew": crew_name,
            "tasks": result.tasks_completed,
            "total": result.tasks_total,
            "duration_ms": result.duration_ms,
            "results": result.results,
            "errors": result.errors,
        }

    def _get_or_create_crew(self, name: str) -> CrewOrchestrator:
        with self._lock:
            if name not in self.crews:
                self.crews[name] = get_crew(name)
            return self.crews[name]

    def _decompose_for_crew(self, task: str) -> List[str]:
        subtasks = []
        sentences = task.replace("!", ".").replace("?", ".").split(".")
        for s in sentences:
            s = s.strip()
            if len(s) > 15:
                subtasks.append(s)
        if not subtasks:
            subtasks = [task]
        return subtasks[:10]

    def consolidate_all_memories(self) -> Dict:
        """Execute Kairos dreaming across all agents."""
        logger.info("=== GLOBAL MEMORY CONSOLIDATION ===")
        result = self.super.run_kairos_dream_cycle()

        for name, agent in self.learning_agents.items():
            stats = agent.get_statistics()
            result[f"agent:{name}"] = {
                "memories": stats["episodic_memories"],
                "skills": stats["skills_learned"],
                "success_rate": stats["success_rate"],
            }

        result["total_agents"] = len(self.learning_agents)
        result["total_crews"] = len(self.crews)
        return result

    def get_system_status(self) -> Dict:
        with self._lock:
            uptime = time.time() - self._start_time
            super_stats = self.super.get_statistics()

            agent_stats = {}
            for name, agent in self.learning_agents.items():
                agent_stats[name] = agent.get_statistics()

            crew_stats = {}
            for name, crew in self.crews.items():
                crew_stats[name] = crew.get_statistics()

            return {
                "uptime_seconds": uptime,
                "uptime_hours": uptime / 3600,
                "total_processed": self._stats["total_processed"],
                "pattern_distribution": {
                    k.split(":")[1]: v
                    for k, v in self._stats.items()
                    if k.startswith("pattern:")
                },
                "super_intelligence": super_stats,
                "learning_agents": agent_stats,
                "crews": crew_stats,
                "active_sessions": len(self.super._sessions),
                "cached_reasoning": len(self.super._reasoning_cache),
            }

    def analyze_codebase(self, directory: str) -> Dict:
        """Analyze and suggest improvements for a codebase."""
        import os

        analysis = {
            "directory": directory,
            "files_analyzed": 0,
            "total_lines": 0,
            "issues_found": [],
            "suggestions": [],
            "patterns_detected": [],
        }

        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("venv", "node_modules", "__pycache__")]
            for f in files:
                if f.endswith(".py"):
                    path = os.path.join(root, f)
                    try:
                        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                            content = fh.read()
                        lines = content.split("\n")
                        analysis["files_analyzed"] += 1
                        analysis["total_lines"] += len(lines)

                        if len(lines) > 300:
                            analysis["issues_found"].append({
                                "file": path,
                                "issue": f"File too long: {len(lines)} lines (max 300)",
                                "severity": "medium",
                            })

                        for i, line in enumerate(lines, 1):
                            stripped = line.strip()
                            if "except:" in stripped and "Exception" not in stripped:
                                analysis["issues_found"].append({
                                    "file": path,
                                    "line": i,
                                    "issue": "Bare except clause without Exception type",
                                    "severity": "high",
                                })
                            if "import *" in stripped:
                                analysis["issues_found"].append({
                                    "file": path,
                                    "line": i,
                                    "issue": "Wildcard import (import *)",
                                    "severity": "medium",
                                })

                    except Exception:
                        continue

        patterns = self.super.suggest_improvements(json.dumps(analysis))
        analysis["suggestions"] = patterns
        analysis["super_analysis"] = self.super.get_statistics()

        return analysis


intelligence_hub = IntelligenceHub()
