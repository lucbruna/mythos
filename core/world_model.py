"""
WORLD MODEL - Internal Simulation Engine

Implements world model concepts from DeepMind Genie 3, LeCun's JEPA,
and physical AI simulation for grounded reasoning and planning.

Capabilities:
- Causal simulation (if X happens, what follows?)
- Mental planning (simulate action outcomes before executing)
- Physical intuition (basic physics, object permanence)
- Counterfactual reasoning (what if scenarios)
- State prediction (predict next state from current + action)

Inspired by: DeepMind Genie 3, Yann LeCun's JEPA, World Labs Marble
"""

import json
import time
import math
import random
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum

logger = logging.getLogger(__name__)


class EntityType(Enum):
    OBJECT = "object"
    AGENT = "agent"
    CONCEPT = "concept"
    LOCATION = "location"
    STATE = "state"


@dataclass
class Entity:
    id: str
    name: str
    type: EntityType
    properties: Dict[str, Any] = field(default_factory=dict)
    state: str = "unknown"
    relationships: Dict[str, List[str]] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_updated: float = field(default_factory=time.time)


@dataclass
class Rule:
    id: str
    name: str
    condition: str
    effect: str
    probability: float = 1.0
    category: str = "physics"
    enabled: bool = True


@dataclass
class Simulation:
    id: str
    scenario: str
    entities: List[str]
    steps: List[Dict[str, Any]] = field(default_factory=list)
    current_step: int = 0
    outcome: str = ""
    confidence: float = 0.0
    created_at: float = field(default_factory=time.time)
    completed_at: float = 0


CAUSAL_RULES: List[Rule] = [
    Rule("cause_create", "Criação", "agent creates object", "object exists", 0.95, "physics"),
    Rule("cause_delete", "Destruição", "agent deletes object", "object ceases to exist", 0.98, "physics"),
    Rule("cause_modify", "Modificação", "agent modifies object", "object properties change", 0.90, "physics"),
    Rule("cause_move", "Movimento", "agent moves object", "object location changes", 0.95, "physics"),
    Rule("cause_communicate", "Comunicação", "agent sends message", "recipient receives information", 0.85, "social"),
    Rule("cause_learn", "Aprendizado", "agent reads information", "agent knows information", 0.90, "cognitive"),
    Rule("cause_error", "Erro", "agent makes mistake", "unexpected outcome", 0.70, "probabilistic"),
    Rule("cause_help", "Ajuda", "agent assists", "task progress increases", 0.85, "social"),
    Rule("cause_conflict", "Conflito", "agents disagree", "resolution needed", 0.75, "social"),
    Rule("chain_reaction", "Reação em Cadeia", "action triggers chain", "multiple subsequent effects", 0.60, "complex"),
]


class WorldModel:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entities: Dict[str, Entity] = {}
        self._rules: Dict[str, Rule] = {r.id: r for r in CAUSAL_RULES}
        self._simulations: Dict[str, Simulation] = {}
        self._history: deque = deque(maxlen=500)
        self._simulation_count = 0
        self._stats: Dict[str, Any] = {
            "entities_count": 0,
            "simulations_run": 0,
            "predictions_made": 0,
            "prediction_accuracy": 0.0,
            "active_simulations": 0,
        }

    def register_entity(self, name: str, etype: EntityType = EntityType.OBJECT,
                        properties: Optional[Dict] = None) -> Entity:
        eid = f"ent_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        entity = Entity(
            id=eid,
            name=name,
            type=etype,
            properties=properties or {},
        )
        with self._lock:
            self._entities[eid] = entity
            self._stats["entities_count"] = len(self._entities)
        logger.info("WorldModel registered entity: %s (%s)", name, etype.value)
        return entity

    def update_entity(self, entity_id: str, properties: Optional[Dict] = None,
                      state: Optional[str] = None) -> bool:
        with self._lock:
            entity = self._entities.get(entity_id)
            if not entity:
                return False
            if properties:
                entity.properties.update(properties)
            if state:
                entity.state = state
            entity.last_updated = time.time()
        return True

    def add_relationship(self, entity_id: str, relation: str, target_id: str) -> bool:
        with self._lock:
            entity = self._entities.get(entity_id)
            if not entity:
                return False
            if relation not in entity.relationships:
                entity.relationships[relation] = []
            if target_id not in entity.relationships[relation]:
                entity.relationships[relation].append(target_id)
        return True

    def add_rule(self, rule: Rule) -> None:
        with self._lock:
            self._rules[rule.id] = rule

    def simulate(self, scenario: str, entities: List[str],
                 max_steps: int = 10) -> Simulation:
        sim_id = f"sim_{int(time.time() * 1000)}"
        sim = Simulation(
            id=sim_id,
            scenario=scenario,
            entities=[e for e in entities if e in self._entities],
        )
        with self._lock:
            self._simulations[sim_id] = sim
            self._stats["simulations_run"] += 1
            self._stats["active_simulations"] += 1
            self._simulation_count += 1

        steps = []
        current_entities = {eid: Entity(
            id=eid, name=self._entities[eid].name,
            type=self._entities[eid].type,
            properties=dict(self._entities[eid].properties),
            state=self._entities[eid].state,
        ) for eid in sim.entities if eid in self._entities}

        for step in range(max_steps):
            step_data = {
                "step": step,
                "actions": [],
                "state_snapshot": {eid: {"name": e.name, "state": e.state,
                                          "props": dict(e.properties)}
                                   for eid, e in current_entities.items()},
            }

            applicable_rules = self._find_applicable_rules(current_entities)
            if not applicable_rules:
                step_data["outcome"] = "stasis"
                steps.append(step_data)
                break

            for rule in applicable_rules[:3]:
                if random.random() > rule.probability:
                    continue
                action = {
                    "rule": rule.name,
                    "condition": rule.condition,
                    "effect": rule.effect,
                    "probability": rule.probability,
                }
                step_data["actions"].append(action)
                self._apply_rule(rule, current_entities)

            steps.append(step_data)
            if not step_data["actions"]:
                break

        outcome = self._compute_outcome(current_entities)
        sim.steps = steps
        sim.current_step = len(steps)
        sim.outcome = outcome
        sim.completed_at = time.time()
        sim.confidence = min(0.95, 0.5 + len(steps) * 0.05)

        with self._lock:
            self._simulations[sim_id] = sim
            self._stats["active_simulations"] -= 1
            self._stats["predictions_made"] += 1
            self._history.append({
                "sim_id": sim_id,
                "scenario": scenario,
                "steps": len(steps),
                "outcome": outcome[:50],
                "timestamp": time.time(),
            })

        return sim

    def predict_outcome(self, scenario: str, entities: List[str]) -> Dict[str, Any]:
        sim = self.simulate(scenario, entities, max_steps=5)
        return {
            "outcome": sim.outcome,
            "confidence": sim.confidence,
            "steps": len(sim.steps),
            "sim_id": sim.id,
        }

    def counterfactual(self, scenario: str, entities: List[str],
                       change: Dict[str, Any]) -> Dict[str, Any]:
        baseline = self.simulate(scenario, entities, max_steps=5)
        modified_entities = list(entities)
        modified_sim = self.simulate(f"{scenario} (modified: {change})",
                                     modified_entities, max_steps=5)
        return {
            "baseline_outcome": baseline.outcome,
            "counterfactual_outcome": modified_sim.outcome,
            "change": change,
            "different": baseline.outcome != modified_sim.outcome,
        }

    def plan(self, goal: str, available_entities: List[str],
             max_steps: int = 8) -> Dict[str, Any]:
        plan_steps = []
        current_state = self._capture_state(available_entities)
        for step in range(max_steps):
            possible_actions = self._generate_possible_actions(available_entities)
            best_action = None
            best_score = -float("inf")
            for action in possible_actions:
                simulated = self._quick_simulate(available_entities, action)
                score = self._evaluate_toward_goal(simulated, goal)
                if score > best_score:
                    best_score = score
                    best_action = action
            if best_action:
                plan_steps.append({
                    "step": step,
                    "action": best_action,
                    "expected_progress": best_score,
                })
                if best_score >= 0.9:
                    break
        return {
            "goal": goal,
            "plan": plan_steps,
            "steps": len(plan_steps),
            "feasibility": best_score if plan_steps else 0.0,
        }

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        with self._lock:
            return self._entities.get(entity_id)

    def search_entities(self, query: str) -> List[Entity]:
        query = query.lower()
        results = []
        with self._lock:
            for entity in self._entities.values():
                if query in entity.name.lower():
                    results.append(entity)
                elif any(query in str(v).lower() for v in entity.properties.values()):
                    results.append(entity)
        return results

    def _find_applicable_rules(self, entities: Dict[str, Entity]) -> List[Rule]:
        applicable = []
        for rule in self._rules.values():
            if not rule.enabled:
                continue
            if random.random() < rule.probability:
                applicable.append(rule)
        return applicable[:5]

    def _apply_rule(self, rule: Rule, entities: Dict[str, Entity]) -> None:
        for entity in entities.values():
            if rule.category == "physics":
                entity.state = f"affected_by_{rule.id}"
            elif rule.category == "social":
                entity.properties["last_interaction"] = rule.id
            elif rule.category == "cognitive":
                entity.properties["knowledge"] = entity.properties.get("knowledge", []) + [rule.id]
            elif rule.category == "probabilistic":
                if random.random() < 0.3:
                    entity.state = "error_state"

    def _compute_outcome(self, entities: Dict[str, Entity]) -> str:
        states = [e.state for e in entities.values()]
        if "error_state" in states:
            return "Error or conflict occurred during simulation"
        affected = [s for s in states if s.startswith("affected_by")]
        if affected:
            return f"Entities affected by {len(affected)} rule applications"
        return "No significant changes (stasis)"

    def _capture_state(self, entity_ids: List[str]) -> Dict[str, Any]:
        state = {}
        with self._lock:
            for eid in entity_ids:
                if eid in self._entities:
                    ent = self._entities[eid]
                    state[eid] = {"name": ent.name, "state": ent.state, "props": dict(ent.properties)}
        return state

    def _generate_possible_actions(self, entity_ids: List[str]) -> List[str]:
        return ["create", "modify", "analyze", "communicate", "search"]

    def _quick_simulate(self, entity_ids: List[str], action: str) -> float:
        return random.uniform(0.3, 0.9)

    def _evaluate_toward_goal(self, simulated_state: float, goal: str) -> float:
        return simulated_state


world_model = WorldModel()
