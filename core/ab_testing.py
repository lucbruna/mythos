"""A/B testing framework for comparing model configurations."""
from __future__ import annotations

import json
import logging
import os
import random
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.getenv("MYTHOS_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
AB_TESTING_FILE = os.path.join(DATA_DIR, "ab_testing.json")


class ExperimentVariant:
    """A single variant in an A/B experiment."""

    def __init__(
        self,
        name: str,
        config: dict[str, Any],
        traffic_percent: float,
    ) -> None:
        self.name = name
        self.config = config
        self.traffic_percent = traffic_percent

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "config": self.config, "traffic_percent": self.traffic_percent}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentVariant:
        return cls(data["name"], data["config"], data["traffic_percent"])


class ABExperiment:
    """A single A/B experiment with variants and metrics."""

    def __init__(
        self,
        experiment_id: str,
        name: str,
        variants: list[ExperimentVariant],
        metric: str = "response_quality",
        active: bool = True,
    ) -> None:
        self.experiment_id = experiment_id
        self.name = name
        self.variants = variants
        self.metric = metric
        self.active = active
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.results: dict[str, list[float]] = {v.name: [] for v in variants}

    def assign_variant(self, user_id: str) -> ExperimentVariant:
        """Assign a user to a variant deterministically based on their ID."""
        rng = random.Random(f"{self.experiment_id}:{user_id}")
        roll = rng.random() * 100
        cumulative = 0.0
        for variant in self.variants:
            cumulative += variant.traffic_percent
            if roll <= cumulative:
                return variant
        return self.variants[-1]

    def record_result(self, variant_name: str, score: float) -> None:
        if variant_name in self.results:
            self.results[variant_name].append(score)

    def get_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for name, scores in self.results.items():
            if scores:
                avg = sum(scores) / len(scores)
                stats[name] = {
                    "count": len(scores),
                    "mean": round(avg, 4),
                    "min": round(min(scores), 4),
                    "max": round(max(scores), 4),
                }
            else:
                stats[name] = {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
        return stats

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "variants": [v.to_dict() for v in self.variants],
            "metric": self.metric,
            "active": self.active,
            "created_at": self.created_at,
            "results": {k: v for k, v in self.results.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ABExperiment:
        variants = [ExperimentVariant.from_dict(v) for v in data["variants"]]
        exp = cls(
            experiment_id=data["experiment_id"],
            name=data["name"],
            variants=variants,
            metric=data.get("metric", "response_quality"),
            active=data.get("active", True),
        )
        exp.created_at = data.get("created_at", exp.created_at)
        exp.results = data.get("results", {v.name: [] for v in variants})
        return exp


class ABTestingManager:
    """Manages A/B experiments for comparing model configurations."""

    def __init__(self) -> None:
        self.experiments: dict[str, ABExperiment] = {}
        self._load()

    def create_experiment(
        self,
        name: str,
        variants: list[dict[str, Any]],
        metric: str = "response_quality",
    ) -> ABExperiment:
        exp_id = str(uuid.uuid4())[:8]
        exp_variants = [ExperimentVariant.from_dict(v) for v in variants]
        exp = ABExperiment(exp_id, name, exp_variants, metric)
        self.experiments[exp_id] = exp
        self._save()
        logger.info("Created A/B experiment '%s' (%s) with %d variants", name, exp_id, len(variants))
        return exp

    def get_experiment(self, experiment_id: str) -> Optional[ABExperiment]:
        return self.experiments.get(experiment_id)

    def toggle_experiment(self, experiment_id: str, active: bool) -> bool:
        exp = self.experiments.get(experiment_id)
        if exp is None:
            return False
        exp.active = active
        self._save()
        logger.info("Experiment %s active=%s", experiment_id, active)
        return True

    def list_experiments(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.experiments.values()]

    def get_winner(self, experiment_id: str) -> Optional[str]:
        exp = self.experiments.get(experiment_id)
        if exp is None:
            return None
        stats = exp.get_stats()
        best_name = None
        best_mean = -1.0
        for name, stat in stats.items():
            if stat["count"] >= 10 and stat["mean"] > best_mean:
                best_mean = stat["mean"]
                best_name = name
        return best_name

    def _load(self) -> None:
        try:
            with open(AB_TESTING_FILE, encoding="utf-8") as f:
                data = json.load(f)
            for exp_data in data.get("experiments", []):
                exp = ABExperiment.from_dict(exp_data)
                self.experiments[exp.experiment_id] = exp
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def _save(self) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        data = {"experiments": [e.to_dict() for e in self.experiments.values()]}
        with open(AB_TESTING_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


ab_testing = ABTestingManager()
