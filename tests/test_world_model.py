"""Tests for world_model module."""

import time
import pytest
from core.world_model import WorldModel, EntityType, Rule


@pytest.fixture
def model():
    return WorldModel()


class TestWorldModel:
    def test_register_entity(self, model):
        ent = model.register_entity("test_object", EntityType.OBJECT)
        assert ent.name == "test_object"
        assert ent.type == EntityType.OBJECT

    def test_simulation(self, model):
        ent = model.register_entity("agent", EntityType.AGENT)
        sim = model.simulate("test scenario", [ent.id], max_steps=5)
        assert sim.scenario == "test scenario"
        assert len(sim.steps) > 0

    def test_prediction(self, model):
        ent = model.register_entity("target", EntityType.OBJECT)
        result = model.predict_outcome("what if?", [ent.id])
        assert "outcome" in result
        assert "confidence" in result

    def test_counterfactual(self, model):
        ent = model.register_entity("test", EntityType.OBJECT)
        result = model.counterfactual("scenario", [ent.id], {"change": "test"})
        assert "baseline_outcome" in result
        assert "counterfactual_outcome" in result

    def test_planning(self, model):
        ents = [model.register_entity(f"agent_{i}", EntityType.AGENT) for i in range(3)]
        plan = model.plan("accomplish goal", [e.id for e in ents])
        assert "plan" in plan
        assert "feasibility" in plan

    def test_search(self, model):
        model.register_entity("special_test_entity", EntityType.OBJECT)
        results = model.search_entities("special")
        assert len(results) >= 1
        assert results[0].name == "special_test_entity"

    def test_stats(self, model):
        stats = model.get_stats()
        assert "entities_count" in stats
        assert "simulations_run" in stats
