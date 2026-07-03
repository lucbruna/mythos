"""Tests for continual_learning module."""

import time
import pytest
from core.continual_learning import ContinualLearner


@pytest.fixture
def learner():
    return ContinualLearner(pattern_threshold=2)


class TestContinualLearner:
    def test_observe(self, learner):
        ex = learner.observe("test input", "test output", feedback=0.8)
        assert ex.input_text == "test input"
        assert ex.feedback == 0.8

    def test_pattern_extraction(self, learner):
        for _ in range(3):
            learner.observe("remember this pattern", "pattern response", feedback=1.0)
        patterns = learner.get_relevant_patterns("remember this")
        assert len(patterns) >= 1

    def test_preference_learning(self, learner):
        learner.observe("Prefiro estilo python para codigo", "ok", feedback=0.9)
        pref = learner.get_preference("style_estilo")
        assert pref is not None

    def test_skill_acquisition(self, learner):
        skill = learner.learn_skill("test_skill", "A test skill", ["step1", "step2"])
        assert skill.name == "test_skill"
        skills = learner.get_learned_skills()
        assert len(skills) >= 1

    def test_skill_practice(self, learner):
        skill = learner.learn_skill("practice_skill", "desc", ["step"])
        proficiency = learner.practice_skill(skill.id)
        assert proficiency > 0.3

    def test_correction(self, learner):
        ex = learner.correct("wrong input", "bad output", "good output")
        assert ex.type.name == "CORRECTION"

    def test_consolidation(self, learner):
        for i in range(5):
            learner.observe(f"input {i}", f"output {i}", feedback=0.5)
        result = learner.consolidate()
        assert "consolidated" in result
