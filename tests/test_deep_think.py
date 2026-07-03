"""Tests for deep_think module."""

import pytest
from core.deep_think import DeepThinkEngine, ThinkingMode


@pytest.fixture
def engine():
    return DeepThinkEngine(max_workers=4)


class TestDeepThinkEngine:
    def test_light_thinking(self, engine):
        session = engine.think("solve 2+2", ThinkingMode.LIGHT)
        assert session.query == "solve 2+2"
        assert len(session.hypotheses) >= 1

    def test_balanced_thinking(self, engine):
        session = engine.think("analyze this problem", ThinkingMode.BALANCED)
        assert len(session.hypotheses) >= 3
        assert session.confidence > 0

    def test_deep_thinking(self, engine):
        session = engine.think("complex problem", ThinkingMode.DEEP)
        assert len(session.hypotheses) >= 3
        assert session.final_answer != ""

    def test_hypothesis_evaluation(self, engine):
        session = engine.think("test", ThinkingMode.BALANCED)
        assert any(h.evaluated for h in session.hypotheses)
        assert all(h.score > 0 for h in session.hypotheses)

    def test_session_retrieval(self, engine):
        session = engine.think("retrieval test", ThinkingMode.LIGHT)
        retrieved = engine.get_session(session.id)
        assert retrieved is not None
        assert retrieved.id == session.id

    def test_stats(self, engine):
        engine.think("stats test", ThinkingMode.LIGHT)
        stats = engine.get_stats()
        assert stats["total_sessions"] >= 1
        assert stats["hypotheses_generated"] >= 1
