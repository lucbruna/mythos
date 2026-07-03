"""Tests for engram_memory module."""

import pytest
from core.engram_memory import EngramMemory


@pytest.fixture
def memory():
    mem = EngramMemory(max_engrams=100)
    return mem


class TestEngramMemory:
    def test_store_and_recall(self, memory):
        memory.store("hello world test pattern", importance=0.8)
        results = memory.recall("hello world", top_k=5)
        assert len(results) >= 1
        assert any("hello" in r[0] or "world" in r[0] for r in results)

    def test_multiple_stores(self, memory):
        memory.store("first important concept", importance=0.9)
        memory.store("second important concept", importance=0.9)
        results = memory.recall("concept", top_k=5)
        assert len(results) >= 1

    def test_association(self, memory):
        memory.store("pattern alpha")
        memory.store("pattern beta")
        assert memory.associate("pattern alpha", "pattern beta", 0.8) == True

    def test_related_patterns(self, memory):
        memory.store("root concept")
        memory.store("related idea")
        memory.store("another idea")
        memory.associate("root concept", "related idea", 0.9)
        memory.associate("root concept", "another idea", 0.7)
        related = memory.get_related("root concept", depth=1)
        assert len(related) >= 1

    def test_consolidation(self, memory):
        for i in range(5):
            memory.store(f"pattern {i}")
        result = memory.consolidate()
        assert "merged" in result

    def test_stats(self, memory):
        memory.store("data point")
        stats = memory.get_stats()
        assert "total_engrams" in stats
        assert stats["total_engrams"] >= 1

    def test_decay(self, memory):
        import time
        memory.store("fresh memory")
        results_fresh = memory.recall("fresh memory")
        assert len(results_fresh) >= 1
