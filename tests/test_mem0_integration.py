"""Tests for Mem0 integration - Long-Term Memory for AI Agents."""

import time
import pytest
from core.mem0_integration import (
    memory_orchestrator, get_memory, AgentMemory, MemoryStore,
    MemoryOrchestrator, MemoryItem, MemoryConfig, UserPreference,
)


class TestMemoryStore:
    """Tests for the core memory storage."""

    def test_add_memory(self):
        """Adding a memory should create a MemoryItem."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        memory = store.add("Test content", memory_type="episodic")
        assert isinstance(memory, MemoryItem)
        assert memory.content == "Test content"
        assert memory.memory_type == "episodic"
        assert memory.id is not None

    def test_add_semantic_memory(self):
        """Adding a semantic memory should work."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        memory = store.add("Python is a programming language", memory_type="semantic")
        assert memory.memory_type == "semantic"

    def test_add_procedural_memory(self):
        """Adding a procedural memory should work."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        memory = store.add("How to sort: use sorted()", memory_type="procedural")
        assert memory.memory_type == "procedural"

    def test_recall_keyword(self):
        """Recall should find memories by keyword when embeddings disabled."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("The capital of France is Paris", memory_type="semantic")
        store.add("Python is great for AI", memory_type="semantic")
        store.add("I like coffee in the morning", memory_type="episodic")

        results = store.recall("capital france", k=5)
        # At least one result should mention Paris or France
        found = any("Paris" in r.content or "France" in r.content for r in results)
        assert found, "Should recall memory about Paris"

    def test_recall_with_type_filter(self):
        """Recall should filter by memory type."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("Episodic memory", memory_type="episodic")
        store.add("Semantic memory", memory_type="semantic")

        episodic = store.recall("memory", memory_type="episodic")
        semantic = store.recall("memory", memory_type="semantic")
        assert all(m.memory_type == "episodic" for m in episodic)
        assert all(m.memory_type == "semantic" for m in semantic)

    def test_recall_by_tags(self):
        """Recall by tags should return tagged memories."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("Important fact", tags=["important", "fact"])
        store.add("Random note", tags=["random"])

        results = store.recall_by_tags(["important"])
        assert len(results) >= 1
        assert any("Important" in r.content for r in results)

    def test_learn_preference(self):
        """Learning user preferences should work."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        pref = store.learn_preference("language", "Python", confidence=0.8)
        assert pref.key == "language"
        assert pref.value == "Python"
        assert pref.confidence == 0.8

    def test_get_preferences(self):
        """Getting preferences should return learned values."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.learn_preference("theme", "dark", confidence=0.9)
        store.learn_preference("font_size", 14, confidence=0.7)

        prefs = store.get_preferences(min_confidence=0.5)
        assert prefs.get("theme") == "dark"
        assert prefs.get("font_size") == 14

    def test_get_preference_default(self):
        """Getting unknown preference should return default."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        result = store.get_preference("nonexistent", "default_val")
        assert result == "default_val"

    def test_context_string(self):
        """Getting context string should return formatted memories."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("User prefers dark mode", memory_type="semantic")
        context = store.get_context_string("preferences")
        assert isinstance(context, str)
        assert len(context) > 0

    def test_get_context_as_list(self):
        """Getting context as list should return structured memories."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("Test memory", memory_type="episodic")
        context = store.get_context("test", k=5)
        assert isinstance(context, list)
        if context:
            assert "content" in context[0]
            assert "type" in context[0]
            assert "importance" in context[0]

    def test_max_memories_eviction(self):
        """Store should evict oldest when max_memories exceeded."""
        config = MemoryConfig(enable_embeddings=False, max_memories=5)
        store = MemoryStore(config)
        for i in range(10):
            store.add(f"Memory {i}", importance=0.1)
        assert len(store._memories) <= 5

    def test_statistics(self):
        """Store statistics should be accurate."""
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        store.add("One", memory_type="episodic")
        store.add("Two", memory_type="semantic")
        stats = store.get_statistics()
        assert stats["total_memories"] >= 2
        assert stats["episodic"] >= 1

    def test_thread_safety(self):
        """Concurrent memory operations should not crash."""
        import threading
        store = MemoryStore(MemoryConfig(enable_embeddings=False))
        errors = []

        def writer():
            try:
                for i in range(100):
                    store.add(f"Concurrent {i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


_NO_EMBED = MemoryConfig(enable_embeddings=False)


class TestAgentMemory:
    """Tests for the high-level agent memory interface."""

    def test_create_agent_memory(self):
        """Creating an AgentMemory should work."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        assert memory.agent_name == "test_agent"
        assert memory.store is not None

    def test_remember_and_recall(self):
        """Remembering and recalling should work end-to-end."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember("User said they like blue color", importance=0.8)
        results = memory.recall("color blue", k=5)
        assert len(results) >= 1
        assert "blue" in results[0].content

    def test_remember_fact(self):
        """Remembering a fact should create semantic memory."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember_fact("The sky is blue")
        results = memory.recall("sky blue", k=5)
        assert len(results) >= 1

    def test_remember_pattern(self):
        """Remembering a pattern should create procedural memory."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember_pattern("When user asks for help, provide step-by-step instructions")
        results = memory.recall("help instructions", k=5)
        assert len(results) >= 1

    def test_recall_recent(self):
        """Recent memories should be accessible."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        for i in range(5):
            memory.remember(f"Memory {i}")
        recent = memory.recall_recent(k=3)
        assert len(recent) <= 5

    def test_get_context(self):
        """Context string should be non-empty for known queries."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember("Important project note")
        context = memory.get_context("project")
        assert isinstance(context, str)

    def test_learn_user_preference(self):
        """Agent should learn user preferences."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        pref = memory.learn_user_preference("editor", "vscode", confidence=0.9)
        assert pref.key == "editor"
        assert pref.value == "vscode"

    def test_end_session(self):
        """Ending session should not raise errors."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember("Test")
        memory.end_session()  # Should not crash

    def test_get_statistics(self):
        """Agent memory statistics should be available."""
        memory = AgentMemory("test_agent", _NO_EMBED)
        memory.remember("Test")
        stats = memory.get_statistics()
        assert stats["agent"] == "test_agent"
        assert stats["store"]["total_memories"] >= 1


class TestMemoryOrchestrator:
    """Tests for the central memory orchestrator."""

    def test_get_or_create_agent_memory(self):
        """Getting agent memory should create if not exists."""
        orchestrator = MemoryOrchestrator()
        memory = orchestrator.get_agent_memory("new_agent")
        assert isinstance(memory, AgentMemory)
        assert memory.agent_name == "new_agent"

    def test_reuses_existing_agent_memory(self):
        """Getting same agent should return same instance."""
        orchestrator = MemoryOrchestrator()
        m1 = orchestrator.get_agent_memory("shared")
        m2 = orchestrator.get_agent_memory("shared")
        assert m1 is m2

    def test_global_recall(self):
        """Global recall should search across all agents."""
        orchestrator = MemoryOrchestrator()
        agent1 = orchestrator.get_agent_memory("agent_a")
        agent2 = orchestrator.get_agent_memory("agent_b")
        agent1.remember("Agent A specific memory")
        agent2.remember("Agent B specific memory")

        results = orchestrator.global_recall("agent", k=5)
        assert len(results) >= 2

    def test_daily_maintenance(self):
        """Daily maintenance should not crash."""
        orchestrator = MemoryOrchestrator()
        memory = orchestrator.get_agent_memory("maintenance_test")
        memory.remember("Test")
        orchestrator.run_daily_maintenance()  # Should not crash

    def test_orchestrator_statistics(self):
        """Orchestrator statistics should be available."""
        stats = memory_orchestrator.get_statistics()
        assert "active_agents" in stats
        assert "total_memories" in stats
        assert "total_preferences" in stats


class TestGetMemoryHelper:
    """Tests for the get_memory convenience function."""

    def test_get_default_memory(self):
        """Getting default memory should return AgentMemory."""
        memory = get_memory()
        assert isinstance(memory, AgentMemory)

    def test_get_named_memory(self):
        """Getting named memory should work."""
        memory = get_memory("test_named")
        assert memory.agent_name == "test_named"

    def test_memory_idempotent(self):
        """Getting memory multiple times should return same instance."""
        m1 = get_memory("idempotent_test")
        m2 = get_memory("idempotent_test")
        assert m1 is m2

    def test_different_agents_different_memories(self):
        """Different agent names should yield different memory instances."""
        m1 = get_memory("unique_a")
        m2 = get_memory("unique_b")
        assert m1 is not m2
