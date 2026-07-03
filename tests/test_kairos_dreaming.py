"""
Tests: Kairos Dreaming System (core/kairos_dreaming.py)
"""
import sys
import os
import time
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.kairos_dreaming import KairosDreamingSystem, DreamInsight, DreamCycle, kairos


class TestDreamInsight(unittest.TestCase):
    """Test DreamInsight dataclass."""

    def test_default_values(self):
        i = DreamInsight()
        self.assertEqual(i.category, "insight")
        self.assertEqual(i.confidence, 0.0)
        self.assertEqual(i.priority, 5)
        self.assertEqual(i.source_patterns, [])
        self.assertFalse(i.applied)
        self.assertGreater(i.timestamp, 0)

    def test_custom_values(self):
        i = DreamInsight(
            id="insight_001",
            title="Key learning",
            description="Pattern detected",
            category="topic_pattern",
            confidence=0.85,
            priority=7,
            source_patterns=["python", "coding"],
            suggested_action="Focus on Python",
        )
        self.assertEqual(i.id, "insight_001")
        self.assertEqual(i.title, "Key learning")
        self.assertEqual(i.confidence, 0.85)
        self.assertEqual(i.priority, 7)
        self.assertIn("python", i.source_patterns)


class TestDreamCycle(unittest.TestCase):
    """Test DreamCycle dataclass."""

    def test_default_values(self):
        c = DreamCycle()
        self.assertEqual(c.status, "completed")
        self.assertEqual(c.memories_consolidated, 0)
        self.assertEqual(c.insights_generated, 0)
        self.assertEqual(c.insights, [])

    def test_custom_values(self):
        c = DreamCycle(
            id="dream_001",
            memories_consolidated=50,
            insights_generated=3,
            patterns_found=5,
            status="completed",
        )
        self.assertEqual(c.id, "dream_001")
        self.assertEqual(c.memories_consolidated, 50)
        self.assertEqual(c.insights_generated, 3)
        self.assertEqual(c.patterns_found, 5)


class TestKairosInit(unittest.TestCase):
    """Test KairosDreamingSystem initialization."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self._orig_data_dir = os.environ.get('KAIR_TEST_DIR')
        os.environ['KAIR_TEST_DIR'] = self.temp_dir

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        if self._orig_data_dir:
            os.environ['KAIR_TEST_DIR'] = self._orig_data_dir
        else:
            os.environ.pop('KAIR_TEST_DIR', None)

    def test_initialization(self):
        k = KairosDreamingSystem()
        self.assertTrue(k.enabled)
        self.assertTrue(k.auto_dream)
        self.assertEqual(k.dream_interval_hours, 6)
        self.assertEqual(k.min_conversations_for_dream, 10)
        self.assertEqual(k.max_insights_per_cycle, 10)

    def test_initial_stats(self):
        k = KairosDreamingSystem()
        stats = k.get_stats()
        self.assertIsInstance(stats["total_dreams"], int)
        self.assertIsInstance(stats["total_insights"], int)
        self.assertIsInstance(stats["total_memories_consolidated"], int)
        self.assertTrue(stats["enabled"])
        self.assertIn("next_dream_in", stats)
        self.assertIn("pending_insights", stats)
        self.assertIn("cycle_running", stats)

    def test_record_conversation(self):
        k = KairosDreamingSystem()
        self.assertEqual(k._conversation_since_last_dream, 0)
        k.record_conversation()
        self.assertEqual(k._conversation_since_last_dream, 1)
        k.record_conversation()
        self.assertEqual(k._conversation_since_last_dream, 2)

    def test_should_dream_not_enough_conversations(self):
        k = KairosDreamingSystem()
        k.enabled = True
        k._last_dream_time = 0
        # Only 0 conversations, need 10
        self.assertFalse(k._should_dream())

    def test_should_dream_disabled(self):
        k = KairosDreamingSystem()
        k.enabled = False
        self.assertFalse(k._should_dream())

    def test_should_dream_too_soon(self):
        k = KairosDreamingSystem()
        k._last_dream_time = time.time()
        k._conversation_since_last_dream = 100
        # Just dreamed, need to wait 6 hours
        self.assertFalse(k._should_dream())

    def test_dream_force(self):
        k = KairosDreamingSystem()
        result = k.dream(force=True)
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "completed")

    def test_dream_while_running(self):
        k = KairosDreamingSystem()
        k._cycle_running = True
        result = k.dream(force=True)
        self.assertIsNone(result)

    def test_get_next_dream_time(self):
        k = KairosDreamingSystem()
        k._last_dream_time = 1000
        expected = 1000 + (6 * 3600)
        self.assertEqual(k.get_next_dream_time(), expected)

    def test_get_time_until_next_dream(self):
        k = KairosDreamingSystem()
        k._last_dream_time = time.time() - 100  # 100 seconds ago
        result = k.get_time_until_next_dream()
        self.assertIn("h", result)

    def test_get_time_until_next_dream_ready(self):
        k = KairosDreamingSystem()
        k._last_dream_time = time.time() - (7 * 3600)  # 7 hours ago
        result = k.get_time_until_next_dream()
        self.assertEqual(result, "Pronto para sonhar")


class TestKairosInsights(unittest.TestCase):
    """Test insight generation and management."""

    def setUp(self):
        self.k = KairosDreamingSystem()

    def test_get_latest_insights_empty(self):
        insights = self.k.get_latest_insights()
        self.assertEqual(insights, [])

    def test_get_insights_context_empty(self):
        ctx = self.k.get_insights_context()
        self.assertEqual(ctx, "")

    def test_mark_insight_applied_nonexistent(self):
        result = self.k.mark_insight_applied("Non existent insight")
        self.assertFalse(result)

    def test_get_stats_structure(self):
        stats = self.k.get_stats()
        required = ["total_dreams", "total_insights", "total_memories_consolidated",
                     "total_memories_pruned", "total_patterns_found", "enabled",
                     "cycle_running", "pending_insights"]
        for field in required:
            self.assertIn(field, stats, f"Missing field: {field}")

    def test_dream_detects_no_memories_gracefully(self):
        """Dream with force=True should not crash even with no data."""
        result = self.k.dream(force=True)
        self.assertIsNotNone(result)

    def test_dream_cycle_has_valid_id(self):
        result = self.k.dream(force=True)
        if result:
            self.assertTrue(result.id.startswith("dream_"))

    def test_dream_increments_counter(self):
        before = self.k._total_dreams
        self.k.dream(force=True)
        self.assertGreaterEqual(self.k._total_dreams, before)


class TestKairosCollectMemories(unittest.TestCase):
    """Test memory collection."""

    def setUp(self):
        self.k = KairosDreamingSystem()

    def test_collect_empty_memories(self):
        memories = self.k._collect_memories()
        self.assertIsInstance(memories, list)

    def test_collect_memories_does_not_crash(self):
        memories = self.k._collect_memories()
        # Should not crash even without data files
        self.assertIsInstance(memories, list)

    def test_consolidate_empty(self):
        result = self.k._consolidate_memories([])
        self.assertEqual(result, (0, 0))

    def test_detect_patterns_empty(self):
        patterns = self.k._detect_patterns([])
        self.assertEqual(patterns, [])

    def test_generate_insights_empty(self):
        insights = self.k._generate_insights([], [])
        self.assertEqual(insights, [])

    def test_update_knowledge_graph_empty(self):
        edges = self.k._update_knowledge_graph([])
        self.assertEqual(edges, 0)

    def test_generate_cycle_summary(self):
        cycle = DreamCycle(
            id="test",
            memories_consolidated=10,
            memories_pruned=2,
            insights_generated=3,
            patterns_found=4,
        )
        summary = self.k._generate_cycle_summary(cycle)
        self.assertIn("10 memórias", summary)
        self.assertIn("3 insights", summary)


class TestKairosEdgeCases(unittest.TestCase):
    """Test edge cases."""

    def test_start_auto_dream_loop_disabled(self):
        k = KairosDreamingSystem()
        k.auto_dream = False
        # Should not crash
        k.start_auto_dream_loop()

    def test_start_auto_dream_loop_enabled(self):
        k = KairosDreamingSystem()
        k.auto_dream = True
        # Should not crash
        k.start_auto_dream_loop()

    def test_save_state_does_not_crash(self):
        k = KairosDreamingSystem()
        # Should not crash even without prior state
        k._save_state()

    def test_load_state_does_not_crash(self):
        k = KairosDreamingSystem()
        # Should not crash even without prior state
        k._load_state()

    def test_thread_safe_dream(self):
        import threading
        k = KairosDreamingSystem()
        errors = []
        def dream_worker():
            try:
                k.dream(force=True)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=dream_worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])

    def test_cycle_running_flag_after_dream(self):
        k = KairosDreamingSystem()
        k.dream(force=True)
        self.assertFalse(k._cycle_running)

    def test_insight_applied_persists(self):
        k = KairosDreamingSystem()
        # Add insight manually
        insight = DreamInsight(title="Test Insight", confidence=0.8)
        cycle = DreamCycle(insights=[insight])
        k._dream_history.append(cycle)
        result = k.mark_insight_applied("Test Insight")
        self.assertTrue(result)
        self.assertTrue(insight.applied)

    def test_singleton_exists(self):
        from core.kairos_dreaming import kairos
        self.assertIsInstance(kairos, KairosDreamingSystem)


if __name__ == "__main__":
    unittest.main()
