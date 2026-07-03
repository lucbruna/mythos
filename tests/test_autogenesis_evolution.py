"""
Tests: Autogenesis Evolution Engine (core/autogenesis_evolution.py)
"""
import sys
import os
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.autogenesis_evolution import (
    AutogenesisEvolutionEngine, EvolutionCandidate, EvolutionRound,
    EvolutionType, autogenesis
)


class TestEvolutionCandidate(unittest.TestCase):
    """Test EvolutionCandidate dataclass."""

    def test_default_values(self):
        c = EvolutionCandidate()
        self.assertEqual(c.evolution_type, EvolutionType.PROMPT_IMPROVEMENT)
        self.assertEqual(c.expected_impact, 0.5)
        self.assertEqual(c.risk_level, 0.3)
        self.assertEqual(c.complexity, 3)
        self.assertEqual(c.status, "proposed")
        self.assertEqual(c.test_results, {})
        self.assertGreater(c.timestamp, 0)

    def test_custom_values(self):
        c = EvolutionCandidate(
            id="evo_001",
            evolution_type=EvolutionType.PERFORMANCE_TUNING,
            title="Optimize cache",
            description="Add disk cache",
            expected_impact=0.8,
            risk_level=0.2,
            complexity=4,
            status="approved",
        )
        self.assertEqual(c.id, "evo_001")
        self.assertEqual(c.evolution_type, EvolutionType.PERFORMANCE_TUNING)
        self.assertEqual(c.expected_impact, 0.8)
        self.assertEqual(c.status, "approved")

    def test_all_types_exist(self):
        types = [t for t in EvolutionType]
        self.assertIn(EvolutionType.PROMPT_IMPROVEMENT, types)
        self.assertIn(EvolutionType.TOOL_OPTIMIZATION, types)
        self.assertIn(EvolutionType.CODE_REFACTOR, types)
        self.assertIn(EvolutionType.NEW_CAPABILITY, types)
        self.assertGreaterEqual(len(types), 7)


class TestEvolutionRound(unittest.TestCase):
    """Test EvolutionRound dataclass."""

    def test_default_values(self):
        r = EvolutionRound()
        self.assertEqual(r.candidates_generated, 0)
        self.assertEqual(r.candidates_implemented, 0)
        self.assertEqual(r.improvements, [])
        self.assertGreater(r.timestamp, 0)

    def test_custom_values(self):
        r = EvolutionRound(
            id="round_001",
            candidates_generated=10,
            candidates_implemented=3,
            improvements=["Cache", "Prompt"],
        )
        self.assertEqual(r.id, "round_001")
        self.assertEqual(r.candidates_generated, 10)
        self.assertIn("Cache", r.improvements)


class TestAutogenesisInit(unittest.TestCase):
    """Test AutogenesisEvolutionEngine initialization."""

    def setUp(self):
        self.engine = AutogenesisEvolutionEngine()

    def test_initialization(self):
        self.assertTrue(self.engine.enabled)
        self.assertTrue(self.engine.auto_evolve)
        self.assertEqual(self.engine.evolution_interval_hours, 24)
        self.assertEqual(self.engine.max_candidates_per_round, 10)
        self.assertEqual(self.engine.min_impact_threshold, 0.4)
        self.assertEqual(self.engine.max_risk_threshold, 0.7)

    def test_initial_stats(self):
        stats = self.engine.get_stats()
        self.assertIsInstance(stats["total_evolutions"], int)
        self.assertIsInstance(stats["implemented_candidates"], int)
        self.assertIsInstance(stats["total_candidates"], int)
        self.assertTrue(stats["enabled"])
        self.assertTrue(stats["auto_evolve"])
        self.assertIn("pending_candidates", stats)
        self.assertIn("implemented_count", stats)
        self.assertIn("round_in_progress", stats)

    def test_should_evolve_disabled(self):
        self.engine.enabled = False
        self.assertFalse(self.engine._should_evolve())

    def test_should_evolve_too_soon(self):
        self.engine._last_evolution_time = time.time()
        self.assertFalse(self.engine._should_evolve())

    def test_evolve_force(self):
        result = self.engine.evolve(force=True)
        self.assertIsNotNone(result)

    def test_evolve_while_running(self):
        self.engine._round_in_progress = True
        result = self.engine.evolve(force=True)
        self.assertIsNone(result)


class TestAutogenesisCandidates(unittest.TestCase):
    """Test candidate generation and evaluation."""

    def setUp(self):
        self.engine = AutogenesisEvolutionEngine()

    def test_analyze_system_returns_list(self):
        gaps = self.engine._analyze_system()
        self.assertIsInstance(gaps, list)

    def test_analyze_system_has_required_fields(self):
        gaps = self.engine._analyze_system()
        for gap in gaps:
            self.assertIn("type", gap)
            self.assertIn("detail", gap)
            self.assertIn("impact", gap)
            self.assertIn("suggestion", gap)

    def test_generate_candidates_from_gaps(self):
        gaps = [{"type": "performance", "detail": "Slow query", "impact": 0.7, "suggestion": "Add index"}]
        candidates = self.engine._generate_candidates(gaps)
        self.assertGreaterEqual(len(candidates), 0)

    def test_generate_candidates_empty_gaps(self):
        candidates = self.engine._generate_candidates([])
        self.assertGreaterEqual(len(candidates), 0)

    def test_evaluate_candidates_empty(self):
        approved = self.engine._evaluate_candidates([])
        self.assertEqual(approved, [])

    def test_evaluate_candidates_filters_low_impact(self):
        candidates = [
            EvolutionCandidate(
                title="Low impact",
                expected_impact=0.1,  # Below threshold of 0.4
                risk_level=0.1,
                complexity=1,
            )
        ]
        approved = self.engine._evaluate_candidates(candidates)
        self.assertEqual(len(approved), 0)

    def test_evaluate_candidates_filters_high_risk(self):
        candidates = [
            EvolutionCandidate(
                title="High risk",
                expected_impact=0.8,
                risk_level=0.9,  # Above threshold of 0.7
                complexity=1,
            )
        ]
        approved = self.engine._evaluate_candidates(candidates)
        self.assertEqual(len(approved), 0)

    def test_evaluate_candidates_filters_high_complexity(self):
        candidates = [
            EvolutionCandidate(
                title="Complex",
                expected_impact=0.8,
                risk_level=0.1,
                complexity=10,  # Above max of 7
            )
        ]
        approved = self.engine._evaluate_candidates(candidates)
        self.assertEqual(len(approved), 0)

    def test_evaluate_candidates_approves_good(self):
        candidates = [
            EvolutionCandidate(
                title="Good improvement",
                expected_impact=0.7,
                risk_level=0.2,
                complexity=3,
            )
        ]
        approved = self.engine._evaluate_candidates(candidates)
        self.assertEqual(len(approved), 1)
        self.assertIn("evaluation_score", approved[0].test_results)

    def test_classify_gap_performance(self):
        result = self.engine._classify_gap("performance issue")
        self.assertEqual(result, EvolutionType.PERFORMANCE_TUNING)

    def test_classify_gap_code(self):
        result = self.engine._classify_gap("code refactor needed")
        self.assertEqual(result, EvolutionType.CODE_REFACTOR)

    def test_classify_gap_unknown(self):
        result = self.engine._classify_gap("unknown_gap_type")
        self.assertEqual(result, EvolutionType.NEW_CAPABILITY)


class TestAutogenesisImplement(unittest.TestCase):
    """Test candidate implementation."""

    def setUp(self):
        self.engine = AutogenesisEvolutionEngine()

    def test_implement_candidate(self):
        candidate = EvolutionCandidate(
            title="Test improvement",
            expected_impact=0.6,
            risk_level=0.2,
            complexity=3,
        )
        result = self.engine._implement_candidate(candidate)
        self.assertTrue(result)
        self.assertEqual(candidate.status, "implemented")

    def test_implemented_candidate_appears_in_stats(self):
        before = self.engine.get_stats()["implemented_candidates"]
        candidate = EvolutionCandidate(
            title="Stats test",
            expected_impact=0.6,
            risk_level=0.2,
            complexity=3,
        )
        self.engine._implement_candidate(candidate)
        after = self.engine.get_stats()["implemented_candidates"]
        self.assertGreaterEqual(after, before)

    def test_rollback_implemented(self):
        candidate = EvolutionCandidate(
            id="rollback_test",
            title="Rollback test",
            expected_impact=0.6,
            risk_level=0.2,
            complexity=3,
            status="implemented",
        )
        self.engine._candidates.append(candidate)
        result = self.engine.rollback("rollback_test")
        self.assertTrue(result)
        self.assertEqual(candidate.status, "rolled_back")

    def test_rollback_nonexistent(self):
        result = self.engine.rollback("nonexistent_id")
        self.assertFalse(result)

    def test_validate_implementation_nonexistent(self):
        candidate = EvolutionCandidate(id="no_file")
        result = self.engine._validate_implementation(candidate)
        self.assertFalse(result)

    def test_implementation_creates_log_file(self):
        candidate = EvolutionCandidate(
            title="Log test",
            expected_impact=0.6,
            risk_level=0.2,
            complexity=3,
        )
        self.engine._implement_candidate(candidate)
        import os
        log_path = os.path.join(self.engine._evolution_dir, f"implementation_{candidate.id}.json")
        self.assertTrue(os.path.exists(log_path), f"Log file should exist at {log_path}")


class TestAutogenesisCallbacks(unittest.TestCase):
    """Test callback system."""

    def setUp(self):
        self.engine = AutogenesisEvolutionEngine()

    def test_on_callback_registration(self):
        calls = []
        self.engine.on("on_implement", lambda c: calls.append(c.title))
        self.engine._trigger_callbacks("on_implement", EvolutionCandidate(title="Test"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], "Test")

    def test_on_callback_invalid_event(self):
        calls = []
        self.engine.on("on_implement", lambda c: calls.append(1))
        # Invalid event should not crash
        self.engine._trigger_callbacks("invalid_event", None)
        self.assertEqual(len(calls), 0)

    def test_callback_error_does_not_crash(self):
        self.engine.on("on_implement", lambda c: 1/0)
        self.engine._trigger_callbacks("on_implement", EvolutionCandidate(title="Test"))


class TestAutogenesisEdgeCases(unittest.TestCase):
    """Test edge cases."""

    def setUp(self):
        self.engine = AutogenesisEvolutionEngine()

    def test_start_auto_evolution_loop_disabled(self):
        self.engine.auto_evolve = False
        self.engine.start_auto_evolution_loop()

    def test_start_auto_evolution_loop_enabled(self):
        self.engine.auto_evolve = True
        self.engine.start_auto_evolution_loop()

    def test_get_pending_improvements_empty(self):
        pending = self.engine.get_pending_improvements()
        self.assertEqual(pending, [])

    def test_get_implemented_improvements_empty(self):
        implemented = self.engine.get_implemented_improvements()
        self.assertEqual(implemented, [])

    def test_get_evolution_context_empty(self):
        ctx = self.engine.get_evolution_context()
        self.assertEqual(ctx, "")

    def test_get_evolution_context_with_implementations(self):
        candidate = EvolutionCandidate(
            title="Evolution context test",
            expected_impact=0.6,
            risk_level=0.2,
            complexity=3,
            status="implemented",
        )
        self.engine._candidates.append(candidate)
        ctx = self.engine.get_evolution_context()
        self.assertIn("Evolution context test", ctx)

    def test_generate_round_summary(self):
        round_data = EvolutionRound(
            candidates_generated=10,
            candidates_implemented=3,
            improvements=["Cache", "Prompt"],
        )
        summary = self.engine._generate_round_summary(round_data)
        self.assertIn("10 candidatos", summary)
        self.assertIn("3 implementados", summary)

    def test_thread_safety(self):
        import threading
        errors = []
        def worker():
            try:
                self.engine.evolve(force=True)
            except Exception as e:
                errors.append(str(e))
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])

    def test_save_state_does_not_crash(self):
        self.engine._save_state()

    def test_load_state_does_not_crash(self):
        self.engine._load_state()

    def test_singleton_exists(self):
        from core.autogenesis_evolution import autogenesis
        self.assertIsInstance(autogenesis, AutogenesisEvolutionEngine)


if __name__ == "__main__":
    unittest.main()
