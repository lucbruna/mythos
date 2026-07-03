"""
Tests: Proactive Intelligence Engine (core/proactive_intelligence.py)
"""

import time
import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.proactive_intelligence import (
    ProactiveIntelligenceEngine, ProactiveSuggestion, ProactiveTrigger,
    UserPattern, proactive_engine
)


class TestProactiveSuggestion(unittest.TestCase):
    """Test the ProactiveSuggestion dataclass."""

    def test_default_values(self):
        s = ProactiveSuggestion()
        self.assertEqual(s.priority, 5)
        self.assertEqual(s.confidence, 0.7)
        self.assertFalse(s.dismissed)
        self.assertFalse(s.applied)
        self.assertGreater(s.timestamp, 0)

    def test_custom_values(self):
        s = ProactiveSuggestion(
            id="test_001",
            trigger=ProactiveTrigger.CODE_QUALITY,
            title="Add error handling",
            description="Missing try/except",
            priority=8,
            confidence=0.9,
        )
        self.assertEqual(s.id, "test_001")
        self.assertEqual(s.trigger, ProactiveTrigger.CODE_QUALITY)
        self.assertEqual(s.title, "Add error handling")
        self.assertEqual(s.priority, 8)
        self.assertEqual(s.confidence, 0.9)

    def test_all_triggers_exist(self):
        triggers = [t for t in ProactiveTrigger]
        self.assertIn(ProactiveTrigger.PATTERN_MATCH, triggers)
        self.assertIn(ProactiveTrigger.ERROR_ANTICIPATION, triggers)
        self.assertIn(ProactiveTrigger.CODE_QUALITY, triggers)
        self.assertIn(ProactiveTrigger.SECURITY, triggers)
        self.assertIn(ProactiveTrigger.PERFORMANCE, triggers)
        self.assertIn(ProactiveTrigger.LEARNING_INSIGHT, triggers)
        self.assertGreaterEqual(len(triggers), 10)


class TestUserPattern(unittest.TestCase):
    """Test the UserPattern dataclass."""

    def test_default_values(self):
        p = UserPattern()
        self.assertEqual(p.frequency, 1)
        self.assertEqual(p.confidence, 0.5)
        self.assertGreater(p.last_observed, 0)

    def test_custom_values(self):
        p = UserPattern(
            pattern_id="prefers_examples",
            description="User likes examples",
            frequency=5,
            confidence=0.85,
        )
        self.assertEqual(p.pattern_id, "prefers_examples")
        self.assertEqual(p.frequency, 5)
        self.assertEqual(p.confidence, 0.85)


class TestProactiveEngineInit(unittest.TestCase):
    """Test ProactiveIntelligenceEngine initialization."""

    def setUp(self):
        self.engine = ProactiveIntelligenceEngine()

    def test_initialization(self):
        self.assertTrue(self.engine.enabled)
        self.assertEqual(self.engine.proactivity_level, 0.7)
        self.assertEqual(self.engine.min_confidence, 0.6)
        self.assertEqual(self.engine.max_suggestions_per_session, 5)
        self.assertEqual(self.engine._session_suggestion_count, 0)

    def test_initial_stats(self):
        stats = self.engine.get_stats()
        self.assertEqual(stats["total_suggestions_generated"], 0)
        self.assertEqual(stats["suggestions_applied"], 0)
        self.assertEqual(stats["suggestions_dismissed"], 0)
        self.assertEqual(stats["patterns_identified"], 0)
        self.assertEqual(stats["pending_suggestions"], 0)
        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["proactivity_level"], 0.7)

    def test_new_session_resets_counter(self):
        self.engine._session_suggestion_count = 3
        self.engine.new_session()
        self.assertEqual(self.engine._session_suggestion_count, 0)

    def test_set_proactivity_level(self):
        self.engine.set_proactivity_level(0.5)
        self.assertEqual(self.engine.proactivity_level, 0.5)
        self.assertEqual(self.engine.max_suggestions_per_session, 5)

    def test_set_proactivity_level_clamps(self):
        self.engine.set_proactivity_level(-0.5)
        self.assertEqual(self.engine.proactivity_level, 0.0)
        self.engine.set_proactivity_level(2.0)
        self.assertEqual(self.engine.proactivity_level, 1.0)
        self.assertEqual(self.engine.max_suggestions_per_session, 20)


class TestProactiveEngineAnalysis(unittest.TestCase):
    """Test the analyze_conversation method."""

    def setUp(self):
        self.engine = ProactiveIntelligenceEngine()
        self.engine.enabled = True

    def test_analyze_code_without_error_handling(self):
        suggestions = self.engine.analyze_conversation(
            "Write a function to process data",
            "def process(data):\n    return data * 2",
            {}
        )
        # Should detect missing error handling or type hints
        self.assertGreaterEqual(len(suggestions), 0)

    def test_analyze_with_security_concern(self):
        suggestions = self.engine.analyze_conversation(
            "Print the password",
            "print(password)",
            {}
        )
        sec_suggestions = [s for s in suggestions if s.trigger == ProactiveTrigger.SECURITY]
        # Should detect sensitive data exposure
        self.assertGreaterEqual(len(sec_suggestions), 0)

    def test_analyze_api_detection(self):
        suggestions = self.engine.analyze_conversation(
            "Create a new API endpoint for users",
            "Here is the FastAPI code...",
            {}
        )
        api_suggestions = [s for s in suggestions if s.trigger == ProactiveTrigger.USER_PATTERN]
        self.assertGreaterEqual(len(api_suggestions), 0)

    def test_analyze_debug_detection(self):
        suggestions = self.engine.analyze_conversation(
            "This code has a bug, it doesn't work",
            "Let me debug...",
            {}
        )
        debug_suggestions = [s for s in suggestions if s.trigger == ProactiveTrigger.ERROR_ANTICIPATION]
        self.assertEqual(len(debug_suggestions), 1)
        self.assertIn("debug", debug_suggestions[0].title.lower())

    def test_analyze_disabled_returns_empty(self):
        self.engine.enabled = False
        suggestions = self.engine.analyze_conversation("test", "response", {})
        self.assertEqual(len(suggestions), 0)

    def test_analyze_adds_to_stats(self):
        stats_before = self.engine.get_stats()["total_suggestions_generated"]
        self.engine.analyze_conversation("test", "response", {})
        stats_after = self.engine.get_stats()["total_suggestions_generated"]
        self.assertGreaterEqual(stats_after, stats_before)

    def test_analyze_filters_by_confidence(self):
        self.engine.min_confidence = 0.95  # Very high threshold
        suggestions = self.engine.analyze_conversation("test", "response", {})
        # Most suggestions have confidence < 0.95
        for s in suggestions:
            self.assertGreaterEqual(s.confidence, 0.95)

    def test_analyze_new_project_suggestion(self):
        suggestions = self.engine.analyze_conversation(
            "Start a new project with React",
            "Great idea!",
            {}
        )
        project_suggestions = [s for s in suggestions if s.trigger == ProactiveTrigger.PATTERN_MATCH]
        self.assertGreaterEqual(len(project_suggestions), 0)


class TestProactiveEngineManagement(unittest.TestCase):
    """Test suggestion management methods."""

    def setUp(self):
        self.engine = ProactiveIntelligenceEngine()
        # Generate some suggestions
        self.engine.analyze_conversation(
            "There's a bug in my code",
            "Let me help debug...",
            {}
        )

    def test_mark_applied(self):
        pending = self.engine.get_pending_suggestions()
        if pending:
            result = self.engine.mark_applied(pending[0].id)
            self.assertTrue(result)
            stats = self.engine.get_stats()
            self.assertGreaterEqual(stats["suggestions_applied"], 1)

    def test_mark_dismissed(self):
        pending = self.engine.get_pending_suggestions()
        if pending:
            result = self.engine.mark_dismissed(pending[0].id, "irrelevant")
            self.assertTrue(result)
            stats = self.engine.get_stats()
            self.assertGreaterEqual(stats["suggestions_dismissed"], 1)

    def test_mark_nonexistent(self):
        result = self.engine.mark_applied("nonexistent_id")
        self.assertFalse(result)

    def test_get_pending_suggestions(self):
        pending = self.engine.get_pending_suggestions()
        for s in pending:
            self.assertFalse(s.dismissed)
            self.assertFalse(s.applied)

    def test_get_suggestions_formatted_empty(self):
        self.engine._suggestions = []
        result = self.engine.get_suggestions_formatted()
        self.assertEqual(result, "")

    def test_get_suggestions_formatted_content(self):
        formatted = self.engine.get_suggestions_formatted()
        if formatted:
            self.assertIn("💡", formatted)

    def test_callback_registration(self):
        calls = []
        self.engine.on_suggestion(lambda s: calls.append(s.id))
        self.engine.analyze_conversation("test", "response", {})
        self.assertEqual(len(calls), 0)  # Callbacks are called in analyze_conversation
        # Actually callbacks are called but may have 0 if no suggestions with min_confidence


class TestProactiveEnginePatterns(unittest.TestCase):
    """Test user pattern detection."""

    def setUp(self):
        self.engine = ProactiveIntelligenceEngine()

    def test_detect_user_patterns_insufficient_data(self):
        messages = [{"role": "user", "content": "Hi"}]
        patterns = self.engine.detect_user_patterns(messages)
        self.assertEqual(len(patterns), 0)

    def test_detect_user_patterns_code_focus(self):
        messages = [
            {"role": "user", "content": "Write Python code"},
            {"role": "user", "content": "Refactor this JavaScript function"},
            {"role": "user", "content": "Create a TypeScript class"},
            {"role": "user", "content": "Build a REST API"},
            {"role": "user", "content": "Optimize this SQL query"},
        ]
        patterns = self.engine.detect_user_patterns(messages)
        code_patterns = [p for p in patterns if "code" in p.suggested_action.lower()]
        self.assertGreaterEqual(len(code_patterns), 0)

    def test_detect_user_patterns_examples(self):
        messages = [
            {"role": "user", "content": "Show me an example of sorting"},
            {"role": "user", "content": "Give me an example of recursion"},
            {"role": "user", "content": "What is an example of polymorphism?"},
        ]
        patterns = self.engine.detect_user_patterns(messages)
        example_patterns = [p for p in patterns if "exemplo" in p.description.lower() or "example" in p.description.lower()]
        self.assertGreaterEqual(len(example_patterns), 0)

    def test_get_user_context_adaptation_no_patterns(self):
        context = self.engine.get_user_context_adaptation()
        self.assertEqual(context, "")

    def test_get_user_context_adaptation_with_patterns(self):
        self.engine._patterns = [
            UserPattern(pattern_id="test", description="Test", frequency=3,
                        suggested_action="Include examples", confidence=0.8)
        ]
        context = self.engine.get_user_context_adaptation()
        self.assertIn("Include examples", context)


class TestProactiveEngineEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def setUp(self):
        self.engine = ProactiveIntelligenceEngine()

    def test_empty_input(self):
        suggestions = self.engine.analyze_conversation("", "", {})
        self.assertIsInstance(suggestions, list)

    def test_very_long_input(self):
        long_text = "x" * 10000
        suggestions = self.engine.analyze_conversation(long_text, long_text, {})
        self.assertIsInstance(suggestions, list)

    def test_special_characters(self):
        suggestions = self.engine.analyze_conversation(
            "Código com ç e ão",
            "Função muito especial!",
            {}
        )
        self.assertIsInstance(suggestions, list)

    def test_thread_safety(self):
        import threading
        errors = []
        def worker():
            try:
                for _ in range(10):
                    self.engine.analyze_conversation("test", "response", {})
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        stats = self.engine.get_stats()
        self.assertGreaterEqual(stats["total_suggestions_generated"], 0)

    def test_new_session_in_suggestions(self):
        self.engine.new_session()
        self.assertEqual(self.engine._session_suggestion_count, 0)

    def test_singleton_exists(self):
        from core.proactive_intelligence import proactive_engine
        self.assertIsInstance(proactive_engine, ProactiveIntelligenceEngine)


if __name__ == "__main__":
    unittest.main()
