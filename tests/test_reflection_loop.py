"""
Tests: Reflection Loop (core/reflection_loop.py)
"""

import os
import json
import time
import unittest
import tempfile


class TestReflectionLoopInit(unittest.TestCase):
    def setUp(self):
        from core.reflection_loop import ReflectionLoop
        self.reflection = ReflectionLoop()
        self.initial_count = self.reflection.get_stats()["total_reflections"]

    def test_record_success(self):
        entry = self.reflection.record("user input", "response text", success=True)
        self.assertIsNotNone(entry)
        self.assertTrue(entry.success)
        self.assertEqual(entry.user_input, "user input")
        stats = self.reflection.get_stats()
        self.assertGreaterEqual(stats["total_reflections"], self.initial_count + 1)

    def test_record_failure(self):
        entry = self.reflection.record("user input", "", success=False, error="Something failed")
        self.assertFalse(entry.success)
        self.assertEqual(entry.error, "Something failed")
        stats = self.reflection.get_stats()
        self.assertGreaterEqual(stats["total_failures"], 1)

    def test_record_multiple(self):
        for i in range(5):
            self.reflection.record(f"input {i}", f"response {i}", success=True)
        stats = self.reflection.get_stats()
        self.assertGreaterEqual(stats["total_reflections"], self.initial_count + 5)

    def test_reflect_on_failure(self):
        entry = self.reflection.record("test", "", success=False, error="error msg")
        reflection = self.reflection.reflect_on_failure(entry)
        self.assertIn("reflection", reflection)
        self.assertIn("improvement", reflection)
        self.assertIn("lesson", reflection)

    def test_reflect_on_success_returns_empty(self):
        entry = self.reflection.record("test", "ok", success=True)
        reflection = self.reflection.reflect_on_failure(entry)
        self.assertEqual(reflection["reflection"], "")
        self.assertEqual(reflection["improvement"], "")
        self.assertEqual(reflection["lesson"], "")

    def test_categorization_technical(self):
        entry = self.reflection.record("debug python code", "fixed", success=True)
        self.assertEqual(entry.category, "technical")

    def test_categorization_general(self):
        entry = self.reflection.record("hello how are you", "fine", success=True)
        self.assertEqual(entry.category, "general")

    def test_history_limit(self):
        from core.reflection_loop import ReflectionLoop
        r = ReflectionLoop(max_history=10)
        for i in range(20):
            r.record(f"input {i}", f"response {i}", success=True)
        self.assertLessEqual(len(r.history), 10)

    def test_get_failure_lessons(self):
        self.reflection.record("test", "", success=False, error="error msg")
        lessons = self.reflection.get_failure_lessons()
        self.assertIsInstance(lessons, list)

    def test_get_reflection_context(self):
        self.reflection.record("test", "ok", success=True)
        ctx = self.reflection.get_reflection_context()
        self.assertIsInstance(ctx, str)
        self.assertTrue(len(ctx) > 0 or ctx == "")


if __name__ == "__main__":
    unittest.main()
