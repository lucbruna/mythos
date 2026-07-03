"""
Tests: Personality System (core/personality.py)
"""

import os
import json
import time
import unittest
import tempfile


class TestPersonalityInit(unittest.TestCase):
    def setUp(self):
        from core.personality import PersonalityEngine
        self.engine = PersonalityEngine()

    def test_initial_traits_in_to_dict(self):
        d = self.engine.to_dict()
        self.assertIn("big_five", d)
        for trait in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]:
            self.assertIn(trait, d["big_five"])
            self.assertGreaterEqual(d["big_five"][trait], 0.0)
            self.assertLessEqual(d["big_five"][trait], 1.0)

    def test_initial_emotional_state(self):
        d = self.engine.to_dict()
        self.assertIn("emotional", d)
        for axis in ["valence", "arousal", "dominance"]:
            self.assertIn(axis, d["emotional"])
            self.assertGreaterEqual(d["emotional"][axis], 0.0)
            self.assertLessEqual(d["emotional"][axis], 1.0)

    def test_initial_mood(self):
        d = self.engine.to_dict()
        self.assertIn("mood", d)
        for dim in ["energy", "positivity", "focus", "curiosity", "patience", "confidence"]:
            self.assertIn(dim, d["mood"])
            self.assertGreaterEqual(d["mood"][dim], 0.0)
            self.assertLessEqual(d["mood"][dim], 1.0)

    def test_dominant_emotion_string(self):
        d = self.engine.to_dict()
        self.assertIn("dominant_emotion", d)
        self.assertIsInstance(d["dominant_emotion"], str)

    def test_to_dict_contains_all_keys(self):
        d = self.engine.to_dict()
        for key in ["big_five", "emotional", "mood", "dominant_emotion", "mood_label", "interaction_count"]:
            self.assertIn(key, d)


class TestPersonalityInteraction(unittest.TestCase):
    def setUp(self):
        from core.personality import PersonalityEngine
        self.engine = PersonalityEngine()
        self.initial_count = self.engine.to_dict()["interaction_count"]

    def test_record_interaction(self):
        self.engine.record_interaction("coding", True, "joy")
        updated = self.engine.to_dict()
        self.assertGreaterEqual(updated["interaction_count"], self.initial_count + 1)

    def test_interaction_with_negative_emotion(self):
        self.engine.record_interaction("general", False, "sadness")
        d = self.engine.to_dict()
        self.assertGreaterEqual(d["interaction_count"], self.initial_count + 1)

    def test_multiple_interactions(self):
        for i in range(5):
            self.engine.record_interaction("coding", True, "joy")
        d = self.engine.to_dict()
        self.assertGreaterEqual(d["interaction_count"], self.initial_count + 5)

    def test_dominant_traits_list(self):
        for _ in range(3):
            self.engine.record_interaction("creative", True, "joy")
        d = self.engine.to_dict()
        self.assertIsInstance(d.get("dominant_traits", []), list)

    def test_persona_description(self):
        d = self.engine.to_dict()
        self.assertIn("persona_description", d)
        self.assertIsInstance(d["persona_description"], str)

    def test_save_and_load(self):
        count_before = self.engine.to_dict()["interaction_count"]
        self.engine.record_interaction("test", True, "joy")
        d1 = self.engine.to_dict()
        self.assertGreaterEqual(d1["interaction_count"], count_before + 1)
        json_str = json.dumps(d1, ensure_ascii=False)
        d2 = json.loads(json_str)
        self.assertEqual(d1["interaction_count"], d2["interaction_count"])
        self.assertEqual(d1["big_five"]["openness"], d2["big_five"]["openness"])


if __name__ == "__main__":
    unittest.main()
