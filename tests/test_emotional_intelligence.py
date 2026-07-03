"""
Tests: Emotional Intelligence (core/emotional_intelligence.py)
"""

import os
import json
import unittest


class TestSentimentAnalyzerInit(unittest.TestCase):
    def setUp(self):
        from core.emotional_intelligence import SentimentAnalyzer
        self.analyzer = SentimentAnalyzer()

    def test_initial_state(self):
        self.assertIsNotNone(self.analyzer)

    def test_analyze_empty(self):
        result = self.analyzer.analyze("")
        self.assertEqual(result.primary_emotion, "neutral")
        self.assertFalse(result.is_positive)
        self.assertFalse(result.is_negative)
        self.assertFalse(result.is_urgent)

    def test_analyze_positive_portuguese(self):
        result = self.analyzer.analyze("Estou muito feliz e contente com isso!")
        self.assertEqual(result.primary_emotion, "joy")
        self.assertTrue(result.is_positive)

    def test_analyze_negative_portuguese(self):
        result = self.analyzer.analyze("Estou muito triste e frustrado")
        self.assertIn(result.primary_emotion, ["sadness", "frustration"])
        self.assertTrue(result.is_negative)

    def test_analyze_neutral(self):
        result = self.analyzer.analyze("O céu está azul hoje.")
        self.assertEqual(result.primary_emotion, "neutral")
        self.assertFalse(result.is_positive)
        self.assertFalse(result.is_negative)

    def test_analyze_english_negative(self):
        result = self.analyzer.analyze("I am so sad and anxious.")
        self.assertEqual(result.primary_emotion, "sadness")
        self.assertTrue(result.is_negative)

    def test_analyze_urgency(self):
        result = self.analyzer.analyze("PRECISO DE AJUDA URGENTE AGORA!!")
        self.assertTrue(result.is_urgent)

    def test_analyze_no_urgency(self):
        result = self.analyzer.analyze("Tudo bem, sem pressa.")
        self.assertFalse(result.is_urgent)

    def test_analyze_question(self):
        result = self.analyzer.analyze("Como funciona isso?")
        self.assertTrue(result.is_question)

    def test_detected_emotions(self):
        result = self.analyzer.analyze("Estou feliz e grato!")
        self.assertIn("joy", result.detected_emotions)
        self.assertIn("gratitude", result.detected_emotions)

    def test_valence_range(self):
        result = self.analyzer.analyze("Estou muito animado!")
        self.assertGreaterEqual(result.valence, 0.0)
        self.assertLessEqual(result.valence, 1.0)

    def test_anger_is_negative(self):
        result = self.analyzer.analyze("Estou com muita raiva disso!")
        self.assertTrue(result.is_negative)
        self.assertIn("anger", result.detected_emotions)

    def test_cache_works(self):
        result1 = self.analyzer.analyze("Estou muito feliz!")
        result2 = self.analyzer.analyze("Estou muito feliz!")
        self.assertEqual(result1.primary_emotion, result2.primary_emotion)
        self.assertEqual(result1.valence, result2.valence)


class TestEmpathicPrefix(unittest.TestCase):
    def setUp(self):
        from core.emotional_intelligence import SentimentAnalyzer
        self.analyzer = SentimentAnalyzer()

    def test_sadness_prefix(self):
        sentiment = self.analyzer.analyze("Estou tão triste")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertTrue(len(prefix) > 0)
        self.assertIn("delicado", prefix.lower())

    def test_frustration_prefix(self):
        sentiment = self.analyzer.analyze("Isso é muito frustrante")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertIn("frustração", prefix.lower())

    def test_anger_prefix(self):
        sentiment = self.analyzer.analyze("Isso me dá raiva!")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertTrue(len(prefix) > 0)

    def test_curiosity_prefix(self):
        sentiment = self.analyzer.analyze("Como funciona isso?")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertTrue(len(prefix) > 0)

    def test_positive_prefix(self):
        sentiment = self.analyzer.analyze("Eu te amo, está maravilhoso e perfeito!")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertTrue(len(prefix) > 0)

    def test_neutral_no_prefix(self):
        sentiment = self.analyzer.analyze("Ok.")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertEqual(prefix, "")

    def test_urgent_sadness_prefix(self):
        sentiment = self.analyzer.analyze("Socorro! Estou muito triste!")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertTrue(len(prefix) > 0)

    def test_confusion_prefix(self):
        sentiment = self.analyzer.analyze("não_entendi nada")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertIn("explicar", prefix.lower())

    def test_question_prefix(self):
        sentiment = self.analyzer.analyze("Qual o sentido da vida?")
        prefix = self.analyzer.get_empathic_prefix(sentiment)
        self.assertIn("pergunta", prefix.lower())


class TestSentimentResultDataclass(unittest.TestCase):
    def test_default_values(self):
        from core.emotional_intelligence import UserSentimentResult
        r = UserSentimentResult()
        self.assertEqual(r.primary_emotion, "neutral")
        self.assertEqual(r.valence, 0.5)
        self.assertEqual(r.arousal, 0.5)
        self.assertEqual(r.intensity, 0.0)
        self.assertEqual(r.detected_emotions, [])
        self.assertFalse(r.is_urgent)
        self.assertFalse(r.is_negative)
        self.assertFalse(r.is_positive)
        self.assertFalse(r.is_question)


if __name__ == "__main__":
    unittest.main()
