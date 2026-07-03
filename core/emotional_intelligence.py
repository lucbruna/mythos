"""
Inteligência Emocional para o MYTHOS AI.
Análise de sentimento do usuário, geração de resposta empática, mood-aware.
"""

import re
import math
import time
from typing import Optional
from dataclasses import dataclass, field


# ─── Sentiment Lexicon (PT-BR + EN) ─────────────────────────────

SENTIMENT_LEXICON = {
    # Positive emotions
    "obrigado": "gratitude", "obrigada": "gratitude", "valeu": "gratitude",
    "brigado": "gratitude", "thanks": "gratitude", "thank": "gratitude",
    "feliz": "joy", "alegre": "joy", "contente": "joy", "satisfeito": "joy",
    "happy": "joy", "glad": "joy", "wonderful": "joy", "excelente": "joy",
    "ótimo": "joy", "otimo": "joy", "maravilhoso": "joy", "incrível": "joy",
    "incrivel": "joy", "fantástico": "joy", "fantastico": "joy", "perfeito": "joy",
    "adoro": "joy", "amei": "joy", "adorável": "joy", "adoravel": "joy",
    "amo": "love", "amor": "love", "te amo": "love", "love": "love",
    "confio": "trust", "confiança": "trust", "confianca": "trust", "trust": "trust",
    "acredito": "trust", "acreditar": "trust", "acredit": "trust",

    # Negative emotions
    "triste": "sadness", "tristeza": "sadness", "chateado": "sadness",
    "sad": "sadness", "deprimido": "sadness", "depressão": "sadness",
    "raiva": "anger", "irritado": "anger", "furioso": "anger", "puto": "anger",
    "angry": "anger", "bravo": "anger", "revoltado": "anger",
    "ódio": "anger", "odio": "anger", "odeio": "anger",
    "medo": "fear", "ansioso": "fear", "preocupado": "fear", "nervoso": "fear",
    "scared": "fear", "afraid": "fear", "worried": "fear", "anxious": "fear",
    "frustrado": "frustration", "frustrante": "frustration", "cansado_disso": "frustration",
    "frustrated": "frustration", "não_consigo": "frustration", "nao_consigo": "frustration",
    "difícil": "frustration", "dificil": "frustration", "complicado": "frustration",
    "chato": "frustration", "chata": "frustration", "entediante": "boredom",
    "boring": "boredom", "tedioso": "boredom", "monótono": "boredom",

    # Curiousity / Surprise
    "interessante": "curiosity", "curioso": "curiosity", "curiosidade": "curiosity",
    "como_funciona": "curiosity", "por_que": "curiosity", "porque": "curiosity",
    "explorar": "curiosity", "descobrir": "curiosity", "aprender": "curiosity",
    "uau": "surprise", "nossa": "surprise", "caramba": "surprise",
    "surpreendente": "surprise", "impressionante": "surprise",
    "não_acredito": "surprise", "nao_acredito": "surprise", "sério": "surprise",
    "serio": "surprise", "wow": "surprise", "incrivel_surpresa": "surprise",

    # Gratitude
    "agradeço": "gratitude", "agradecido": "gratitude", "grato": "gratitude",
    "grateful": "gratitude", "appreciate": "gratitude",

    # Confusion
    "não_entendi": "confusion", "nao_entendi": "confusion", "confuso": "confusion",
    "confusing": "confusion", "não_entendo": "confusion", "nao_entendo": "confusion",
    "que?": "confusion", "hã?": "confusion", "como_assim": "confusion",
    "não_fez_sentido": "confusion", "nao_fez_sentido": "confusion",
}


@dataclass
class UserSentimentResult:
    primary_emotion: str = "neutral"
    valence: float = 0.5
    arousal: float = 0.5
    intensity: float = 0.0
    detected_emotions: list = field(default_factory=list)
    is_urgent: bool = False
    is_negative: bool = False
    is_positive: bool = False
    is_question: bool = False


# ─── Sentiment Analyzer ─────────────────────────────────────────

class SentimentAnalyzer:
    def __init__(self) -> None:
        self._cache = {}

    def analyze(self, text: str) -> UserSentimentResult:
        if not text:
            return UserSentimentResult()

        text_lower = text.lower().strip()
        cache_key = hash(text_lower[:200])
        if cache_key in self._cache:
            return self._cache[cache_key]

        detected = []
        for word, emotion in SENTIMENT_LEXICON.items():
            if word in text_lower:
                detected.append(emotion)

        valence = 0.5
        arousal = 0.5
        intensity = 0.0

        emotion_scores = {
            "joy": (0.7, 0.6), "gratitude": (0.6, 0.3), "trust": (0.6, 0.3), "love": (0.8, 0.7),
            "sadness": (0.2, 0.3), "anger": (0.1, 0.8), "fear": (0.2, 0.7),
            "frustration": (0.2, 0.6), "boredom": (0.3, 0.2), "curiosity": (0.6, 0.5),
            "surprise": (0.6, 0.7), "confusion": (0.4, 0.4),
        }
        for emotion in detected:
            if emotion in emotion_scores:
                v, a = emotion_scores[emotion]
                valence = (valence + v) / 2
                arousal = (arousal + a) / 2
                intensity += 1

        words = text_lower.split()
        intensity = min(1.0, intensity / max(1, len(words) * 0.1))
        is_question = "?" in text or any(q in text_lower for q in ["como", "o que", "por que", "qual", "quem", "quando", "onde"])

        primary = detected[0] if detected else "neutral"
        result = UserSentimentResult(
            primary_emotion=primary,
            valence=valence,
            arousal=arousal,
            intensity=intensity,
            detected_emotions=list(set(detected)),
            is_urgent="!" in text[-10:] or any(u in text_lower for u in ["urgente", "ajuda", "socorro", "help", "rápido"]),
            is_negative=valence < 0.4,
            is_positive=valence > 0.6,
            is_question=is_question,
        )
        self._cache[cache_key] = result
        if len(self._cache) > 500:
            self._cache.clear()
        return result

    def get_empathic_prefix(self, sentiment: UserSentimentResult) -> str:
        if sentiment.is_negative and sentiment.is_urgent:
            return "Percebo que isso é urgente e importante para você. Vou priorizar ao máximo."
        if sentiment.primary_emotion in ("sadness", "fear"):
            return "Sinto que isso pode ser delicado. Estou aqui para ajudar da melhor forma possível."
        if sentiment.primary_emotion == "frustration":
            return "Entendo sua frustração. Vamos resolver isso juntos, passo a passo."
        if sentiment.primary_emotion == "anger":
            return "Percebo sua insatisfação. Vou focar em resolver o problema rapidamente."
        if sentiment.is_positive:
            return "Fico feliz com sua satisfação! Vamos continuar nesse ritmo positivo."
        if sentiment.primary_emotion == "curiosity":
            return "Ótima pergunta! Adoro explorar novos tópicos. Vamos nessa!"
        if sentiment.primary_emotion == "confusion":
            return "Deixe-me explicar de forma mais clara para ficar mais fácil de entender."
        if sentiment.is_question:
            return "Ótima pergunta! Vou pesquisar e te dar a melhor resposta."
        return ""


sentiment_analyzer = SentimentAnalyzer()