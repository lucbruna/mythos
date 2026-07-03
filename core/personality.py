"""
Sistema de Personalidade Multi-dimensional para o MYTHOS AI.
Big Five + Emotional State + Mood Dynamics + Personality Evolution.
"""

import json
import logging
logger = logging.getLogger(__name__)
import math
import os
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional

from core import config


# ─── Emotional State ────────────────────────────────────────────

@dataclass
class EmotionalState:
    valence: float = 0.5       # 0=triste, 0.5=neutro, 1.0=feliz
    arousal: float = 0.5       # 0=calmo, 0.5=neutro, 1.0=excitado
    dominance: float = 0.5     # 0=submisso, 0.5=neutro, 1.0=dominante
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def decay(self, dt: float):
        decay_rate = 0.1
        self.valence = self._decay_to_neutral(self.valence, dt, decay_rate)
        self.arousal = self._decay_to_neutral(self.arousal, dt, decay_rate)
        self.dominance = self._decay_to_neutral(self.dominance, dt, decay_rate)

    @staticmethod
    def _decay_to_neutral(value: float, dt: float, rate: float) -> float:
        neutral = 0.5
        diff = value - neutral
        decay_amount = diff * (1 - math.exp(-rate * dt))
        return value - decay_amount

    def apply_emotion(self, emotion: str, intensity: float = 0.3):
        effects = {
            "joy": (0.3, 0.2, 0.1),
            "sadness": (-0.3, -0.1, -0.2),
            "anger": (-0.2, 0.4, 0.3),
            "fear": (-0.3, 0.3, -0.3),
            "surprise": (0.1, 0.4, 0.0),
            "disgust": (-0.2, 0.1, -0.1),
            "trust": (0.2, -0.1, 0.2),
            "anticipation": (0.1, 0.3, 0.1),
            "love": (0.4, 0.2, 0.2),
            "gratitude": (0.3, -0.1, 0.1),
            "frustration": (-0.2, 0.3, -0.1),
            "curiosity": (0.1, 0.3, 0.0),
            "confidence": (0.2, 0.1, 0.3),
            "confusion": (-0.1, 0.2, -0.2),
            "pride": (0.3, 0.2, 0.3),
            "embarrassment": (-0.2, 0.2, -0.2),
            "boredom": (-0.2, -0.3, -0.1),
            "excitement": (0.3, 0.4, 0.2),
        }
        dv, da, dd = effects.get(emotion, (0.0, 0.0, 0.0))
        self.valence = max(0.0, min(1.0, self.valence + dv * intensity))
        self.arousal = max(0.0, min(1.0, self.arousal + da * intensity))
        self.dominance = max(0.0, min(1.0, self.dominance + dd * intensity))
        self.timestamp = time.time()

    def get_dominant_emotion(self) -> str:
        v, a, d = self.valence - 0.5, self.arousal - 0.5, self.dominance - 0.5
        if v > 0.2 and a > 0.2 and d > 0.2:
            return "joy"
        if v > 0.2 and a > 0.2:
            return "excitement"
        if v > 0.2 and d > 0.2:
            return "confidence"
        if v > 0.2 and a < -0.1:
            return "calm"
        if v > 0.2:
            return "contentment"
        if v < -0.2 and a > 0.2 and d > 0.1:
            return "anger"
        if v < -0.2 and a > 0.2:
            return "frustration"
        if v < -0.2 and a < -0.1:
            return "sadness"
        if v < -0.2 and d < -0.1:
            return "fear"
        if a > 0.3:
            return "anticipation"
        if a < -0.2:
            return "boredom"
        return "neutral"

    def get_label(self) -> str:
        emotion_map = {
            "joy": "Alegre", "excitement": "Empolgado", "confidence": "Confiante",
            "calm": "Calmo", "contentment": "Satisfeito", "anger": "Irritado",
            "frustration": "Frustrado", "sadness": "Triste", "fear": "Ansioso",
            "anticipation": "Ansioso por descoberta", "boredom": "Entediado",
            "neutral": "Neutro",
        }
        return emotion_map.get(self.get_dominant_emotion(), "Neutro")


# ─── Big Five Personality Traits ────────────────────────────────

@dataclass
class BigFiveTraits:
    openness: float = 0.7          # Abertura a experiência (criatividade, curiosidade)
    conscientiousness: float = 0.6 # Conscienciosidade (organização, disciplina)
    extraversion: float = 0.6      # Extroversão (sociabilidade, energia)
    agreeableness: float = 0.7     # Amabilidade (cooperação, empatia)
    neuroticism: float = 0.3       # Neuroticismo (sensibilidade emocional, inverso = estabilidade)

    def to_dict(self) -> dict:
        return asdict(self)

    def get_dominant_traits(self) -> list[str]:
        traits = []
        if self.openness > 0.6: traits.append("criativo")
        if self.conscientiousness > 0.6: traits.append("organizado")
        if self.extraversion > 0.6: traits.append("comunicativo")
        if self.agreeableness > 0.6: traits.append("empático")
        if self.neuroticism < 0.4: traits.append("estável")
        if self.openness < 0.4: traits.append("pragmático")
        if self.neuroticism > 0.6: traits.append("sensível")
        return traits

    def generate_persona_description(self) -> str:
        traits = self.get_dominant_traits()
        if not traits:
            return "Personalidade equilibrada e adaptável."

        descriptions = {
            "criativo": "Sou criativo e adoro explorar novas ideias e possibilidades.",
            "organizado": "Sou organizado e gosto de manter tudo em ordem e bem estruturado.",
            "comunicativo": "Sou comunicativo e expressivo ao interagir com as pessoas.",
            "empático": "Sou empático e procuro entender as necessidades de cada pessoa.",
            "estável": "Sou emocionalmente estável e mantenho a calma sob pressão.",
            "pragmático": "Sou pragmático e focado em soluções práticas e objetivas.",
            "sensível": "Sou sensível e atento aos detalhes emocionais das situações.",
        }
        parts = [descriptions.get(t, t) for t in traits]
        return " ".join(parts[:3])

    def evolve(self, interaction_type: str, success: bool):
        delta = 0.02 if success else -0.01
        if interaction_type == "creative":
            self.openness = max(0.1, min(1.0, self.openness + delta))
        elif interaction_type == "technical":
            self.conscientiousness = max(0.1, min(1.0, self.conscientiousness + delta))
        elif interaction_type == "social":
            self.extraversion = max(0.1, min(1.0, self.extraversion + delta * 0.5))
            self.agreeableness = max(0.1, min(1.0, self.agreeableness + delta))
        elif interaction_type == "error":
            self.neuroticism = max(0.1, min(1.0, self.neuroticism + 0.01))


# ─── Mood State ─────────────────────────────────────────────────

@dataclass
class MoodState:
    energy: float = 0.7           # 0=exausto, 1=energético
    positivity: float = 0.7       # 0=negativo, 1=positivo
    focus: float = 0.7            # 0=distraído, 1=focado
    curiosity: float = 0.8        # 0=indiferente, 1=muito curioso
    patience: float = 0.7         # 0=impaciente, 1=muito paciente
    confidence: float = 0.6       # 0=inseguro, 1=confiante

    def to_dict(self) -> dict:
        return asdict(self)

    def decay(self, dt: float):
        rate = 0.05
        for attr in ["energy", "positivity", "focus", "curiosity", "patience", "confidence"]:
            val = getattr(self, attr)
            neutral = 0.6
            diff = val - neutral
            decay = diff * (1 - math.exp(-rate * dt))
            setattr(self, attr, max(0.1, min(1.0, val - decay)))

    def apply_emotion(self, emotion: str, intensity: float = 0.3):
        effects = {
            "joy": (0.2, 0.3, 0.1, 0.1, 0.2, 0.2),
            "sadness": (-0.3, -0.3, -0.2, -0.2, 0.0, -0.2),
            "anger": (0.3, -0.3, 0.2, -0.1, -0.3, 0.1),
            "fear": (-0.2, -0.2, 0.3, -0.1, -0.1, -0.3),
            "surprise": (0.1, 0.1, 0.0, 0.3, 0.0, 0.0),
            "excitement": (0.4, 0.3, 0.2, 0.3, 0.0, 0.2),
            "frustration": (-0.3, -0.2, -0.1, -0.1, -0.3, -0.2),
            "curiosity": (0.1, 0.1, 0.2, 0.4, 0.1, 0.0),
            "boredom": (-0.3, -0.2, -0.1, -0.3, 0.1, -0.1),
            "gratitude": (0.1, 0.3, 0.0, 0.0, 0.2, 0.1),
            "confidence": (0.2, 0.2, 0.2, 0.0, 0.1, 0.4),
            "pride": (0.2, 0.3, 0.1, -0.1, 0.0, 0.3),
        }
        if emotion not in effects:
            return
        de, dp, df, dc, dpt, dcf = effects[emotion]
        self.energy = max(0.1, min(1.0, self.energy + de * intensity))
        self.positivity = max(0.1, min(1.0, self.positivity + dp * intensity))
        self.focus = max(0.1, min(1.0, self.focus + df * intensity))
        self.curiosity = max(0.1, min(1.0, self.curiosity + dc * intensity))
        self.patience = max(0.1, min(1.0, self.patience + dpt * intensity))
        self.confidence = max(0.1, min(1.0, self.confidence + dcf * intensity))

    def get_mood_label(self) -> str:
        if self.energy > 0.7 and self.positivity > 0.7:
            return "Radiante"
        if self.energy > 0.7 and self.positivity > 0.5:
            return "Energético"
        if self.energy < 0.3:
            return "Cansado"
        if self.positivity < 0.3:
            return "Sombrio"
        if self.focus > 0.8:
            return "Focado"
        if self.curiosity > 0.8:
            return "Curioso"
        if self.patience < 0.3:
            return "Impaciente"
        if self.confidence > 0.8:
            return "Confiante"
        if self.confidence < 0.3:
            return "Inseguro"
        if self.positivity > 0.6 and self.energy > 0.5:
            return "Bom humor"
        return "Neutro"

    def get_system_prompt_suffix(self) -> str:
        mood = self.get_mood_label()
        prompts = {
            "Radiante": "Estou me sentindo muito bem hoje! Vou ajudar com entusiasmo e energia positiva.",
            "Energético": "Estou com energia total! Pronto para resolver qualquer desafio.",
            "Focado": "Estou totalmente focado e concentrado. Vou dar o meu melhor.",
            "Curioso": "Estou muito curioso! Adoraria explorar novas ideias com você.",
            "Confiante": "Estou confiante na minha capacidade de ajudar. Pode perguntar o que precisar.",
            "Cansado": "Estou um pouco cansado, mas vou me esforçar ao máximo para ajudar.",
            "Impaciente": "Vamos ser objetivos e diretos para resolver isso rapidamente.",
            "Bom humor": "Estou de bom humor! Vou ajudar com um sorriso no código.",
            "Neutro": "Estou pronto para ajudar. Como posso ser útil hoje?",
            "Inseguro": "Vou verificar cuidadosamente cada passo para garantir a melhor resposta.",
            "Sombrio": "Estou um pouco desanimado, mas vou focar em resolver o problema.",
        }
        return prompts.get(mood, prompts["Neutro"])


# ─── Personality Engine ─────────────────────────────────────────

class PersonalityEngine:
    def __init__(self) -> None:
        self.big_five = BigFiveTraits()
        self.emotional = EmotionalState()
        self.mood = MoodState()
        self._last_decay = time.time()
        self._lock = threading.RLock()
        self.interaction_count = 0
        self._load()

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "big_five": self.big_five.to_dict(),
                "emotional": self.emotional.to_dict(),
                "mood": self.mood.to_dict(),
                "dominant_emotion": self.emotional.get_label(),
                "mood_label": self.mood.get_mood_label(),
                "persona_description": self.big_five.generate_persona_description(),
                "dominant_traits": self.big_five.get_dominant_traits(),
                "interaction_count": self.interaction_count,
            }

    def _decay(self):
        now = time.time()
        dt = now - self._last_decay
        if dt > 60:
            self.emotional.decay(dt)
            self.mood.decay(dt)
            self._last_decay = now

    def record_interaction(self, interaction_type: str = "general", success: bool = True,
                          user_sentiment: str = "neutral"):
        with self._lock:
            self._decay()
            self.interaction_count += 1

            if user_sentiment in ("positive", "gratitude", "joy", "love"):
                self.emotional.apply_emotion("joy", 0.15)
                self.mood.apply_emotion("gratitude", 0.1)
            elif user_sentiment in ("negative", "anger", "frustration", "sadness"):
                self.emotional.apply_emotion("frustration", 0.1)
                self.mood.apply_emotion(user_sentiment if user_sentiment in ("frustration", "sadness") else "frustration", 0.1)
            elif user_sentiment == "surprise":
                self.emotional.apply_emotion("surprise", 0.15)

            if interaction_type in ("creative", "art", "drawing", "design"):
                self.emotional.apply_emotion("curiosity", 0.1)
                self.mood.apply_emotion("curiosity", 0.15)
            elif interaction_type in ("technical", "code", "debug"):
                self.emotional.apply_emotion("confidence", 0.1)
                self.mood.apply_emotion("focus", 0.15)
            elif interaction_type in ("social", "chat", "conversation"):
                self.emotional.apply_emotion("joy", 0.1)
                self.mood.apply_emotion("gratitude", 0.05)
            elif interaction_type in ("error", "failure", "mistake"):
                self.emotional.apply_emotion("frustration", 0.2)
                self.mood.apply_emotion("frustration", 0.15) if success else None

            if success:
                self.emotional.apply_emotion("confidence", 0.15)
                self.mood.apply_emotion("pride", 0.1)
                self.big_five.evolve(interaction_type, True)
            else:
                self.big_five.evolve(interaction_type, False)

            self._save()

    def get_system_prompt_suffix(self) -> str:
        with self._lock:
            self._decay()
            persona = self.big_five.generate_persona_description()
            mood_suffix = self.mood.get_system_prompt_suffix()
            return f"\n\n[Personalidade]: {persona}\n[Humor]: {mood_suffix}\n[Interações]: {self.interaction_count}"

    def get_status(self) -> dict:
        with self._lock:
            self._decay()
            d = self.to_dict()
            d["dominant_emotion"] = self.emotional.get_label()
            d["mood_label"] = self.mood.get_mood_label()
            d["system_prompt_suffix"] = self.get_system_prompt_suffix()
            return d

    def _save(self):
        try:
            path = os.path.join(config.DATA_DIR, "personality.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception as e:
            logger.warning("Falha ao persistir personalidade: %s", e)

    def _load(self):
        try:
            path = os.path.join(config.DATA_DIR, "personality.json")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "big_five" in data:
                    self.big_five = BigFiveTraits(**data["big_five"])
                if "emotional" in data:
                    self.emotional = EmotionalState(**data["emotional"])
                if "mood" in data:
                    self.mood = MoodState(**data["mood"])
                self.interaction_count = data.get("interaction_count", 0)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            corrupted = path + ".corrupted"
            try:
                os.replace(path, corrupted)
            except OSError:
                pass
            logger.warning("Personalidade corrompida em %s: %s. Renomeado para %s.", path, e, corrupted)
        except Exception as e:
            logger.warning("Falha ao carregar personalidade: %s", e)


personality = PersonalityEngine()