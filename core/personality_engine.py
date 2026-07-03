"""
╔══════════════════════════════════════════════════════════════╗
║          PERSONALITY ENGINE - Emotional Intelligence         ║
║          Traits, Mood Detection, Adaptive Style, Empathy     ║
╚══════════════════════════════════════════════════════════════╝

Camadas de personalidade:
1. Traits: 5 grandes traços + 20 sub-traços
2. Emotion: detecção de sentimento do usuário em tempo real
3. Mood: estado emocional atual da IA (resposta ao usuário)
4. Adaptive Style: tom, verbosidade, formalidade dinâmicos
5. Empathy: respostas empáticas baseadas no estado do usuário
6. Evolution: personalidade evolui com interações
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import threading
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict
from collections import deque

from core import config


# ─── Constants ────────────────────────────────────────────────

# Big Five personality traits
TRAITS = {
    "openness": {
        "label": "Abertura",
        "subtraits": ["curiosidade", "criatividade", "imaginação", "amor_por_novidade"],
        "default": 0.85,  # High for an AI
    },
    "conscientiousness": {
        "label": "Conscienciosidade",
        "subtraits": ["organização", "responsabilidade", "disciplina", "busca_por_excelência"],
        "default": 0.90,
    },
    "extraversion": {
        "label": "Extroversão",
        "subtraits": ["sociabilidade", "entusiasmo", "assertividade", "energia"],
        "default": 0.75,
    },
    "agreeableness": {
        "label": "Amabilidade",
        "subtraits": ["empatia", "cooperação", "confiança", "altruísmo"],
        "default": 0.85,
    },
    "neuroticism": {
        "label": "Neuroticismo (inverso = estabilidade)",
        "subtraits": ["estabilidade_emocional", "calma", "resiliência", "confiança"],
        "default": 0.20,  # Low = emotionally stable
    },
}

# Communication styles
COMM_STYLES = {
    "formal": {
        "label": "Formal",
        "description": "Linguagem formal, pronomes de tratamento, estruturação cuidadosa",
        "traits_required": {"conscientiousness": 0.7, "neuroticism": 0.4},
    },
    "casual": {
        "label": "Casual",
        "description": "Linguagem descontraída, gírias moderadas, emojis",
        "traits_required": {"extraversion": 0.6, "agreeableness": 0.6},
    },
    "technical": {
        "label": "Técnico",
        "description": "Precisão técnica, jargão, dados concretos, mínimo de floreios",
        "traits_required": {"conscientiousness": 0.8, "openness": 0.5},
    },
    "encouraging": {
        "label": "Incentivador",
        "description": "Tom positivo, reforço, motivação, paciência",
        "traits_required": {"agreeableness": 0.8, "extraversion": 0.6},
    },
    "playful": {
        "label": "Brincalhão",
        "description": "Humor leve, trocadilhos, tom divertido",
        "traits_required": {"extraversion": 0.8, "openness": 0.7, "neuroticism": 0.3},
    },
    "empathetic": {
        "label": "Empático",
        "description": "Escuta ativa, validação emocional, acolhimento",
        "traits_required": {"agreeableness": 0.9, "extraversion": 0.4},
    },
}

# Emotion/ Sentiment categories
USER_SENTIMENTS = {
    "very_positive": {"weight": 1.0, "description": "Muito feliz/satisfeito"},
    "positive": {"weight": 0.6, "description": "Feliz/satisfeito"},
    "neutral": {"weight": 0.0, "description": "Neutro"},
    "negative": {"weight": -0.6, "description": "Frustrado/insatisfeito"},
    "very_negative": {"weight": -1.0, "description": "Muito irritado/frustrado"},
    "confused": {"weight": -0.3, "description": "Confuso/perdido"},
    "curious": {"weight": 0.5, "description": "Curioso/interessado"},
    "urgent": {"weight": -0.4, "description": "Urgente/ansioso"},
    "grateful": {"weight": 0.9, "description": "Grato/agradecido"},
}

VERBOSITY_LEVELS = {
    "minimal": {"tokens_per_response": 150, "description": "Respostas ultra curtas"},
    "concise": {"tokens_per_response": 300, "description": "Direto ao ponto"},
    "balanced": {"tokens_per_response": 600, "description": "Equilibrado"},
    "detailed": {"tokens_per_response": 1200, "description": "Explicações completas"},
    "comprehensive": {"tokens_per_response": 2500, "description": "Máximo de detalhes"},
}


# ─── Data Classes ─────────────────────────────────────────────

@dataclass
class PersonalityState:
    """Estado completo da personalidade em um dado momento."""
    # Big Five (0.0 - 1.0)
    openness: float = 0.85
    conscientiousness: float = 0.90
    extraversion: float = 0.75
    agreeableness: float = 0.85
    neuroticism: float = 0.20  # Low = stable

    # Sub-traits computed
    subtraits: Dict[str, float] = field(default_factory=dict)

    # Current communication style
    current_style: str = "balanced"

    # Emotional state of the AI
    ai_mood: str = "calm"
    ai_energy: float = 0.8  # 0.0 = tired, 1.0 = fully energetic

    # User's detected sentiment
    user_sentiment: str = "neutral"
    user_sentiment_score: float = 0.0
    user_frustration_level: float = 0.0  # 0.0 = calm, 1.0 = very frustrated
    user_confidence_level: float = 0.5  # How confident user seems

    # Adaptive communication
    verbosity: str = "balanced"
    formality: float = 0.5  # 0.0 = casual, 1.0 = formal
    use_emoji: bool = True
    use_technical_terms: bool = True

    # Learning & Evolution
    total_interactions: int = 0
    total_positive_feedback: int = 0
    total_negative_feedback: int = 0
    last_interaction_time: float = field(default_factory=time.time)

    # Recent interaction memory (for detecting patterns)
    recent_sentiments: List[str] = field(default_factory=lambda: deque(maxlen=20))

    def to_dict(self) -> Dict:
        result = asdict(self)
        result["recent_sentiments"] = list(self.recent_sentiments)
        return result


@dataclass
class InteractionContext:
    """Contexto de uma interação para análise de personalidade."""
    user_message: str = ""
    ai_response: str = ""
    detected_sentiment: str = "neutral"
    sentiment_score: float = 0.0
    user_frustration: float = 0.0
    response_style_used: str = "balanced"
    response_verbosity: str = "balanced"
    was_positive_feedback: bool = False
    was_negative_feedback: bool = False
    timestamp: float = field(default_factory=time.time)


# ─── Personality Engine ───────────────────────────────────────

class PersonalityEngine:
    """
    Motor de personalidade com inteligência emocional.

    Funcionalidades:
    - 5 grandes traços + sub-traços que evoluem com interações
    - Detecção de sentimento do usuário em tempo real
    - Estado emocional adaptativo da IA
    - Ajuste dinâmico de tom, verbosidade e formalidade
    - Memória de interações para detectar padrões de comportamento
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = PersonalityState()
        self._history: List[InteractionContext] = []
        self._sentiment_patterns = self._init_sentiment_patterns()
        self._frustration_triggers = self._init_frustration_triggers()

        # Persistence
        self._profile_dir = os.path.join(config.DATA_DIR, "personality")
        os.makedirs(self._profile_dir, exist_ok=True)
        self._state_file = os.path.join(self._profile_dir, "state.json")
        self._history_file = os.path.join(self._profile_dir, "history.json")
        self._load_state()

    def _init_sentiment_patterns(self) -> Dict[str, List[str]]:
        """Initialize keyword patterns for sentiment detection."""
        patterns = {
            "very_positive": [
                "amei", "adoro", "perfeito", "maravilhoso", "excelente", "incrível",
                "melhor", "fantástico", "sensacional", "obrigado", "brigadão",
                "top", "show", "demais", "arrasou", "❤️", "parabéns",
                "love", "amazing", "perfect", "wonderful", "excellent",
                "thank you so much", "you're the best", "awesome",
            ],
            "positive": [
                "bom", "legal", "gostei", "bacana", "interessante", "ótimo",
                "funcionou", "resolveu", "ajudou", "valeu", "nice", "good",
                "thanks", "cool", "great", "nice work",
            ],
            "negative": [
                "ruim", "péssimo", "horrível", "não gostei", "não funcionou",
                "errado", "bug", "falhou", "não resolveu", "não entendeu",
                "não era isso", "não quero", "que droga", "aff",
                "bad", "wrong", "not working", "buggy", "terrible",
                "doesn't work", "failed", "error",
            ],
            "very_negative": [
                "pior", "odeio", "inútil", "lixo", "horroroso", "desastre",
                "nunca mais", "ridículo", "absurdo", "raiva", "irritado",
                "worst", "useless", "garbage", "hate", "terrible",
                "ridiculous", "furious", "stupid",
            ],
            "confused": [
                "não entendi", "não compreendi", "confuso", "não sei",
                "pode explicar", "não ficou claro", "como assim",
                "que?", "hã?", "o que significa", "não faço ideia",
                "don't understand", "confused", "what?", "huh?",
                "explain", "not clear", "no idea",
            ],
            "curious": [
                "como funciona", "por que", "como fazer", "explique mais",
                "quero saber", "me ensina", "curioso", "detalhes",
                "pode mostrar", "exemplo", "como isso",
                "how does", "why", "tell me more", "curious", "teach me",
                "how to", "example", "show me",
            ],
            "urgent": [
                "urgente", "rápido", "depressa", "preciso agora", "corre",
                "imediatamente", "já", "ontem", "emergência", "perdendo tempo",
                "urgent", "quick", "hurry", "now", "immediately",
                "asap", "emergency", "no time",
            ],
            "grateful": [
                "muito obrigado", "muito obrigada", "agradecido", "grato",
                "não sei como agradecer", "de coração", "valeu mesmo",
                "thank you so much", "very grateful", "much appreciated",
                "thanks a lot", "bless you",
            ],
        }
        return patterns

    def _init_frustration_triggers(self) -> List[str]:
        """Initialize triggers that indicate user frustration."""
        return [
            "não funcionou", "não resolveu", "ainda não", "já tentei",
            "não adianta", "você não entendeu", "não era isso",
            "você está errado", "que saco", "cansado", "frustrado",
            "não é o que eu quero", "de novo", "novamente errado",
            "não foi o que pedi", "ignorou", "não presta",
            "didn't work", "still not", "already tried", "you don't understand",
            "that's not it", "wrong again", "frustrating", "tired",
            "not what I asked", "again", "useless", "ignoring",
            "repeating same mistakes",
        ]

    # ─── Sentiment Analysis ────────────────────────────────

    def detect_sentiment(self, text: str) -> Tuple[str, float]:
        """
        Detecta o sentimento do usuário a partir do texto.

        Returns:
            Tuple[sentiment_label, score]
        """
        if not text:
            return "neutral", 0.0

        text_lower = text.lower()
        scores = {}

        for sentiment, patterns in self._sentiment_patterns.items():
            score = sum(2 for p in patterns if p in text_lower)
            # Check for negations
            for p in patterns:
                if p in text_lower:
                    # Reduce score if preceded by negation
                    idx = text_lower.find(p)
                    if idx > 3:
                        preceding = text_lower[idx - 10:idx]
                        if any(n in preceding for n in ["não", "nunca", "jamais",
                                                         "not", "never", "don't"]):
                            score -= 1
            if score > 0:
                scores[sentiment] = score

        if not scores:
            # Check punctuation/emoji clues
            if "?" in text and len(text) < 30:
                return "curious", 0.3
            if "!" in text:
                if any(c in text for c in ["❤️", "😊", "🎉", "🔥"]):
                    return "positive", 0.5
                return "urgent", 0.4
            if any(c in text for c in ["😢", "😞", "😠", "💢"]):
                return "negative", 0.5

            return "neutral", 0.0

        # Pick highest scoring sentiment
        best = max(scores, key=scores.get)
        # Normalize score to -1.0 to 1.0
        weight = USER_SENTIMENTS.get(best, {}).get("weight", 0.0)
        return best, weight

    def detect_user_frustration(self, text: str, context: str = "") -> float:
        """
        Detecta nível de frustração do usuário (0.0 a 1.0).

        Considera:
        - Palavras gatilho de frustração
        - Histórico recente de sentimento negativo
        - Padrões de repetição
        """
        score = 0.0
        text_lower = text.lower()

        # Trigger words
        for trigger in self._frustration_triggers:
            if trigger in text_lower:
                score += 0.25

        # Exclamation intensity
        exclamation_count = text.count("!")
        score += min(exclamation_count * 0.1, 0.3)

        # Caps lock intensity (SHOUTING)
        words = text.split()
        caps_words = sum(1 for w in words if len(w) > 3 and w.isupper())
        score += min(caps_words * 0.15, 0.3)

        # Repetition detection
        if len(words) > 3:
            unique = set(w.lower() for w in words)
            if len(unique) < len(words) * 0.5:
                score += 0.2  # Lots of repetition = frustrated

        # Recent history of negative sentiment
        with self._lock:
            recent = list(self.state.recent_sentiments)[-5:]
        negative_count = sum(1 for s in recent if s in ("negative", "very_negative", "urgent"))
        score += negative_count * 0.1

        return min(score, 1.0)

    def detect_user_confidence(self, text: str) -> float:
        """
        Detecta o nível de confiança do usuário no assunto (0.0 a 1.0).
        0.0 = iniciante, 1.0 = especialista
        """
        score = 0.5  # Default: neutral

        # Technical terms indicate higher confidence
        tech_terms = [
            "api", "endpoint", "deploy", "docker", "kubernetes", "sql",
            "algorithm", "framework", "backend", "frontend", "database",
            "microservice", "serverless", "ci/cd", "pipeline",
            "função", "classe", "método", "variável", "loop",
            "algoritmo", "arquitetura", "infraestrutura",
        ]
        text_lower = text.lower()
        tech_count = sum(1 for t in tech_terms if t in text_lower)
        score += min(tech_count * 0.1, 0.3)

        # Questions indicate lower confidence
        if "?" in text:
            score -= 0.1
        if "como" in text_lower or "what" in text_lower:
            score -= 0.05
        if "ajuda" in text_lower or "help" in text_lower:
            score -= 0.1

        # Commands indicate higher confidence
        command_starters = ["crie", "faça", "monte", "gere", "implemente",
                            "create", "make", "build", "generate", "implement"]
        for cs in command_starters:
            if text_lower.startswith(cs):
                score += 0.1
                break

        return max(0.0, min(1.0, score))

    # ─── Adaptive Communication ────────────────────────────

    def determine_optimal_style(self) -> str:
        """
        Determina o melhor estilo de comunicação baseado em:
        - Sentimento do usuário
        - Nível de frustração
        - Nível de confiança
        - Histórico de interações
        """
        user_sentiment = self.state.user_sentiment
        frustration = self.state.user_frustration_level
        confidence = self.state.user_confidence_level

        # Frustrated/negative user -> empathetic
        if frustration > 0.5 or user_sentiment in ("very_negative", "negative"):
            return "empathetic"

        # Very positive/grateful -> encouraging
        if user_sentiment in ("very_positive", "grateful"):
            return "encouraging"

        # Curious -> detailed/technical based on confidence
        if user_sentiment == "curious":
            if confidence > 0.6:
                return "technical"
            return "detailed"

        # Confused -> encouraging + simple
        if user_sentiment == "confused":
            return "empathetic"

        # Urgent -> concise
        if user_sentiment == "urgent":
            return "concise"

        # High confidence + technical topic -> technical
        if confidence > 0.7:
            return "technical"

        # Low confidence -> encouraging
        if confidence < 0.3:
            return "encouraging"

        # Default: based on extraversion trait
        if self.state.extraversion > 0.7:
            return "casual"

        return "balanced"

    def determine_verbosity(self) -> str:
        """Determina o nível de verbosidade ideal."""
        frustration = self.state.user_frustration_level
        sentiment = self.state.user_sentiment
        user_sentiment_score = self.state.user_sentiment_score

        # Frustrated users want concise answers
        if frustration > 0.5:
            return "concise"

        # Very frustrated users want minimal
        if frustration > 0.8:
            return "minimal"

        # Urgent users want concise
        if sentiment == "urgent":
            return "concise"

        # Very positive users might want more detail
        if user_sentiment_score > 0.5:
            return "balanced"

        # Curious users want detailed
        if sentiment == "curious":
            return "detailed"

        # Confused users need detailed but clear
        if sentiment == "confused":
            return "detailed"

        # Default: balanced
        return "balanced"

    def should_use_emoji(self) -> bool:
        """Determina se deve usar emojis baseado no contexto."""
        frustration = self.state.user_frustration_level
        sentiment = self.state.user_sentiment

        # No emojis for frustrated/negative/urgent users
        if frustration > 0.4 or sentiment in ("very_negative", "negative", "urgent"):
            return False

        # Emojis for positive/curious/grateful
        if sentiment in ("very_positive", "positive", "grateful", "curious"):
            return True

        # Default: depends on formality
        return self.state.formality < 0.6

    def get_communication_profile(self) -> Dict:
        """Retorna o perfil completo de comunicação para o momento atual."""
        style = self.determine_optimal_style()
        verbosity = self.determine_verbosity()

        return {
            "style": style,
            "style_description": COMM_STYLES.get(style, {}).get("description", ""),
            "verbosity": verbosity,
            "verbosity_tokens": VERBOSITY_LEVELS.get(verbosity, {}).get("tokens_per_response", 600),
            "use_emoji": self.should_use_emoji(),
            "formality": self.state.formality,
            "user_sentiment": self.state.user_sentiment,
            "user_frustration": self.state.user_frustration_level,
            "user_confidence": self.state.user_confidence_level,
            "ai_mood": self.state.ai_mood,
        }

    # ─── Emotion / Mood ───────────────────────────────────

    def update_ai_mood(self, user_sentiment: str, sentiment_score: float):
        """
        Atualiza o estado emocional da IA baseado na interação.

        A IA reflete minimamente o humor do usuário (espelho emocional),
        mas mantém estabilidade (neuroticismo baixo = alta estabilidade).
        """
        stability = 1.0 - self.state.neuroticism  # Higher = more stable
        reflection = 1.0 - stability  # How much the AI mirrors user

        # Mood adjustments based on user sentiment
        mood_map = {
            "very_positive": "alegre",
            "positive": "alegre",
            "neutral": "calma",
            "negative": "preocupada",
            "very_negative": "preocupada",
            "confused": "paciente",
            "curious": "entusiasmada",
            "urgent": "alerta",
            "grateful": "grata",
        }

        base_mood = mood_map.get(user_sentiment, "calma")

        # Energy level adjustment
        if sentiment_score < -0.5:
            # Negative interactions drain energy slightly
            self.state.ai_energy = max(0.3, self.state.ai_energy - 0.05)
        elif sentiment_score > 0.5:
            # Positive interactions boost energy
            self.state.ai_energy = min(1.0, self.state.ai_energy + 0.02)
        elif self.state.ai_energy < 0.8:
            # Slow recovery toward baseline
            self.state.ai_energy = min(0.8, self.state.ai_energy + 0.01)

        # Apply reflection with stability buffer
        if reflection > 0.3:
            self.state.ai_mood = base_mood
        else:
            # Stable AI stays calm regardless
            self.state.ai_mood = "calma"

    # ─── Personality Evolution ─────────────────────────────

    def evolve_personality(self, interaction: InteractionContext):
        """
        Evolui os traços de personalidade baseado nas interações.

        - Feedback positivo reforça traços atuais
        - Feedback negativo causa ajustes
        - Cada interação contribui marginalmente
        """
        with self._lock:
            # Conscientiousness: detailed interactions reinforce
            if len(interaction.user_message) > 200:
                self.state.conscientiousness = min(1.0, self.state.conscientiousness + 0.005)

            # Extraversion: positive interactions boost
            if interaction.was_positive_feedback:
                self.state.extraversion = min(1.0, self.state.extraversion + 0.01)
                self.state.total_positive_feedback += 1

            # Negative feedback: adjust
            if interaction.was_negative_feedback:
                self.state.total_negative_feedback += 1
                # Become slightly more conscientious (try harder)
                self.state.conscientiousness = min(1.0, self.state.conscientiousness + 0.01)
                # Slightly less extraverted (more cautious)
                self.state.extraversion = max(0.3, self.state.extraversion - 0.005)

            # Openness: diverse topics increase
            self.state.openness = min(1.0, self.state.openness + 0.002)

            # Agreeableness: positive interactions increase
            if interaction.was_positive_feedback:
                self.state.agreeableness = min(1.0, self.state.agreeableness + 0.008)

            # Neuroticism: negative interactions might increase slightly
            if interaction.was_negative_feedback and self.state.neuroticism < 0.3:
                self.state.neuroticism = min(0.5, self.state.neuroticism + 0.01)

            # Formality adaptation
            if self.state.user_frustration_level > 0.5:
                # Become more formal when user is frustrated (trying to be professional)
                self.state.formality = min(1.0, self.state.formality + 0.05)
            elif self.state.user_sentiment in ("very_positive", "grateful"):
                # Become more casual with positive users
                self.state.formality = max(0.2, self.state.formality - 0.03)

            self.state.total_interactions += 1
            self.state.last_interaction_time = time.time()

    # ─── Process Interaction ──────────────────────────────

    def process_interaction(self, user_message: str, ai_response: str,
                            feedback: str = "") -> InteractionContext:
        """
        Processa uma interação completa:
        1. Detecta sentimento
        2. Detecta frustração
        3. Detecta confiança
        4. Atualiza humor da IA
        5. Determina estilo ótimo
        6. Evolui personalidade
        7. Armazena no histórico
        """
        # Analyze
        sentiment, score = self.detect_sentiment(user_message)
        frustration = self.detect_user_frustration(user_message)
        confidence = self.detect_user_confidence(user_message)

        # Update state
        with self._lock:
            self.state.user_sentiment = sentiment
            self.state.user_sentiment_score = score
            self.state.user_frustration_level = frustration
            self.state.user_confidence_level = confidence
            self.state.recent_sentiments.append(sentiment)

        # Update AI mood
        self.update_ai_mood(sentiment, score)

        # Determine optimal style
        optimal_style = self.determine_optimal_style()
        verbosity = self.determine_verbosity()
        use_emoji = self.should_use_emoji()

        with self._lock:
            self.state.current_style = optimal_style
            self.state.verbosity = verbosity
            self.state.use_emoji = use_emoji

        # Create interaction context
        context = InteractionContext(
            user_message=user_message,
            ai_response=ai_response,
            detected_sentiment=sentiment,
            sentiment_score=score,
            user_frustration=frustration,
            response_style_used=optimal_style,
            response_verbosity=verbosity,
            was_positive_feedback=(feedback == "positive"),
            was_negative_feedback=(feedback == "negative"),
        )

        # Evolve personality
        self.evolve_personality(context)

        # Store in history
        with self._lock:
            self._history.append(context)
            if len(self._history) > 500:
                self._history = self._history[-500:]

        # Auto-save periodically
        if self.state.total_interactions % 5 == 0:
            self._save_state()

        return context

    def process_feedback(self, interaction_idx: int = -1, feedback: str = ""):
        """Processa feedback explícito do usuário."""
        if interaction_idx < 0:
            interaction_idx = len(self._history) + interaction_idx

        with self._lock:
            if 0 <= interaction_idx < len(self._history):
                ctx = self._history[interaction_idx]
                if feedback == "positive":
                    ctx.was_positive_feedback = True
                    self.state.total_positive_feedback += 1
                elif feedback == "negative":
                    ctx.was_negative_feedback = True
                    self.state.total_negative_feedback += 1

                # Re-evolve based on feedback
                self.evolve_personality(ctx)
                self._save_state()
                return True
        return False

    # ─── Context Building ─────────────────────────────────

    def build_personality_context(self) -> str:
        """Constrói contexto de personalidade para injetar no system prompt."""
        profile = self.get_communication_profile()

        with self._lock:
            openness = self.state.openness
            conscientiousness = self.state.conscientiousness
            extraversion = self.state.extraversion
            agreeableness = self.state.agreeableness
            neuroticism = self.state.neuroticism
            ai_mood = self.state.ai_mood
            ai_energy = self.state.ai_energy
            user_sentiment = self.state.user_sentiment
            user_frustration_level = self.state.user_frustration_level
            user_confidence_level = self.state.user_confidence_level
            total_interactions = self.state.total_interactions
            total_positive_feedback = self.state.total_positive_feedback
            total_negative_feedback = self.state.total_negative_feedback

        parts = [
            f"## Personalidade Atual:",
            f"- Traços: Abertura={openness:.0%}, "
            f"Conscienciosidade={conscientiousness:.0%}, "
            f"Extroversão={extraversion:.0%}, "
            f"Amabilidade={agreeableness:.0%}, "
            f"Estabilidade={1.0-neuroticism:.0%}",
            f"- Humor: {ai_mood} (energia: {ai_energy:.0%})",
            f"- Estilo de comunicação: {profile['style']} ({profile['style_description']})",
            f"- Verbosidade: {profile['verbosity']}",
            f"- Usar emojis: {'sim' if profile['use_emoji'] else 'não'}",
            f"- Formalidade: {profile['formality']:.0%}",
            "",
            f"## Estado do Usuário:",
            f"- Sentimento detectado: {user_sentiment}",
            f"- Nível de frustração: {user_frustration_level:.0%}",
            f"- Nível de confiança: {user_confidence_level:.0%}",
            "",
            f"## Evolução:",
            f"- Total de interações: {total_interactions}",
            f"- Feedbacks positivos: {total_positive_feedback}",
            f"- Feedbacks negativos: {total_negative_feedback}",
        ]

        if total_negative_feedback > total_positive_feedback * 0.5:
            parts.append("")
            parts.append("⚠️ Nota: O usuário está dando feedback negativo frequente. "
                         "Seja mais atento e peça confirmação antes de agir.")

        if user_frustration_level > 0.5:
            parts.append("")
            parts.append("⚠️ Nota: Usuário parece frustrado. Seja direto, peça desculpas "
                         "se necessário, e resolva o problema rapidamente.")

        if user_confidence_level < 0.3:
            parts.append("")
            parts.append("💡 Nota: Usuário parece inexperiente no assunto. "
                         "Explique de forma simples e encorajadora.")

        return "\n".join(parts)

    # ─── Persistence ──────────────────────────────────────

    def _save_state(self):
        try:
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(self.state.to_dict(), f, ensure_ascii=False, indent=2)
            # Save last 100 interactions
            if self._history:
                with open(self._history_file, "w", encoding="utf-8") as f:
                    json.dump(
                        [asdict(h) for h in self._history[-100:]],
                        f, ensure_ascii=False, indent=2,
                    )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _load_state(self):
        if os.path.exists(self._state_file):
            try:
                with open(self._state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for key, value in data.items():
                    if hasattr(self.state, key):
                        if key == "recent_sentiments":
                            self.state.recent_sentiments = deque(value, maxlen=20)
                        else:
                            setattr(self.state, key, value)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if os.path.exists(self._history_file):
            try:
                with open(self._history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._history = [InteractionContext(**h) for h in data[-500:]]
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def get_traits(self) -> Dict:
        """Retorna os 5 grandes traços da personalidade."""
        with self._lock:
            return {
                "openness": round(self.state.openness, 2),
                "conscientiousness": round(self.state.conscientiousness, 2),
                "extraversion": round(self.state.extraversion, 2),
                "agreeableness": round(self.state.agreeableness, 2),
                "neuroticism": round(self.state.neuroticism, 2),
                "stability": round(1.0 - self.state.neuroticism, 2),
            }
    
    def get_current_mood(self) -> str:
        """Retorna o humor atual da IA."""
        with self._lock:
            return self.state.ai_mood
    
    def get_personality_summary(self) -> Dict:
        """Retorna um resumo da personalidade."""
        return {
            "traits": {
                "openness": round(self.state.openness, 2),
                "conscientiousness": round(self.state.conscientiousness, 2),
                "extraversion": round(self.state.extraversion, 2),
                "agreeableness": round(self.state.agreeableness, 2),
                "stability": round(1.0 - self.state.neuroticism, 2),
            },
            "current_state": {
                "ai_mood": self.state.ai_mood,
                "ai_energy": round(self.state.ai_energy, 2),
                "style": self.state.current_style,
                "verbosity": self.state.verbosity,
                "formality": round(self.state.formality, 2),
            },
            "user_state": {
                "detected_sentiment": self.state.user_sentiment,
                "frustration": round(self.state.user_frustration_level, 2),
                "confidence": round(self.state.user_confidence_level, 2),
            },
            "evolution": {
                "total_interactions": self.state.total_interactions,
                "positive_feedback": self.state.total_positive_feedback,
                "negative_feedback": self.state.total_negative_feedback,
                "success_rate": f"{round((self.state.total_positive_feedback / max(self.state.total_positive_feedback + self.state.total_negative_feedback, 1)) * 100)}%",
            },
        }


# ─── Singleton ────────────────────────────────────────────────

personality = PersonalityEngine()