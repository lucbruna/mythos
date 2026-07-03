"""
╔══════════════════════════════════════════════════════════════╗
║     REAL-TIME LEARNING - Adaptive Behavior from Feedback     ║
║     Aprende e adapta comportamento instantaneamente          ║
╚══════════════════════════════════════════════════════════════╝

Sistema de aprendizado em tempo real que:
1. Captura feedback explícito do usuário (positivo/negativo)
2. Aprende regras de comportamento adaptativas
3. Ajusta respostas futuras baseado em preferências aprendidas
4. Mantém um "modelo do usuário" que melhora a cada interação
5. Detecta padrões de sucesso/fracasso e otimiza respostas
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import threading
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field, asdict
from collections import defaultdict, deque

from core import config


@dataclass
class LearningRule:
    """Uma regra de comportamento aprendida."""
    id: str = ""
    category: str = ""  # response_style, verbosity, tool_preference, topic_depth
    trigger_pattern: str = ""
    action: str = ""
    confidence: float = 0.5
    times_applied: int = 0
    times_successful: int = 0
    created_at: float = field(default_factory=time.time)
    last_applied: float = 0.0
    source_interaction: str = ""

    @property
    def success_rate(self) -> float:
        total = self.times_successful + max(0, self.times_applied - self.times_successful)
        if total == 0:
            return 0.0
        return self.times_successful / total


@dataclass
class UserModel:
    """Modelo aprendido do usuário."""
    user_id: str = "default"
    communication_style_preference: str = ""  # formal, casual, technical, etc.
    verbosity_preference: str = ""  # concise, balanced, detailed
    topics_of_interest: List[str] = field(default_factory=list)
    topics_to_avoid: List[str] = field(default_factory=list)
    preferred_language: str = "pt-BR"
    response_templates_liked: List[str] = field(default_factory=list)
    response_templates_disliked: List[str] = field(default_factory=list)
    interaction_count: int = 0
    positive_feedback_count: int = 0
    negative_feedback_count: int = 0
    last_feedback_time: float = 0.0
    consecutive_positive: int = 0
    consecutive_negative: int = 0
    average_response_time: float = 0.0  # How fast user responds
    common_request_types: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    learned_rules: List[str] = field(default_factory=list)  # Rule IDs

    def to_dict(self) -> Dict:
        result = asdict(self)
        result["common_request_types"] = dict(self.common_request_types)
        return result


class RealTimeLearner:
    """
    Sistema de aprendizado em tempo real.

    Como funciona:
    1. Cada interação gera feedback implícito (sucesso/fracasso da tarefa)
    2. Feedback explícito do usuário reforça ou corrige comportamento
    3. Regras de comportamento são criadas/atualizadas dinamicamente
    4. O "modelo do usuário" evolui continuamente
    5. O sistema adapta respostas futuras instantaneamente

    Exemplos de aprendizado:
    - Se usuário sempre gosta de respostas concisas → ajusta verbosidade
    - Se usuário sempre pergunta sobre Python → prioriza tópicos Python
    - Se usuário dá feedback negativo em respostas longas → encurta
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rules: Dict[str, LearningRule] = {}
        self._user_models: Dict[str, UserModel] = {}
        self._feedback_history: deque = deque(maxlen=200)
        self._adaptive_params: Dict[str, Any] = {
            "verbosity": None,  # None = auto-detect
            "style": None,
            "formality": None,
            "use_examples": None,
            "use_code_snippets": None,
            "explanation_depth": None,
        }

        # Persistence
        self._data_dir = os.path.join(config.DATA_DIR, "real_time_learning")
        os.makedirs(self._data_dir, exist_ok=True)
        self._rules_file = os.path.join(self._data_dir, "rules.json")
        self._models_file = os.path.join(self._data_dir, "user_models.json")
        self._params_file = os.path.join(self._data_dir, "adaptive_params.json")

        self._load_all()

    # ─── Feedback Processing ─────────────────────────────

    def process_feedback(self, user_message: str, ai_response: str,
                          success: bool, feedback: str = "",
                          user_id: str = "default",
                          metadata: Dict = None) -> Dict:
        """
        Processa feedback e aprende com ele.

        Args:
            user_message: Mensagem do usuário
            ai_response: Resposta da IA
            success: Se a tarefa foi bem-sucedida
            feedback: "positive", "negative", ou ""
            user_id: Identificador do usuário
            metadata: Metadados adicionais

        Returns:
            Dict com regras aprendidas/atualizadas
        """
        feedback_entry = {
            "timestamp": time.time(),
            "user_message": user_message[:200],
            "success": success,
            "feedback": feedback,
            "user_id": user_id,
            "metadata": metadata or {},
        }

        with self._lock:
            self._feedback_history.append(feedback_entry)

        # Get or create user model
        user = self._get_or_create_user(user_id)

        with self._lock:
            user.interaction_count += 1
            if feedback == "positive":
                user.positive_feedback_count += 1
                user.consecutive_positive += 1
                user.consecutive_negative = 0
            elif feedback == "negative":
                user.negative_feedback_count += 1
                user.consecutive_negative += 1
                user.consecutive_positive = 0

            user.last_feedback_time = time.time()

            # Update common request types
            request_type = self._detect_request_type(user_message)
            if request_type:
                user.common_request_types[request_type] = (
                    user.common_request_types.get(request_type, 0) + 1
                )

        # Learn rules from this interaction
        new_rules = self._learn_from_interaction(
            user_message, ai_response, success, feedback, user_id, user
        )

        # Update adaptive parameters
        self._update_adaptive_params(user)

        # Auto-save periodically
        if user.interaction_count % 3 == 0:
            self._save_all()

        return {
            "user_id": user_id,
            "new_rules": len(new_rules),
            "total_rules": len(self._rules),
            "user_interactions": user.interaction_count,
            "user_positive_rate": f"{round((user.positive_feedback_count / max(user.positive_feedback_count + user.negative_feedback_count, 1)) * 100)}%",
            "consecutive_negative": user.consecutive_negative,
        }

    def _learn_from_interaction(self, user_message: str, ai_response: str,
                                  success: bool, feedback: str,
                                  user_id: str, user: UserModel) -> List[str]:
        """Extrai regras de aprendizado de uma interação."""
        new_rule_ids = []

        # Rule 1: If user gave positive feedback, reinforce current style
        if feedback == "positive" or (success and not feedback):
            # Detect what worked
            style_used = self._detect_style_used(ai_response)
            rule = self._find_or_create_rule(
                category="response_style",
                trigger_pattern=f"user_happy_with_{style_used}",
                action=f"use_{style_used}_style",
                confidence_boost=0.1,
            )
            rule.times_successful += 1
            new_rule_ids.append(rule.id)

            # Pattern: if user message is short and positive -> concise works
            if len(user_message) < 50 and feedback == "positive":
                rule2 = self._find_or_create_rule(
                    category="verbosity",
                    trigger_pattern="short_query_positive_feedback",
                    action="use_concise_response",
                    confidence_boost=0.15,
                )
                rule2.times_successful += 1
                new_rule_ids.append(rule2.id)

        # Rule 2: If user gave negative feedback, adjust
        if feedback == "negative":
            # Detect what didn't work
            style_used = self._detect_style_used(ai_response)
            verbosity = self._detect_verbosity(ai_response)

            # Rule: avoid this style
            rule = self._find_or_create_rule(
                category="response_style",
                trigger_pattern=f"user_unhappy_with_{style_used}",
                action=f"avoid_{style_used}_style",
                confidence_boost=0.05,
            )
            new_rule_ids.append(rule.id)

            # If response was long -> user might want shorter
            if len(ai_response) > 1000:
                rule2 = self._find_or_create_rule(
                    category="verbosity",
                    trigger_pattern="long_response_negative_feedback",
                    action="reduce_verbosity",
                    confidence_boost=0.2,
                )
                new_rule_ids.append(rule2.id)

            user.response_templates_disliked.append(style_used)

        # Rule 3: Detect topic preferences
        topics = self._detect_topics(user_message)
        for topic in topics:
            if feedback == "positive" or success:
                if topic not in user.topics_of_interest:
                    user.topics_of_interest.append(topic)
            elif feedback == "negative":
                if topic not in user.topics_to_avoid:
                    user.topics_to_avoid.append(topic)
                    rule = self._find_or_create_rule(
                        category="topic_depth",
                        trigger_pattern=f"avoid_topic_{topic}",
                        action=f"minimize_topic_{topic}",
                        confidence_boost=0.1,
                    )
                    new_rule_ids.append(rule.id)

        # Rule 4: Consecutive negative feedback -> big adjustment needed
        if user.consecutive_negative >= 2:
            rule = self._find_or_create_rule(
                category="response_style",
                trigger_pattern="consecutive_negative_feedback",
                action="ask_user_preference_directly",
                confidence_boost=0.3,
            )
            new_rule_ids.append(rule.id)

        # Update user's learned rules
        user.learned_rules.extend(new_rule_ids)
        user.learned_rules = list(set(user.learned_rules))  # Deduplicate

        self._save_rules()
        return new_rule_ids

    def _find_or_create_rule(self, category: str, trigger_pattern: str,
                               action: str,
                               confidence_boost: float = 0.1) -> LearningRule:
        """Find existing rule or create new one."""
        rule_id = f"rule_{category}_{trigger_pattern[:30]}"

        with self._lock:
            if rule_id in self._rules:
                rule = self._rules[rule_id]
                rule.times_applied += 1
                rule.confidence = min(1.0, rule.confidence + confidence_boost)
                rule.last_applied = time.time()
                return rule

            rule = LearningRule(
                id=rule_id,
                category=category,
                trigger_pattern=trigger_pattern,
                action=action,
                confidence=0.3 + confidence_boost,
                times_applied=1,
            )
            self._rules[rule_id] = rule
            return rule

    # ─── Adaptive Parameter Updates ──────────────────────

    def _update_adaptive_params(self, user: UserModel):
        """Updates adaptive parameters based on user model."""
        with self._lock:
            # Verbosity: check rules and user model
            concise_rules = [
                r for r in self._rules.values()
                if r.category == "verbosity" and "reduce" in r.action
                and r.confidence > 0.5
            ]
            if concise_rules:
                self._adaptive_params["verbosity"] = "concise"
            elif user.consecutive_positive > 3:
                self._adaptive_params["verbosity"] = None  # Auto
            else:
                self._adaptive_params["verbosity"] = None

            # Style: prefer styles that got positive feedback
            style_rules = [
                r for r in self._rules.values()
                if r.category == "response_style"
                and r.confidence > 0.5
            ]
            avoid_styles = [
                r.action.replace("avoid_", "").replace("_style", "")
                for r in style_rules if "avoid" in r.action
            ]
            prefer_styles = [
                r.action.replace("use_", "").replace("_style", "")
                for r in style_rules if "use" in r.action
            ]

            if prefer_styles:
                self._adaptive_params["style"] = prefer_styles[-1]
            if avoid_styles:
                self._adaptive_params["avoid_styles"] = avoid_styles

            # Use examples: if user asks for examples
            if user.common_request_types.get("request_example", 0) > 2:
                self._adaptive_params["use_examples"] = True

            # Code snippets
            if user.common_request_types.get("coding", 0) > 3:
                self._adaptive_params["use_code_snippets"] = True

    def get_adaptive_params(self) -> Dict:
        """Retorna parâmetros adaptativos atuais."""
        with self._lock:
            return dict(self._adaptive_params)

    def get_learning_context(self, user_id: str = "default") -> str:
        """Constrói contexto de aprendizado para injetar no system prompt."""
        user = self._get_or_create_user(user_id)
        params = self.get_adaptive_params()
        parts = []

        # User model summary
        parts.append(f"## Modelo do Usuário ({user_id}):")
        parts.append(f"- Interações: {user.interaction_count}")
        parts.append(f"- Feedback positivo: {user.positive_feedback_count}")
        parts.append(f"- Feedback negativo: {user.negative_feedback_count}")

        if user.topics_of_interest:
            parts.append(f"- Tópicos de interesse: {', '.join(user.topics_of_interest[-5:])}")

        # Adaptive recommendations
        if params.get("verbosity") == "concise":
            parts.append("💡 Recomendação: Usuário prefere respostas mais curtas e diretas.")

        if params.get("avoid_styles"):
            parts.append(f"⚠️ Evitar estilos: {', '.join(params['avoid_styles'])}")

        if params.get("use_examples"):
            parts.append("💡 Usuário aprecia exemplos práticos.")

        if params.get("use_code_snippets"):
            parts.append("💡 Incluir trechos de código nas respostas.")

        # Consecutive negative feedback warning
        if user.consecutive_negative >= 2:
            parts.append("")
            parts.append("⚠️ ALERTA: Usuário deu feedback negativo consecutivo! "
                         "Mude a abordagem. Pergunte o que ele prefere.")

        return "\n".join(parts)

    # ─── Detection Helpers ───────────────────────────────

    def _detect_style_used(self, text: str) -> str:
        """Detecta qual estilo de comunicação foi usado."""
        # Simple heuristic based on response characteristics
        if len(text) < 200:
            return "concise"
        if "```" in text or "def " in text or "class " in text:
            return "technical"
        if "!" in text or "😊" in text or "👋" in text:
            return "casual"
        if "Caro" in text or "Prezado" in text or "Sr." in text:
            return "formal"
        if "parabéns" in text or "ótimo" in text or "continue" in text:
            return "encouraging"
        return "balanced"

    def _detect_verbosity(self, text: str) -> str:
        """Detecta nível de verbosidade."""
        length = len(text)
        if length < 200:
            return "minimal"
        if length < 500:
            return "concise"
        if length < 1000:
            return "balanced"
        if length < 2000:
            return "detailed"
        return "comprehensive"

    def _detect_request_type(self, message: str) -> str:
        """Detecta o tipo de requisição do usuário."""
        msg = message.lower()
        if any(w in msg for w in ["código", "code", "função", "implemente", "app"]):
            return "coding"
        if any(w in msg for w in ["exemplo", "mostre", "demo"]):
            return "request_example"
        if any(w in msg for w in ["explique", "o que é", "significa", "como funciona"]):
            return "request_explanation"
        if any(w in msg for w in ["crie", "desenhe", "figura", "imagem"]):
            return "creative"
        if any(w in msg for w in ["pesquise", "busque", "encontre"]):
            return "research"
        if "?" in msg:
            return "question"
        return "general"

    def _detect_topics(self, message: str) -> List[str]:
        """Detecta tópicos na mensagem."""
        topics = []
        msg = message.lower()

        topic_keywords = {
            "python": ["python", "django", "flask", "pip"],
            "javascript": ["javascript", "js", "node", "react", "vue"],
            "web": ["html", "css", "frontend", "backend", "api"],
            "data": ["dados", "database", "sql", "analise"],
            "devops": ["docker", "kubernetes", "deploy", "nuvem"],
            "ai": ["ia", "inteligência", "machine learning", "rede neural"],
            "matematica": ["matemática", "calcular", "algebra", "geometria"],
            "educacao": ["prova", "escola", "aula", "ensino", "aluno"],
        }

        for topic, keywords in topic_keywords.items():
            if any(kw in msg for kw in keywords):
                topics.append(topic)

        return topics[:3]

    # ─── User Model Management ───────────────────────────

    def _get_or_create_user(self, user_id: str) -> UserModel:
        with self._lock:
            if user_id not in self._user_models:
                self._user_models[user_id] = UserModel(user_id=user_id)
            return self._user_models[user_id]

    def get_user_summary(self, user_id: str = "default") -> Dict:
        """Retorna resumo do modelo do usuário."""
        user = self._get_or_create_user(user_id)
        total_feedback = user.positive_feedback_count + user.negative_feedback_count
        return {
            "interactions": user.interaction_count,
            "positive_feedback": user.positive_feedback_count,
            "negative_feedback": user.negative_feedback_count,
            "satisfaction_rate": f"{(user.positive_feedback_count / max(total_feedback, 1)) * 100:.0f}%",
            "consecutive_positive": user.consecutive_positive,
            "consecutive_negative": user.consecutive_negative,
            "topics_of_interest": user.topics_of_interest[-5:],
            "common_requests": dict(
                sorted(user.common_request_types.items(),
                       key=lambda x: x[1], reverse=True)[:5]
            ),
            "learned_rules_count": len(user.learned_rules),
        }

    # ─── Stats ────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            total_rules = len(self._rules)
            high_confidence = sum(
                1 for r in self._rules.values() if r.confidence > 0.7
            )
            return {
                "total_rules": total_rules,
                "high_confidence_rules": high_confidence,
                "total_users": len(self._user_models),
                "total_feedback_entries": len(self._feedback_history),
                "adaptive_params": self._adaptive_params,
                "rules_by_category": dict(
                    sorted(
                        {
                            cat: sum(1 for r in self._rules.values() if r.category == cat)
                            for cat in set(r.category for r in self._rules.values())
                        }.items(),
                        key=lambda x: x[1], reverse=True,
                    )
                ),
            }

    # ─── Persistence ──────────────────────────────────────

    def _save_all(self):
        self._save_rules()
        self._save_models()
        self._save_params()

    def _save_rules(self):
        try:
            with open(self._rules_file, "w", encoding="utf-8") as f:
                json.dump(
                    {rid: asdict(r) for rid, r in self._rules.items()},
                    f, ensure_ascii=False, indent=2,
                )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _save_models(self):
        try:
            with open(self._models_file, "w", encoding="utf-8") as f:
                json.dump(
                    {uid: m.to_dict() for uid, m in self._user_models.items()},
                    f, ensure_ascii=False, indent=2,
                )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _save_params(self):
        try:
            with open(self._params_file, "w", encoding="utf-8") as f:
                json.dump(self._adaptive_params, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _load_all(self):
        self._load_rules()
        self._load_models()
        self._load_params()

    def _load_rules(self):
        if os.path.exists(self._rules_file):
            try:
                with open(self._rules_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for rid, rdata in data.items():
                    self._rules[rid] = LearningRule(**rdata)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _load_models(self):
        if os.path.exists(self._models_file):
            try:
                with open(self._models_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for uid, mdata in data.items():
                    model = UserModel(**mdata)
                    # Restore defaultdict
                    model.common_request_types = defaultdict(int, mdata.get("common_request_types", {}))
                    self._user_models[uid] = model
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _load_params(self):
        if os.path.exists(self._params_file):
            try:
                with open(self._params_file, "r", encoding="utf-8") as f:
                    self._adaptive_params = json.load(f)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)


# ─── Singleton ────────────────────────────────────────────────

real_time_learner = RealTimeLearner()