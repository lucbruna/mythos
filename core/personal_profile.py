"""
╔══════════════════════════════════════════════════════════════╗
║          PERSONAL PROFILE - User Identity System             ║
╚══════════════════════════════════════════════════════════════╝

Sistema de perfil pessoal:
- Identidade do usuário e da IA
- Preferências e configurações pessoais
- Histórico de interações
- Personalização do comportamento
- Dados privados que nunca saem da máquina
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import threading
from typing import Optional
from dataclasses import dataclass, field, asdict

from core import config


@dataclass
class UserProfile:
    """Perfil do usuário."""
    name: str = ""
    nickname: str = ""
    preferred_language: str = "pt-BR"
    preferred_style: str = "detailed"  # concise, detailed, technical
    preferred_topics: list = field(default_factory=list)
    avoided_topics: list = field(default_factory=list)
    coding_level: str = "intermediate"  # beginner, intermediate, advanced, expert
    favorite_frameworks: list = field(default_factory=list)
    timezone: str = ""
    custom_notes: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


@dataclass
class AIIdentity:
    """Identidade da IA."""
    name: str = "MYTHOS"
    version: str = "2.0.0"
    personality: str = "confident"  # confident, friendly, formal, creative
    motto: str = "Evoluo a cada conversa"
    created_at: float = field(default_factory=time.time)
    total_interactions: int = 0
    evolution_level: float = 0.1  # 0.0 a 1.0


class PersonalProfile:
    """Gerencia perfil pessoal e identidade."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._dirty = False
        self._save_counter = 0
        self._save_interval = 5
        self.profiles_dir = os.path.join(config.DATA_DIR, "profiles")
        os.makedirs(self.profiles_dir, exist_ok=True)

        self.user_profile_file = os.path.join(self.profiles_dir, "user.json")
        self.ai_identity_file = os.path.join(self.profiles_dir, "ai_identity.json")
        self.interactions_file = os.path.join(self.profiles_dir, "interactions.json")

        self.user = UserProfile()
        self.ai = AIIdentity()
        self.interactions = []

        self._load_all()

    def _load_all(self):
        """Carrega todos os dados."""
        self.user = self._load_dataclass(self.user_profile_file, UserProfile)
        self.ai = self._load_dataclass(self.ai_identity_file, AIIdentity)
        if os.path.exists(self.interactions_file):
            try:
                with open(self.interactions_file, 'r', encoding='utf-8') as f:
                    self.interactions = json.load(f)
            except Exception:
                self.interactions = []

    def _load_dataclass(self, path: str, cls):
        """Carrega um dataclass de um arquivo JSON."""
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except Exception:
            return cls()

    def _mark_dirty(self):
        self._dirty = True
        self._save_counter += 1
        if self._save_counter >= self._save_interval:
            self._flush()

    def _flush(self):
        if not self._dirty:
            return
        self._save_dataclass(self.user_profile_file, self.user)
        self._save_dataclass(self.ai_identity_file, self.ai)
        try:
            with open(self.interactions_file, 'w', encoding='utf-8') as f:
                json.dump(self.interactions[-1000:], f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        self._dirty = False
        self._save_counter = 0

    def _save_all(self):
        self._flush()

    def _save_dataclass(self, path: str, obj):
        """Salva um dataclass em JSON."""
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(asdict(obj), f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── User Profile ──────────────────────────────────────

    def set_user_name(self, name: str):
        with self._lock:
            self.user.name = name
            self.user.last_active = time.time()
            self._mark_dirty()

    def set_user_nickname(self, nickname: str):
        with self._lock:
            self.user.nickname = nickname
            self._mark_dirty()

    def update_preferences(self, **kwargs):
        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self.user, key):
                    setattr(self.user, key, value)
            self.user.last_active = time.time()
            self._mark_dirty()

    def add_preferred_topic(self, topic: str):
        with self._lock:
            if topic not in self.user.preferred_topics:
                self.user.preferred_topics.append(topic)
                self._mark_dirty()

    def add_favorite_framework(self, framework: str):
        with self._lock:
            if framework not in self.user.favorite_frameworks:
                self.user.favorite_frameworks.append(framework)
                self._mark_dirty()

    def add_custom_note(self, key: str, value: str):
        with self._lock:
            self.user.custom_notes[key] = value
            self._mark_dirty()

    # ─── AI Identity ───────────────────────────────────────

    def set_ai_name(self, name: str):
        with self._lock:
            self.ai.name = name
            self._mark_dirty()

    def set_ai_personality(self, personality: str):
        with self._lock:
            self.ai.personality = personality
            self._mark_dirty()

    def increment_interactions(self):
        with self._lock:
            self.ai.total_interactions += 1
            self.user.last_active = time.time()
            import math
            self.ai.evolution_level = min(1.0, 0.1 + 0.9 * (1 - math.exp(-self.ai.total_interactions / 100)))
            self._mark_dirty()

    # ─── Interactions ──────────────────────────────────────

    def log_interaction(self, user_msg: str, ai_response: str, tools_used: list = None):
        with self._lock:
            entry = {
                "user": user_msg[:500],
                "ai": ai_response[:500],
                "tools": tools_used or [],
                "timestamp": time.time()
            }
            self.interactions.append(entry)
            if len(self.interactions) > 1000:
                self.interactions = self.interactions[-1000:]
            self.increment_interactions()

    def get_recent_interactions(self, limit: int = 10) -> list:
        return self.interactions[-limit:]

    # ─── Context Building ──────────────────────────────────

    def build_personal_context(self) -> str:
        parts = []

        if self.user.name:
            parts.append(f"## Seu Usuário:\n- Nome: {self.user.name}")
            if self.user.nickname:
                parts[-1] += f" (prefere ser chamado de {self.user.nickname})"
        if self.user.coding_level:
            parts.append(f"- Nível de código: {self.user.coding_level}")
        if self.user.favorite_frameworks:
            parts.append(f"- Frameworks favoritos: {', '.join(self.user.favorite_frameworks[:5])}")
        if self.user.preferred_topics:
            parts.append(f"- Tópicos de interesse: {', '.join(self.user.preferred_topics[:5])}")

        level = self.ai.evolution_level
        if level >= 0.8:
            self.ai.motto = "Domínio absoluto - evolução máxima"
        elif level >= 0.6:
            self.ai.motto = "Evolução avançada - sempre aprendendo"
        elif level >= 0.4:
            self.ai.motto = "Crescendo a cada interação"
        elif level >= 0.2:
            self.ai.motto = "Praticando e evoluindo"
        else:
            self.ai.motto = "Iniciando jornada de aprendizado"

        parts.append(
            f"\n## Sua Evolução:\n"
            f"- Nome: {self.ai.name} v{self.ai.version}\n"
            f"- Personalidade: {self.ai.personality}\n"
            f"- Total de interações: {self.ai.total_interactions}\n"
            f"- Nível de evolução: {level:.0%}\n"
            f"- Lema: \"{self.ai.motto}\""
        )

        if self.user.custom_notes:
            notes = "\n".join(f"  - {k}: {v}" for k, v in self.user.custom_notes.items())
            parts.append(f"\n## Notas Pessoais:\n{notes}")

        return "\n".join(parts)

    def get_profile_summary(self) -> dict:
        return {
            "user": {
                "name": self.user.name,
                "nickname": self.user.nickname,
                "level": self.user.coding_level,
                "frameworks": self.user.favorite_frameworks,
                "topics": self.user.preferred_topics,
            },
            "ai": {
                "name": self.ai.name,
                "version": self.ai.version,
                "personality": self.ai.personality,
                "evolution": f"{self.ai.evolution_level:.0%}",
                "interactions": self.ai.total_interactions,
            }
        }


# Singleton
profile = PersonalProfile()