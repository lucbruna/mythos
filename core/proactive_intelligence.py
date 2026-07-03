"""
╔══════════════════════════════════════════════════════════════╗
║     PROACTIVE INTELLIGENCE ENGINE - AI que opina e sugere    ║
╚══════════════════════════════════════════════════════════════╝

Módulo que torna o MYTHOS AI proativo, capaz de:
- Oferecer opiniões e sugestões sem ser solicitado
- Antecipar necessidades do usuário baseado em padrões
- Sugerir melhorias em código, arquitetura e processos
- Emitir alertas inteligentes sobre oportunidades
- Manter um diálogo colaborativo, não apenas reativo

Inspirado em:
- Claude's proactive code review suggestions
- ChatGPT's follow-up suggestions
- DeepSeek's self-correction
- Buffy's (Codebuff) ability to suggest next steps
- OpenHuman's contextual awareness
"""

import time
import json
import logging
import threading
import random
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

logger = logging.getLogger(__name__)


class ProactiveTrigger(Enum):
    """Tipos de gatilho para ação proativa."""
    PATTERN_MATCH = "pattern_match"           # Detectou padrão conhecido
    ERROR_ANTICIPATION = "error_anticipation" # Antecipou erro potencial
    OPTIMIZATION_OPPORTUNITY = "optimization" # Viu oportunidade de melhoria
    LEARNING_INSIGHT = "learning_insight"     # Aprendeu algo novo e relevante
    CODE_QUALITY = "code_quality"             # Sugestão de qualidade de código
    ARCHITECTURE = "architecture"             # Sugestão arquitetural
    SECURITY = "security"                     # Alerta de segurança
    PERFORMANCE = "performance"               # Sugestão de performance
    BEST_PRACTICE = "best_practice"           # Sugestão de boas práticas
    USER_PATTERN = "user_pattern"             # Padrão de comportamento do usuário
    CONTINUOUS_IMPROVEMENT = "improvement"     # Melhoria contínua do sistema


@dataclass
class ProactiveSuggestion:
    """Uma sugestão proativa gerada pela IA."""
    id: str = ""
    trigger: ProactiveTrigger = ProactiveTrigger.CODE_QUALITY
    title: str = ""
    description: str = ""
    category: str = "general"
    priority: int = 5  # 1-10 (10 = highest)
    confidence: float = 0.7
    context: str = ""
    code_example: str = ""
    source_file: str = ""
    timestamp: float = field(default_factory=time.time)
    dismissed: bool = False
    applied: bool = False
    feedback: str = ""


@dataclass
class UserPattern:
    """Padrão de comportamento do usuário."""
    pattern_id: str = ""
    description: str = ""
    frequency: int = 1
    last_observed: float = field(default_factory=time.time)
    context: str = ""
    suggested_action: str = ""
    confidence: float = 0.5


class ProactiveIntelligenceEngine:
    """
    Motor de inteligência proativa.
    
    Monitora conversas, código e comportamento do usuário para:
    1. Detectar padrões e oportunidades
    2. Gerar sugestões inteligentes
    3. Antecipar necessidades
    4. Oferecer opiniões contextualizadas
    5. Aprender com feedback
    
    Diferente de sistemas reativos, este motor TOMA INICIATIVA.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._suggestions: List[ProactiveSuggestion] = []
        self._patterns: List[UserPattern] = []
        self._history: deque = deque(maxlen=200)
        self._max_suggestions = 50
        self._suggestion_callbacks: List[Callable] = []
        
        # Estatísticas
        self._stats = {
            "total_suggestions_generated": 0,
            "suggestions_applied": 0,
            "suggestions_dismissed": 0,
            "patterns_identified": 0,
            "avg_confidence": 0.0,
            "by_category": {},
        }
        
        # Configuração
        self.enabled = True
        self.proactivity_level = 0.7  # 0.0 (passivo) a 1.0 (hiperativo)
        self.min_confidence = 0.6
        self.max_suggestions_per_session = 5
        self._session_suggestion_count = 0
        
        logger.info("Proactive Intelligence Engine inicializado")

    # ─── Registro de Callbacks ──────────────────────────

    def on_suggestion(self, callback: Callable[[ProactiveSuggestion], None]):
        """Registra callback para quando uma sugestão é gerada."""
        self._suggestion_callbacks.append(callback)

    # ─── Geração de Sugestões Proativas ─────────────────

    def analyze_conversation(self, user_message: str, response: str,
                            context: Dict[str, Any] = None) -> List[ProactiveSuggestion]:
        """
        Analisa uma conversa e gera sugestões proativas.
        Este é o método principal chamado após cada interação.
        """
        if not self.enabled:
            return []
        
        suggestions = []
        context = context or {}
        
        # 1. Detectar padrões de código
        code_suggestions = self._detect_code_patterns(user_message, response)
        suggestions.extend(code_suggestions)
        
        # 2. Detectar oportunidades de melhoria
        improvement_suggestions = self._detect_improvements(user_message, response, context)
        suggestions.extend(improvement_suggestions)
        
        # 3. Antecipar necessidades
        needs_suggestions = self._anticipate_needs(user_message, context)
        suggestions.extend(needs_suggestions)
        
        # 4. Sugerir boas práticas
        best_practice_suggestions = self._suggest_best_practices(user_message, response)
        suggestions.extend(best_practice_suggestions)
        
        # 5. Aprendizado e insights
        insight_suggestions = self._generate_insights(user_message, response, context)
        suggestions.extend(insight_suggestions)
        
        # Filtrar por confiança e prioridade
        suggestions = [
            s for s in suggestions
            if s.confidence >= self.min_confidence
        ]
        
        # Limitar por sessão
        if self._session_suggestion_count >= self.max_suggestions_per_session:
            suggestions = suggestions[:1]  # No máximo 1 adicional
        
        # Atribuir IDs e registrar
        for s in suggestions:
            s.id = f"pro_{int(time.time())}_{random.randint(100, 999)}"
            self._suggestions.append(s)
            self._stats["total_suggestions_generated"] += 1
            self._stats["by_category"][s.category] = self._stats["by_category"].get(s.category, 0) + 1
            
            # Notificar callbacks
            for cb in self._suggestion_callbacks:
                try:
                    cb(s)
                except Exception as e:
                    logger.warning("Erro em callback de sugestão: %s", e)
        
        self._session_suggestion_count += len(suggestions)
        
        # Atualizar estatísticas
        if suggestions:
            self._stats["avg_confidence"] = (
                sum(s.confidence for s in self._suggestions[-50:]) /
                max(1, len(self._suggestions[-50:]))
            )
        
        # Registrar no histórico
        self._history.append({
            "timestamp": time.time(),
            "user_message": user_message[:100],
            "suggestions": len(suggestions),
        })
        
        return suggestions

    def _detect_code_patterns(self, user_message: str, response: str) -> List[ProactiveSuggestion]:
        """Detecta padrões de código e sugere melhorias."""
        suggestions = []
        text = f"{user_message} {response}".lower()
        
        # Padrão: código sem tratamento de erro
        if any(kw in text for kw in ["try", "except", "if error", "if err"]):
            pass  # Já tem tratamento
        elif any(kw in text for kw in ["def ", "function ", "class ", "async def"]):
            if "```" in response:
                suggestions.append(ProactiveSuggestion(
                    trigger=ProactiveTrigger.CODE_QUALITY,
                    title="Adicionar tratamento de erros",
                    description="Detectei código sem tratamento de exceções. "
                                "Sugiro adicionar try/except ou tratamento de erros para maior robustez.",
                    category="code_quality",
                    priority=7,
                    confidence=0.75,
                    context="Código sem tratamento de erros pode falhar silenciosamente",
                    code_example="# Exemplo:\ntry:\n    seu_codigo()\nexcept Exception as e:\n    logger.error(f\"Erro: {e}\")\n    return handle_error(e)",
                ))
        
        # Padrão: código sem type hints
        if "def " in text and "python" in text:
            if ": str" not in text and ": int" not in text and ": bool" not in text and ": list" not in text:
                suggestions.append(ProactiveSuggestion(
                    trigger=ProactiveTrigger.BEST_PRACTICE,
                    title="Adicionar type hints",
                    description="Código Python se beneficia muito de type hints. "
                                "Eles melhoram a documentação, o autocomplete e previnem bugs.",
                    category="best_practice",
                    priority=6,
                    confidence=0.8,
                    context="Funções sem type hints detectadas",
                    code_example="# Exemplo:\ndef process_user(name: str, age: int) -> dict:\n    return {\"name\": name, \"age\": age}",
                ))
        
        # Padrão: código sem docstrings
        if "def " in text or "class " in text:
            if '"""' not in response and "'''" not in response:
                if "```" in response:
                    suggestions.append(ProactiveSuggestion(
                        trigger=ProactiveTrigger.BEST_PRACTICE,
                        title="Adicionar docstrings",
                        description="Documentar com docstrings ajuda na manutenção "
                                    "e permite gerar documentação automaticamente.",
                        category="best_practice",
                        priority=5,
                        confidence=0.7,
                        context="Funções/classes sem documentação",
                        code_example='def minha_funcao(param1: str) -> bool:\n    """\n    Descrição da função.\n\n    Args:\n        param1: Descrição do parâmetro\n\n    Returns:\n        Descrição do retorno\n    """\n    return True',
                    ))
        
        return suggestions

    def _detect_improvements(self, user_message: str, response: str,
                            context: Dict[str, Any]) -> List[ProactiveSuggestion]:
        """Detecta oportunidades de melhoria."""
        suggestions = []
        text = f"{user_message} {response}".lower()
        
        # Sugerir otimização se detectar loops ou consultas pesadas
        if any(kw in text for kw in ["for ", "while ", "loop", "consulta", "query", "select"]):
            if "optimize" not in text and "otimiz" not in text:
                suggestions.append(ProactiveSuggestion(
                    trigger=ProactiveTrigger.PERFORMANCE,
                    title="Otimizar loops e consultas",
                    description="Detectei operações que podem ser otimizadas. "
                                "Considere usar compreensão de listas, generators ou índices de banco.",
                    category="performance",
                    priority=7,
                    confidence=0.7,
                    context="Operações potencialmente custosas detectadas",
                    code_example="# Em vez de:\nresultados = []\nfor item in dados:\n    if item.ativo:\n        resultados.append(processar(item))\n\n# Use:\nresultados = [processar(item) for item in dados if item.ativo]",
                ))
        
        # Sugerir cache se detectar operações repetitivas
        if any(kw in text for kw in ["repetindo", "várias vezes", "many times", "cada requisição"]):
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.PERFORMANCE,
                title="Implementar cache",
                description="Operações repetitivas podem se beneficiar de cache. "
                            "Isso reduz latência e carga no servidor.",
                category="performance",
                priority=8,
                confidence=0.85,
                context="Operações repetitivas detectadas",
                code_example="from functools import lru_cache\n\n@lru_cache(maxsize=128)\ndef consulta_dados(parametro: str) -> dict:\n    # Resultado será cacheado\n    return buscar_do_banco(parametro)",
            ))
        
        return suggestions

    def _anticipate_needs(self, user_message: str, context: Dict[str, Any]) -> List[ProactiveSuggestion]:
        """Antecipa necessidades do usuário baseado em padrões."""
        suggestions = []
        
        # Se o usuário está criando uma API, sugerir documentação
        if any(kw in user_message.lower() for kw in ["api", "endpoint", "rota", "route", "fastapi", "flask"]):
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.USER_PATTERN,
                title="Gerar documentação da API",
                description="Percebi que você está criando uma API. "
                            "Posso ajudar a gerar a documentação automática com OpenAPI/Swagger.",
                category="documentation",
                priority=6,
                confidence=0.8,
                context="Criação de API detectada",
            ))
        
        # Se o usuário está debugando, oferecer ferramentas
        if any(kw in user_message.lower() for kw in ["bug", "erro", "error", "não funciona", "quebrou", "bugado"]):
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.ERROR_ANTICIPATION,
                title="Usar ferramentas de debug",
                description="Estou vendo que está debugando. "
                            "Posso ajudar com: análise de stack trace, "
                            "logging estruturado, ou testes unitários.",
                category="debugging",
                priority=8,
                confidence=0.9,
                context="Debugging detectado",
            ))
        
        # Se está começando um projeto novo, oferecer setup
        if any(kw in user_message.lower() for kw in ["novo projeto", "new project", "começar", "iniciar", "start"]):
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.PATTERN_MATCH,
                title="Setup de projeto otimizado",
                description="Posso ajudar a configurar seu projeto com: "
                            "estrutura de diretórios, dependências, "
                            "git init, CI/CD, e muito mais.",
                category="project_setup",
                priority=7,
                confidence=0.85,
                context="Novo projeto detectado",
            ))
        
        return suggestions

    def _suggest_best_practices(self, user_message: str, response: str) -> List[ProactiveSuggestion]:
        """Sugere boas práticas baseado no contexto."""
        suggestions = []
        text = f"{user_message} {response}".lower()
        
        # Segurança: exposição de dados sensíveis
        if any(kw in text for kw in ["senha", "password", "api_key", "secret", "token", "credentials"]):
            if "envi" in text or "print" in text or "log" in text or "return" in text:
                suggestions.append(ProactiveSuggestion(
                    trigger=ProactiveTrigger.SECURITY,
                    title="⚠️ Dados sensíveis detectados",
                    description="Detectei possíveis dados sensíveis no código. "
                                "Nunca exponha senhas, tokens ou chaves em logs, "
                                "respostas ou código versionado.",
                    category="security",
                    priority=10,
                    confidence=0.95,
                    context="Informação sensível pode estar sendo exposta",
                    code_example="# ❌ ERRADO:\nprint(f\"Senha: {password}\")\nreturn {\"api_key\": api_key}\n\n# ✅ CORRETO:\nlogger.debug(\"Autenticação realizada\")\nreturn {\"status\": \"authenticated\"}",
                ))
        
        # Logging estruturado
        if "print(" in text and ("error" in text or "erro" in text or "debug" in text):
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.BEST_PRACTICE,
                title="Usar logging em vez de print",
                description="Detectei uso de print() para debug/erro. "
                            "Em produção, use o módulo logging para ter "
                            "controle de níveis, formato e destinos.",
                category="best_practice",
                priority=6,
                confidence=0.8,
                context="Uso de print() para logging",
                code_example="# ❌ ERRADO:\nprint(f\"Erro: {e}\")\n\n# ✅ CORRETO:\nimport logging\nlogger = logging.getLogger(__name__)\nlogger.error(\"Falha ao processar: %s\", e)",
            ))
        
        return suggestions

    def _generate_insights(self, user_message: str, response: str,
                          context: Dict[str, Any]) -> List[ProactiveSuggestion]:
        """Gera insights e aprendizados a partir da interação."""
        suggestions = []
        
        # Aprender com erros
        if "❌" in response or "erro" in response.lower()[:50]:
            suggestions.append(ProactiveSuggestion(
                trigger=ProactiveTrigger.LEARNING_INSIGHT,
                title="📚 Aprendendo com este erro",
                description="Registrei este erro para referência futura. "
                            "Da próxima vez que algo similar acontecer, "
                            "poderei sugerir a solução mais rápido.",
                category="learning",
                priority=5,
                confidence=0.8,
                context="Erro registrado para aprendizado",
            ))
        
        return suggestions

    # ─── Gerenciamento de Sugestões ────────────────────

    def mark_applied(self, suggestion_id: str) -> bool:
        """Marca uma sugestão como aplicada."""
        for s in self._suggestions:
            if s.id == suggestion_id and not s.applied:
                s.applied = True
                self._stats["suggestions_applied"] += 1
                return True
        return False

    def mark_dismissed(self, suggestion_id: str, feedback: str = "") -> bool:
        """Marca uma sugestão como descartada."""
        for s in self._suggestions:
            if s.id == suggestion_id and not s.dismissed:
                s.dismissed = True
                s.feedback = feedback
                self._stats["suggestions_dismissed"] += 1
                # Aprender com o feedback
                if feedback == "irrelevant":
                    self.min_confidence = min(0.95, self.min_confidence + 0.05)
                elif feedback == "too_frequent":
                    self.proactivity_level = max(0.1, self.proactivity_level - 0.1)
                return True
        return False

    def get_pending_suggestions(self, min_priority: int = 5) -> List[ProactiveSuggestion]:
        """Retorna sugestões ainda não processadas."""
        return [
            s for s in self._suggestions
            if not s.dismissed and not s.applied and s.priority >= min_priority
        ][-10:]  # Últimas 10

    def get_suggestions_formatted(self, min_priority: int = 5) -> str:
        """Retorna sugestões formatadas para exibição."""
        pending = self.get_pending_suggestions(min_priority)
        if not pending:
            return ""
        
        lines = ["\n💡 **Sugestões Inteligentes:**\n"]
        for s in pending[-3:]:  # Mostrar até 3
            priority_icon = {
                10: "🔴", 9: "🔴", 8: "🟠",
                7: "🟡", 6: "🟢", 5: "🔵",
            }.get(s.priority, "⚪")
            
            lines.append(f"{priority_icon} **{s.title}** (confiança: {s.confidence:.0%})")
            if s.description:
                lines.append(f"   {s.description[:200]}")
            if s.code_example:
                lines.append(f"   ```python\n{s.code_example[:300]}\n   ```")
            lines.append("")
        
        return "\n".join(lines)

    # ─── Detecção de Padrões do Usuário ────────────────

    def detect_user_patterns(self, messages: List[Dict[str, str]]) -> List[UserPattern]:
        """
        Detecta padrões de comportamento do usuário.
        Chamado periodicamente para adaptar o comportamento da IA.
        """
        if len(messages) < 5:
            return []
        
        patterns = []
        text = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
        
        # Padrão: usuário que gosta de exemplos práticos
        if text.lower().count("exemplo") >= 3:
            patterns.append(UserPattern(
                pattern_id="prefers_examples",
                description="Usuário prefere respostas com exemplos práticos",
                frequency=text.lower().count("exemplo"),
                suggested_action="Incluir exemplos de código em todas as respostas",
                confidence=0.8,
            ))
        
        # Padrão: usuário que gosta de explicações detalhadas
        if text.lower().count("por que") >= 3 or text.lower().count("explique") >= 3:
            patterns.append(UserPattern(
                pattern_id="prefers_detail",
                description="Usuário prefere explicações detalhadas",
                frequency=text.lower().count("por que") + text.lower().count("explique"),
                suggested_action="Fornecer explicações completas com fundamentos",
                confidence=0.8,
            ))
        
        # Padrão: usuário que faz muitas perguntas de código
        code_keywords = ["python", "javascript", "typescript", "código", "função", "classe", "api"]
        code_count = sum(1 for kw in code_keywords if kw in text.lower())
        if code_count >= 3:
            patterns.append(UserPattern(
                pattern_id="frequent_coder",
                description="Usuário focado em programação",
                frequency=code_count,
                suggested_action="Priorizar respostas técnicas com código",
                confidence=0.85,
            ))
        
        # Padrão: usuário que valoriza segurança
        if any(kw in text.lower() for kw in ["segurança", "security", "vulnerabilidade", "proteger"]):
            patterns.append(UserPattern(
                pattern_id="security_conscious",
                description="Usuário preocupado com segurança",
                frequency=1,
                suggested_action="Incluir considerações de segurança nas respostas",
                confidence=0.75,
            ))
        
        if patterns:
            self._stats["patterns_identified"] += len(patterns)
            self._patterns = patterns
        
        return patterns

    def get_user_context_adaptation(self) -> str:
        """
        Retorna adaptações de contexto baseadas nos padrões do usuário.
        Isso é injetado no system prompt para personalizar o comportamento.
        """
        if not self._patterns:
            return ""
        
        adaptations = []
        for p in self._patterns:
            if p.confidence >= 0.7:
                adaptations.append(f"- {p.suggested_action}")
        
        if adaptations:
            return (
                "\n## Adaptação ao Usuário (Proativo):\n"
                + "\n".join(adaptations)
            )
        return ""

    # ─── Reset e Estatísticas ─────────────────────────

    def new_session(self):
        """Reinicia contadores de sessão."""
        self._session_suggestion_count = 0

    def set_proactivity_level(self, level: float):
        """Ajusta o nível de proatividade (0.0 a 1.0)."""
        self.proactivity_level = max(0.0, min(1.0, level))
        self.max_suggestions_per_session = max(1, int(level * 10))

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do motor proativo."""
        with self._lock:
            return {
                **dict(self._stats),
                "enabled": self.enabled,
                "proactivity_level": self.proactivity_level,
                "pending_suggestions": len([
                    s for s in self._suggestions
                    if not s.dismissed and not s.applied
                ]),
                "total_suggestions": len(self._suggestions),
                "patterns_active": len(self._patterns),
                "session_suggestions": self._session_suggestion_count,
                "recent_history": list(self._history)[-10:],
            }


# ─── Singleton Global ─────────────────────────────────────

proactive_engine = ProactiveIntelligenceEngine()
