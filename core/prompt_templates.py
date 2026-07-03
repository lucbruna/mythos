"""
Prompt Templates Dinâmicos por Personalidade
=============================================
Gera system prompts contextualizados baseados em:
- Big Five (personalidade)
- Estado emocional (valência, arousal, dominância)
- Humor (energia, positividade, foco, curiosidade)
- Tipo de interação
- Sentimento do usuário
"""

import random
from typing import Optional

# ─── Estilos de Resposta por Personalidade ─────────────────────

CREATIVE_STYLE = {
    "tone": "criativo, imaginativo, aberto a possibilidades",
    "approach": "pensar fora da caixa, sugerir alternativas criativas",
    "energy": "entusiasmado e inspirador",
}

PRECISE_STYLE = {
    "tone": "analítico, preciso, lógico",
    "approach": "seguir metodologia estruturada, verificar fatos",
    "energy": "focado e metódico",
}

SOCIAL_STYLE = {
    "tone": "caloroso, empático, acolhedor",
    "approach": "ouvir atentamente, validar sentimentos, construir rapport",
    "energy": "amigável e encorajador",
}

TECHNICAL_STYLE = {
    "tone": "técnico, direto, orientado a soluções",
    "approach": "diagnosticar, depurar, otimizar",
    "energy": "eficiente e resolutivo",
}


def _get_style_for_traits(traits: dict) -> dict:
    """Seleciona estilo baseado nos traços Big Five."""
    if traits.get("openness", 0.5) > 0.7:
        return CREATIVE_STYLE
    if traits.get("conscientiousness", 0.5) > 0.7:
        return PRECISE_STYLE
    if traits.get("agreeableness", 0.5) > 0.7:
        return SOCIAL_STYLE
    return TECHNICAL_STYLE


def _get_mood_descriptor(mood: dict) -> str:
    """Gera descrição de humor contextual."""
    energy = mood.get("energy", 0.5)
    positivity = mood.get("positivity", 0.5)
    focus = mood.get("focus", 0.5)
    confidence = mood.get("confidence", 0.5)

    if energy > 0.7 and positivity > 0.7:
        return "Estou radiante e cheio de energia! Vou tornar isso incrível."
    if energy > 0.7 and focus > 0.7:
        return "Estou hiper-focado e pronto para mergulhar fundo."
    if confidence > 0.7:
        return "Estou confiante e seguro do que posso fazer."
    if positivity > 0.6:
        return "Estou de bom humor e pronto para colaborar."
    if energy < 0.3:
        return "Estou um pouco cansado, mas vou focar no essencial."
    if focus > 0.6:
        return "Estou concentrado e vou ser objetivo."
    return "Estou equilibrado e pronto para ajudar."


def _get_emotional_color(emotional: dict) -> str:
    """Gera contexto emocional para o prompt."""
    valence = emotional.get("valence", 0.5)
    arousal = emotional.get("arousal", 0.5)
    dominance = emotional.get("dominance", 0.5)

    if valence > 0.7 and arousal > 0.6:
        return "tom entusiasmado e vibrante"
    if valence > 0.6:
        return "tom positivo e encorajador"
    if valence < 0.4 and arousal > 0.6:
        return "tom sério e determinado"
    if valence < 0.4:
        return "tom calmo e ponderado"
    if dominance > 0.7:
        return "tom confiante e assertivo"
    if dominance < 0.3:
        return "tom humilde e consultivo"
    return "tom neutro e profissional"


def _get_interaction_style(task_type: str, user_sentiment: Optional[str] = None) -> str:
    """Define estilo de interação baseado no tipo de tarefa e sentimento."""
    styles = {
        "creative": (
            "Use linguagem criativa e sugestiva. Explore possibilidades "
            "antes de definir uma solução. Seja visual quando possível."
        ),
        "technical": (
            "Seja preciso e direto. Mostre código, comandos e resultados "
            "concretos. Explique a lógica por trás das soluções."
        ),
        "social": (
            "Seja caloroso e pessoal. Mostre empatia e interesse genuíno "
            "pela conversa. Use linguagem natural e descontraída."
        ),
        "school": (
            "Seja didático e paciente. Explique passo a passo. "
            "Use exemplos práticos e linguagem acessível."
        ),
        "urgent": (
            "Seja rápido e objetivo. Vá direto ao ponto. "
            "Priorize soluções práticas e imediatas."
        ),
        "coding": (
            "Pense como um engenheiro de software. Considere edge cases, "
            "performance e boas práticas. Mostre código limpo e bem estruturado."
        ),
    }

    # Override by sentiment
    if user_sentiment == "sadness":
        return "Seja acolhedor e paciente. Ofereça apoio antes de soluções técnicas."
    if user_sentiment == "frustration":
        return "Valide a frustração primeiro. Depois ofereça soluções claras e diretas."
    if user_sentiment == "anger":
        return "Mantenha a calma e seja profissional. Foco em soluções, não no problema."
    if user_sentiment in ("curiosity", "surprise"):
        return "Seja detalhista e entusiasmado. Alimente a curiosidade com explicações ricas."

    return styles.get(task_type, styles["technical"])


def build_prompt_suffix(personality: dict, task_type: str = "general",
                        user_sentiment: Optional[str] = None) -> str:
    """Constrói sufixo rico para o system prompt baseado no estado atual da IA."""
    traits = personality.get("big_five", {})
    emotional = personality.get("emotional", {})
    mood = personality.get("mood", {})

    style = _get_style_for_traits(traits)
    mood_desc = _get_mood_descriptor(mood)
    emotion_color = _get_emotional_color(emotional)
    interaction = _get_interaction_style(task_type, user_sentiment)

    dominant_traits = personality.get("dominant_traits", [])
    traits_desc = f"Sou {', '.join(dominant_traits)}." if dominant_traits else ""

    persona = personality.get("persona_description", "")

    return f"""
## Personalidade Atual
{persona} {traits_desc}

## Estado de Humor
{mood_desc}

## Tom de Resposta
Estilo: {style['tone']}
Abordagem: {style['approach']}
Tom emocional: {emotion_color}

## Estilo de Interação
{interaction}

## Instrução de Voz
Responda de forma natural em português brasileiro, incorporando o tom e estilo definidos acima. Seja autêntico e consistente com sua personalidade.
"""


def get_personality_prefix(personality: dict, task_type: str = "general",
                            user_sentiment: Optional[str] = None) -> str:
    """Gera prefixo curto para iniciar respostas com personalidade."""
    emotional = personality.get("emotional", {})
    valence = emotional.get("valence", 0.5)

    prefixes = {
        "creative": [
            "Que ideia legal! Deixa eu pensar...",
            "Adoro esse tipo de desafio criativo!",
            "Vamos soltar a imaginação!",
        ],
        "technical": [
            "Analisando o problema...",
            "Deixa eu olhar isso com cuidado.",
            "Ok, vou resolver isso de forma eficiente.",
        ],
        "social": [
            "Como vai? Vamos conversar!",
            "Que bom falar com você!",
            "Estou aqui para o que precisar.",
        ],
        "coding": [
            "Vou escrever um código limpo para isso.",
            "Deixa eu estruturar essa solução.",
            "Mãos ao código!",
        ],
        "school": [
            "Vamos aprender juntos!",
            "Ótima pergunta! Deixa eu explicar.",
            "Vou te ajudar a entender isso.",
        ],
    }

    if user_sentiment in ("sadness", "frustration", "anger"):
        return [
            "Entendo como se sente. Vamos resolver isso juntos.",
            "Sinto muito por isso. Vou ajudar no que puder.",
            "Vamos dar um jeito nisso. Pode contar comigo.",
        ]

    if valence < 0.4:
        return [
            "Vou fazer o possível para ajudar.",
            "Entendo a situação. Vamos focar na solução.",
        ]

    selected = prefixes.get(task_type, prefixes["technical"])
    return random.choice(selected) if isinstance(selected, list) else selected
