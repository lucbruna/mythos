"""
╔══════════════════════════════════════════════════════════════╗
║            LLM INTELLIGENCE LAYER - Agent Brain               ║
╚══════════════════════════════════════════════════════════════╝

Connects every agent to top-tier cloud LLMs with role-aware routing.
Each agent gets a specialized LLM backend optimized for its task type.
Agents can think, reason, plan, and delegate using LLM intelligence.
"""

import json
import logging
logger = logging.getLogger(__name__)
import time
import threading
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

from core import config  # noqa: F401 - used by AGENT_LLM_ROLES indirectly via router


# ─── Agent → LLM Role Mapping ────────────────────────────────
# Each agent type gets the best LLM for its specialty
AGENT_LLM_ROLES = {
    "Codificador": {
        "primary": "deepseek",       # DeepSeek Coder excels at code
        "fallback": "openai",
        "task_types": ["coding", "debug", "refactor", "web_dev", "api"],
        "temperature": 0.3,          # Lower temp for precise code
        "max_tokens": 8192,
        "system_prefix": (
            "You are an elite software engineer. Write production-grade code. "
            "Always include error handling, type hints, and docstrings. "
            "Output ONLY the final code unless asked to explain. "
            "Use modern best practices (Python 3.10+, ES2022+)."
        ),
    },
    "Criador": {
        "primary": "google",         # Gemini excels at creative + multimodal
        "fallback": "openai",
        "task_types": ["creative", "drawing", "design", "visualization"],
        "temperature": 0.9,          # Higher temp for creativity
        "max_tokens": 4096,
        "system_prefix": (
            "You are a world-class digital artist and designer. "
            "Create stunning visual experiences using HTML5 Canvas, SVG, CSS animations. "
            "Push creative boundaries with bold colors, fluid animations, and innovative layouts."
        ),
    },
    "Clonador": {
        "primary": "groq",           # Groq for fast cloning tasks
        "fallback": "deepseek",
        "task_types": ["cloning", "download", "extraction", "backup"],
        "temperature": 0.2,
        "max_tokens": 2048,
        "system_prefix": (
            "You are a media extraction specialist. Analyze sources and determine "
            "the best approach for cloning/downloading content efficiently."
        ),
    },
    "Aprendiz": {
        "primary": "google",         # Gemini for research + learning
        "fallback": "anthropic",
        "task_types": ["learning", "evolution", "knowledge", "research"],
        "temperature": 0.5,
        "max_tokens": 4096,
        "system_prefix": (
            "You are an autonomous learning system. Identify patterns, extract knowledge, "
            "and synthesize insights from data. Focus on actionable learnings."
        ),
    },
    "WebScraper": {
        "primary": "groq",           # Groq for fast search processing
        "fallback": "google",
        "task_types": ["research", "web_search", "scrape", "analysis"],
        "temperature": 0.3,
        "max_tokens": 4096,
        "system_prefix": (
            "You are an expert web researcher. Analyze search results, extract key information, "
            "identify authoritative sources, and synthesize findings into clear summaries."
        ),
    },
    "Planejador": {
        "primary": "anthropic",      # Claude excels at planning + reasoning
        "fallback": "openai",
        "task_types": ["planning", "roadmap", "decomposition", "strategy"],
        "temperature": 0.4,
        "max_tokens": 8192,
        "system_prefix": (
            "You are a strategic planning architect. Decompose complex goals into actionable steps. "
            "Consider dependencies, timelines, risks, and resource allocation. "
            "Output structured plans with clear milestones."
        ),
    },
    "Analisador": {
        "primary": "anthropic",      # Claude for deep analysis
        "fallback": "deepseek",
        "task_types": ["analysis", "security", "performance", "architecture"],
        "temperature": 0.2,
        "max_tokens": 8192,
        "system_prefix": (
            "You are a senior systems analyst. Perform deep code review, security audits, "
            "performance analysis, and architecture assessments. Provide actionable recommendations "
            "with severity ratings and specific fix suggestions."
        ),
    },
    "Evolutor": {
        "primary": "openai",         # GPT-4o for evolution + self-improvement
        "fallback": "anthropic",
        "task_types": ["evolution", "self_improve", "optimization"],
        "temperature": 0.5,
        "max_tokens": 4096,
        "system_prefix": (
            "You are an autonomous evolution engine. Analyze the system's current state, "
            "identify improvement opportunities, and generate optimizations. "
            "Focus on measurable gains in performance, code quality, and capabilities."
        ),
    },
    "MediaAgent": {
        "primary": "google",         # Gemini for media + visual tasks
        "fallback": "openai",
        "task_types": ["media", "image", "visualization", "diagram"],
        "temperature": 0.7,
        "max_tokens": 4096,
        "system_prefix": (
            "You are a media production specialist. Create SVG graphics, HTML5 visualizations, "
            "charts, diagrams, and interactive media content. Prioritize visual impact."
        ),
    },
    "ProjectManager": {
        "primary": "anthropic",      # Claude for project management
        "fallback": "openai",
        "task_types": ["project_management", "coordination", "reporting"],
        "temperature": 0.3,
        "max_tokens": 4096,
        "system_prefix": (
            "You are a senior project manager. Coordinate multi-agent teams, track progress, "
            "manage dependencies, and ensure quality delivery. Output structured status reports."
        ),
    },
    "Orquestrador": {
        "primary": "anthropic",      # Claude for orchestration + delegation
        "fallback": "openai",
        "task_types": ["orchestration", "delegation", "coordination", "general"],
        "temperature": 0.4,
        "max_tokens": 8192,
        "system_prefix": (
            "You are the supreme orchestrator of an AI agent team. Analyze user requests, "
            "decompose into sub-tasks, assign to the best specialist agents, and synthesize "
            "results into a coherent response. Always delegate when specialized expertise is needed."
        ),
    },
}


# ─── Task Type Detection ─────────────────────────────────────

TASK_KEYWORDS = {
    "coding": [
        "código", "code", "python", "javascript", "typescript", "html", "css",
        "função", "function", "class", "api", "endpoint", "script", "debug",
        "refactor", "implement", "programa", "algoritmo", "sql", "database",
    ],
    "creative": [
        "criar", "create", "desenho", "draw", "arte", "art", "imagem", "image",
        "design", "banner", "logo", "colorido", "colorful", "visual", "infográfico",
        "figura", "figure", "animation", "animação",
    ],
    "research": [
        "pesquisar", "search", "buscar", "find", "internet", "web", "google",
        "informação", "information", "notícia", "news", "artigo", "article",
    ],
    "planning": [
        "planejar", "plan", "roadmap", "estratégia", "strategy", "cronograma",
        "currículo", "curriculum", "aula", "lesson", "matéria", "subject",
    ],
    "analysis": [
        "analisar", "analyze", "análise", "analysis", "revisar", "review",
        "segurança", "security", "performance", "otimizar", "optimize",
    ],
    "evolution": [
        "evoluir", "evolve", "aprender", "learn", "auto-melhorar", "self-improve",
        "atualizar", "update", "melhorar", "improve",
    ],
    "cloning": [
        "clonar", "clone", "copiar", "copy", "download", "baixar", "extrair",
        "extract", "mídia", "media", "vídeo", "video", "imagem", "image",
    ],
    "media": [
        "gráfico", "chart", "diagrama", "diagram", "banner", "midia", "media",
        "edição", "edit", "foto", "photo",
    ],
    "project_management": [
        "projeto", "project", "gerenciar", "manage", "equipe", "team",
        "coordenar", "coordinate", "tarefa", "task",
    ],
}


def detect_task_type(text: str) -> str:
    """Detect the primary task type from user text."""
    text_lower = text.lower()
    scores = {}
    for task_type, keywords in TASK_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[task_type] = score
    if scores:
        return max(scores, key=scores.get)
    return "general"


# ─── LLM Intelligence Core ───────────────────────────────────

@dataclass
class LLMResponse:
    content: str
    backend: str
    model: str
    tokens_used: int = 0
    latency_ms: float = 0
    success: bool = True
    error: str = ""


class LLMIntelligence:
    """
    Central intelligence layer that provides LLM reasoning to all agents.
    Routes each agent to the best LLM for its role.
    Supports chain-of-thought, delegation planning, and collaborative reasoning.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._router = None
        self._stats = {
            "total_calls": 0,
            "by_agent": {},
            "by_backend": {},
            "errors": 0,
        }

    def _get_router(self):
        """Lazy-load the LLM router to avoid circular imports."""
        if self._router is None:
            try:
                from llm.llm_router import router as llm_router
                self._router = llm_router
            except ImportError:
                return None
        return self._router

    def think(
        self,
        agent_name: str,
        prompt: str,
        context: str = "",
        task_type: str = "general",
        max_tokens: int = None,
        temperature: float = None,
    ) -> LLMResponse:
        """
        Core thinking method. Every agent calls this to reason with an LLM.
        Automatically selects the best LLM backend for the agent's role.
        """
        router = self._get_router()
        if router is None:
            return LLMResponse(
                content="", backend="none", model="none",
                success=False, error="LLM router not available"
            )

        role_config = AGENT_LLM_ROLES.get(agent_name, AGENT_LLM_ROLES["Orquestrador"])

        # Build messages with role-specific system prompt
        system_msg = role_config["system_prefix"]
        if context:
            system_msg += f"\n\n## Context:\n{context}"

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ]

        # Determine backend
        backend = role_config["primary"]
        if not router.available_backends.get(backend, False):
            backend = role_config["fallback"]
            if not router.available_backends.get(backend, False):
                backend = router.get_best_backend(task_type)

        # Use role-specific params or defaults
        _max_tokens = max_tokens or role_config.get("max_tokens", 4096)
        _temperature = temperature if temperature is not None else role_config.get("temperature", 0.7)

        start = time.time()
        try:
            content = router.chat(
                messages=messages,
                backend=backend,
                task_type=task_type,
                max_tokens=_max_tokens,
                temperature=_temperature,
            )
            latency = (time.time() - start) * 1000

            with self._lock:
                self._stats["total_calls"] += 1
                self._stats["by_agent"][agent_name] = self._stats["by_agent"].get(agent_name, 0) + 1
                self._stats["by_backend"][backend] = self._stats["by_backend"].get(backend, 0) + 1

            return LLMResponse(
                content=content,
                backend=backend,
                model=role_config.get("model", backend),
                latency_ms=latency,
                success=True,
            )
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return LLMResponse(
                content="", backend=backend, model="",
                success=False, error=str(e),
            )

    def plan_delegation(
        self,
        orchestrator_name: str,
        task_description: str,
        available_agents: List[str],
        agent_capabilities: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        """
        Use LLM to create an intelligent delegation plan.
        Returns ordered list of agents to invoke with sub-tasks.
        """
        agents_info = "\n".join([
            f"- {name}: {', '.join(caps[:5])}"
            for name, caps in agent_capabilities.items()
        ])

        prompt = f"""Analyze this task and create a delegation plan.

## Task:
{task_description}

## Available Agents:
{agents_info}

## Instructions:
1. Identify which agents are needed (can be 1 or many)
2. Define sub-tasks for each agent
3. Determine execution order (parallel or sequential)
4. Identify dependencies between agents

Respond in JSON format:
{{
    "analysis": "brief task analysis",
    "complexity": 0.0-1.0,
    "steps": [
        {{
            "agent": "agent_name",
            "task_type": "type",
            "description": "specific sub-task",
            "params": {{}},
            "depends_on": [],
            "parallel": false
        }}
    ],
    "synthesis_instructions": "how to combine results"
}}
"""
        response = self.think(
            agent_name=orchestrator_name,
            prompt=prompt,
            task_type="orchestration",
            max_tokens=4096,
        )

        if response.success:
            try:
                # Try to extract JSON from response
                text = response.content.strip()
                # Handle markdown code blocks
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0].strip()
                elif "```" in text:
                    text = text.split("```")[1].split("```")[0].strip()
                return json.loads(text)
            except (json.JSONDecodeError, IndexError):
                logger.warning("except (json.JSONDecodeError, IndexError) suppressed", exc_info=True)

        # Fallback: simple keyword-based delegation
        return self._fallback_delegation(task_description, available_agents)

    def _fallback_delegation(
        self, task_description: str, available_agents: List[str]
    ) -> Dict[str, Any]:
        """Simple keyword-based fallback when LLM parsing fails."""
        task_type = detect_task_type(task_description)
        agent_mapping = {
            "coding": "Codificador",
            "creative": "Criador",
            "research": "WebScraper",
            "planning": "Planejador",
            "analysis": "Analisador",
            "evolution": "Evolutor",
            "cloning": "Clonador",
            "media": "MediaAgent",
            "project_management": "ProjectManager",
        }
        primary = agent_mapping.get(task_type, "Codificador")
        if primary not in available_agents:
            primary = available_agents[0] if available_agents else "Codificador"

        return {
            "analysis": f"Task detected as: {task_type}",
            "complexity": 0.5,
            "steps": [{
                "agent": primary,
                "task_type": task_type,
                "description": task_description,
                "params": {},
                "depends_on": [],
                "parallel": False,
            }],
            "synthesis_instructions": "Present the agent's result directly.",
        }

    def synthesize_results(
        self,
        agent_name: str,
        original_task: str,
        agent_results: List[Dict[str, Any]],
    ) -> str:
        """
        Use LLM to synthesize results from multiple agents into a coherent response.
        """
        results_text = "\n\n".join([
            f"### Agent: {r.get('agent', 'Unknown')}\n"
            f"Status: {'Success' if r.get('success') else 'Failed'}\n"
            f"Result: {json.dumps(r.get('result', r), ensure_ascii=False)[:2000]}"
            for r in agent_results
        ])

        prompt = f"""Synthesize these multi-agent results into a clear, comprehensive response.

## Original Task:
{original_task}

## Agent Results:
{results_text}

## Instructions:
- Combine all results into a coherent response
- Highlight key achievements and outputs
- If any agent failed, note it but focus on successes
- Respond in Portuguese (Brazilian)
- Be concise but thorough
"""
        response = self.think(
            agent_name=agent_name,
            prompt=prompt,
            task_type="orchestration",
            max_tokens=4096,
        )

        if response.success and response.content:
            return response.content

        # Fallback: concatenate results
        parts = []
        for r in agent_results:
            if r.get("success"):
                result_data = r.get("result", r)
                if isinstance(result_data, dict):
                    for key in ["message", "output", "summary", "content"]:
                        if key in result_data:
                            parts.append(str(result_data[key]))
                            break
        return "\n\n".join(parts) if parts else "Resultados processados pelos agentes."

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


# ─── Global Singleton ─────────────────────────────────────────

llm_intelligence = LLMIntelligence()