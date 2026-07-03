"""
Global AI Agent - leverages cloned global AI models to enhance MYTHOS.

Provides specialized knowledge about US, Russian, Ukrainian, Canadian,
and European AI models and can apply their techniques.
"""

import os
import logging
import json
from typing import Optional, Dict, Any, List

from agents.base_agent import BaseAgent
from core.global_ai_integration import global_ai

logger = logging.getLogger(__name__)


class GlobalAIAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Global AI Expert",
            role="World AI Knowledge & Integration Specialist",
            description=(
                "Specialist in US, Russian, Ukrainian, Canadian, and European AI models. "
                "Integrates Llama, Gemma, Whisper, NeMo, Mistral, FLUX, YandexGPT, "
                "Cohere, silero and other global AI technologies into MYTHOS."
            )
        )
        self.capabilities = [
            "global_ai_research", "model_integration", "cross_pollination",
            "speech_processing", "vision_models", "european_sovereign_ai",
        ]

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "global_ai_research")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type == "global_ai_research":
            return self._research_models(description, params)
        elif task_type == "model_integration":
            return self._integrate_model(description, params)
        elif task_type == "cross_pollination":
            return self._cross_pollinate(description, params)
        elif task_type == "speech_processing":
            return self._speech_insights(description, params)
        else:
            return self._default_research(task_type, description)

    def _research_models(self, description: str, params: dict) -> dict:
        country = params.get("country", "").lower()
        region = params.get("region", "").lower()
        category = params.get("category", "").lower()

        if country:
            repos = global_ai.get_by_country(country)
        elif region:
            repos = global_ai.get_by_region(region)
        elif category:
            repos = global_ai.get_by_category(category)
        else:
            repos = list(global_ai.repos.values())

        result = []
        for r in repos:
            cloned = os.path.isdir(r.path) if r.path else False
            result.append({
                "name": r.name,
                "country": r.country,
                "region": r.region,
                "category": r.category,
                "stars": r.stars,
                "description": r.description[:100] if r.description else "",
                "cloned": cloned,
                "license": r.license,
            })

        summary = global_ai.get_summary()
        return {"success": True, "repos": result, "count": len(result), "stats": summary}

    def _integrate_model(self, description: str, params: dict) -> dict:
        repo_name = params.get("repo_name", description)
        repo = global_ai.repos.get(repo_name)
        if not repo:
            return {"success": False, "error": f"Repo '{repo_name}' not found"}
        return {
            "success": True,
            "name": repo.name,
            "country": repo.country,
            "path": str(repo.path),
            "category": repo.category,
        }

    def _cross_pollinate(self, description: str, params: dict) -> dict:
        suggestions = [
            {
                "repo": "llama-models",
                "technique": "10M token context window",
                "description": "Apply contextual compression and hierarchical attention for extreme-long-document understanding"
            },
            {
                "repo": "gemma",
                "technique": "efficient multilingual on consumer hardware",
                "description": "Use Gemma's efficient architecture for running multilingual AI on limited hardware"
            },
            {
                "repo": "mistral-inference",
                "technique": "MoE with sparse activation",
                "description": "Apply sparse MoE routing for efficient inference in MYTHOS"
            },
            {
                "repo": "whisper",
                "technique": "multilingual speech recognition",
                "description": "Integrate Whisper for 96-language speech-to-text in VoiceStreamManager"
            },
            {
                "repo": "flux",
                "technique": "text-to-image generation",
                "description": "Use FLUX.1 as alternative image generator in creative agent"
            },
            {
                "repo": "cohere-toolkit",
                "technique": "RAG with grounded citation",
                "description": "Use Cohere-style RAG with document citation for verifiable answers"
            },
        ]
        return {"success": True, "suggestions": suggestions, "count": len(suggestions)}

    def _speech_insights(self, description: str, params: dict) -> dict:
        return {
            "success": True,
            "insights": [
                "Whisper (OpenAI): best open-source ASR, 96 languages, MIT license",
                "silero-models (Ukraine): compact CPU-friendly TTS/STT, 100+ languages",
                "RHVoice (Ukraine): neural TTS for Ukrainian, Russian, Polish",
                "NeMo (NVIDIA): production Canary model for multilingual ASR",
            ]
        }

    def _default_research(self, task_type: str, description: str) -> dict:
        thinking = self.think(
            prompt=f"Apply global AI knowledge to: {description} (task_type: {task_type})",
            context=self._build_context(),
            task_type="research", max_tokens=1024,
        )
        return {"success": bool(thinking), "insight": thinking[:500] if thinking else ""}

    def _build_context(self) -> str:
        summary = global_ai.get_summary()
        parts = [f"Global AI Hub: {summary['total_repos']} repos, {summary['total_stars']} stars"]
        for country, count in sorted(summary.get("by_country", {}).items()):
            parts.append(f"  - {country}: {count} repos")
        return "\n".join(parts)


global_ai_agent = GlobalAIAgent()
