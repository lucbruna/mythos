"""
Asian AI Agent - leverages cloned Asian AI models to enhance MYTHOS.

Provides specialized knowledge about Chinese, Japanese, and Korean AI
models and can apply their techniques to improve MYTHOS capabilities.
"""

import os
import logging
import json
from typing import Optional, Dict, Any

from core import config
from agents.base_agent import BaseAgent
from core.asian_ai_integration import asian_ai, AsianModel, ASIAN_MODELS_REGISTRY

logger = logging.getLogger(__name__)


class AsianAIAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Asian AI Expert",
            role="Asian AI Knowledge & Integration Specialist",
            description=(
                "Specialist in Chinese, Japanese, and Korean AI models. "
                "Integrates DeepSeek, Qwen, GLM, MiniMax, EXAONE, HyperCLOVA X, "
                "Solar, ELYZA, rinna and other Asian AI technologies into MYTHOS."
            )
        )
        self.capabilities = [
            "asian_ai_research", "model_integration", "cross_pollination",
            "multilingual_optimization", "moe_architecture", "reasoning_patterns",
            "asian_language_support", "knowledge_distillation"
        ]
        self.integration_dir = os.path.join(config.WORKSPACE_DIR, "asian_ai")

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "asian_ai_research")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type == "asian_ai_research":
            result = self._research_models(description, params)
        elif task_type == "model_integration":
            result = self._integrate_model(description, params)
        elif task_type == "cross_pollination":
            result = self._cross_pollinate(description, params)
        elif task_type == "multilingual_optimization":
            result = self._optimize_multilingual(description, params)
        elif task_type == "reasoning_patterns":
            result = self._apply_reasoning_pattern(description, params)
        else:
            result = self._default_research(task_type, description)

        return result

    def _research_models(self, description: str, params: dict) -> dict:
        country = params.get("country", "").lower()
        capability = params.get("capability", "").lower()
        vendor = params.get("vendor", "").lower()
        query = params.get("query", "")

        if country:
            models = asian_ai.list_by_country(country)
        elif capability:
            models = asian_ai.list_by_capability(capability)
        elif vendor:
            models = asian_ai.list_by_vendor(vendor)
        elif query:
            search_results = asian_ai.search_repos(query)
            models = []
            for sr in search_results:
                for m in ASIAN_MODELS_REGISTRY:
                    if m.repo_path and sr["path"].startswith(m.repo_path):
                        models.append(m)
        else:
            models = asian_ai.list_all()

        result = []
        for m in models:
            repo_exists = False
            if m.repo_path:
                full_path = os.path.join(self.integration_dir, m.repo_path)
                repo_exists = os.path.isdir(full_path)

            result.append({
                "name": m.name,
                "country": m.country,
                "vendor": m.vendor,
                "parameters": m.parameters,
                "description": m.description[:100],
                "capabilities": m.capabilities,
                "cloned": repo_exists,
                "huggingface_id": m.huggingface_id,
                "license": m.license_type,
            })

        stats = asian_ai.get_repo_stats()
        return {
            "success": True,
            "models": result,
            "count": len(result),
            "stats": stats,
        }

    def _integrate_model(self, description: str, params: dict) -> dict:
        model_name = params.get("model_name", description)
        model = asian_ai.get_model(model_name)
        if not model:
            return {"success": False, "error": f"Modelo '{model_name}' não encontrado"}

        repo_path = model.repo_path
        if not repo_path or not os.path.isdir(os.path.join(self.integration_dir, repo_path)):
            return {"success": True, "note": f"Modelo {model.name} (apenas HuggingFace, sem código local)"}

        full_path = os.path.join(self.integration_dir, repo_path)

        configs = []
        for root, dirs, files in os.walk(full_path):
            for f in files:
                if f in ("config.json", "README.md", "setup.py", "pyproject.toml"):
                    path = os.path.join(root, f)
                    try:
                        with open(path, "r", encoding="utf-8", errors="ignore") as fp:
                            content = fp.read(2000)
                        configs.append({"file": f, "path": path.replace(self.integration_dir, "asian_ai"), "content": content[:500]})
                    except Exception:
                        continue

        return {
            "success": True,
            "model": model.name,
            "repo_path": full_path,
            "configs_found": configs,
            "has_python": any(f.endswith(".py") for _, _, files in os.walk(full_path) for f in files),
        }

    def _cross_pollinate(self, description: str, params: dict) -> dict:
        technique = params.get("technique", "").lower()
        suggestions = []

        all_models = asian_ai.list_all()
        for m in all_models:
            for cap in m.capabilities:
                if technique and technique in cap:
                    suggestions.append({
                        "model": m.name,
                        "technique": cap,
                        "description": m.description[:120],
                    })

        if not suggestions:
            suggestions = [
                {"model": "DeepSeek-V4", "technique": "engram memory - O(1) associative retrieval without vector DB",
                 "description": "Apply DeepSeek-V4 Engram memory pattern to MYTHOS memory system"},
                {"model": "EXAONE-4.0", "technique": "hybrid reasoning - non-reasoning + reasoning mode",
                 "description": "Implement EXAONE-style dual-mode reasoning (fast + deep)"},
                {"model": "Qwen3", "technique": "201-language tokenizer - multilingual token efficiency",
                 "description": "Adopt Qwen3 multilingual tokenizer patterns for better i18n"},
                {"model": "Upstage SOLAR", "technique": "depth up-scaling (DUS) - model architecture scaling",
                 "description": "Apply DUS to scale existing MYTHOS models efficiently"},
                {"model": "MiniMax-M2", "technique": "agentic coding - code generation with tool use",
                 "description": "Integrate MiniMax-M2 agentic coding patterns"},
                {"model": "ELYZA-LLM-Diffusion", "technique": "diffusion language model for fast generation",
                 "description": "Explore diffusion LM for non-autoregressive generation"},
            ]

        return {
            "success": True,
            "suggestions": suggestions[:10],
            "count": len(suggestions),
        }

    def _optimize_multilingual(self, description: str, params: dict) -> dict:
        target_lang = params.get("language", "").lower()
        insights = []

        if target_lang in ("ja", "japanese", "jp"):
            models_info = asian_ai.list_by_country("japan")
            insights.append(f"Japanese optimization: {len(models_info)} Japanese models available")
            insights.append("ELYZA-LLM-Diffusion offers fast non-autoregressive generation")
            insights.append("rinna provides compact GPT-NeoX models for efficient Japanese inference")
            insights.append("Key challenge: Japanese tokenization requires 2-3x more tokens than English")
        elif target_lang in ("ko", "korean", "kr"):
            models_info = asian_ai.list_by_country("korea")
            insights.append(f"Korean optimization: {len(models_info)} Korean models available")
            insights.append("HyperCLOVA X has specialized Korean tokenizer (2x more efficient)")
            insights.append("EXAONE excels at Korean cultural context understanding")
        elif target_lang in ("zh", "chinese", "cn"):
            models_info = asian_ai.list_by_country("china")
            insights.append(f"Chinese optimization: {len(models_info)} Chinese models available")
            insights.append("Qwen3 supports 201 languages with strong Chinese performance")
            insights.append("GLM-5 and DeepSeek-V4 offer competitive Chinese generation")
        else:
            insights.append("General multilingual optimization using Asian AI patterns")

        return {
            "success": True,
            "language": target_lang or "general",
            "insights": insights,
        }

    def _apply_reasoning_pattern(self, description: str, params: dict) -> dict:
        pattern_type = params.get("pattern", "hybrid").lower()
        patterns = []

        if pattern_type in ("hybrid", "exaone"):
            patterns.append({
                "name": "EXAONE Hybrid Reasoning",
                "description": "Dual-mode: non-reasoning (fast) + reasoning (deep) in same model",
                "implementation": "Use think/rethink tags to switch modes based on task complexity",
            })
        if pattern_type in ("deepseek", "r1"):
            patterns.append({
                "name": "DeepSeek-R1 Reasoning",
                "description": "Chain-of-thought with self-verification and RL-based improvement",
                "implementation": "Apply GRPO (Group Relative Policy Optimization) for reasoning RL",
            })
        if pattern_type in ("moe", "mixture"):
            patterns.append({
                "name": "MoE Routing (DeepSeek/MiniMax style)",
                "description": "Load-balanced expert routing with auxiliary-loss-free loading",
                "implementation": "Adopt DeepSeek-V3 style auxiliary-loss-free MoE for expert balance",
            })

        return {
            "success": True,
            "patterns": patterns,
        }

    def _default_research(self, task_type: str, description: str) -> dict:
        thinking = self.think(
            prompt=f"Apply Asian AI knowledge to: {description} (task_type: {task_type})",
            context=asian_ai.get_system_prompt_enhancement(),
            task_type="research",
            max_tokens=1024,
        )
        return {
            "success": bool(thinking),
            "insight": thinking[:500] if thinking else "No insight generated",
        }


asian_ai_agent = AsianAIAgent()
