"""
Asian AI Integration Module - bridges cloned Asian AI repos into MYTHOS.

Provides unified access to Chinese, Japanese, and Korean AI models
cloned in the asian_ai/ directory. Auto-indexes repos, exposes model
capabilities, and enables the system to learn from Asian AI research.
"""

import json
import os
import logging
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

ASIAN_AI_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "asian_ai")


@dataclass
class AsianModel:
    """Represents an Asian AI model cloned in the project."""
    name: str
    country: str           # china, japan, korea
    vendor: str
    repo_path: str
    description: str
    parameters: str        # e.g. "7B", "70B", "1.6T MoE"
    license_type: str
    languages: List[str]   # e.g. ["zh", "en"]
    capabilities: List[str]
    huggingface_id: str    # HuggingFace model ID if available
    github_url: str
    is_moe: bool = False
    is_multimodal: bool = False
    context_length: int = 32768


# ─── Registry of all discovered Asian AI models ────────────────

ASIAN_MODELS_REGISTRY: List[AsianModel] = [
    # ═══════════════════════════════════════════════════════════
    # CHINESE MODELS
    # ═══════════════════════════════════════════════════════════
    AsianModel(
        name="DeepSeek-R1",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepSeek-R1"),
        description="First-gen reasoning model with chain-of-thought, 1.5B-70B variants",
        parameters="1.5B-70B", license_type="MIT",
        languages=["zh", "en"], capabilities=["reasoning", "math", "code", "general"],
        huggingface_id="deepseek-ai/DeepSeek-R1",
        github_url="https://github.com/deepseek-ai/DeepSeek-R1",
        context_length=65536,
    ),
    AsianModel(
        name="DeepSeek-V3",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepSeek-V3"),
        description="MoE model with 671B total / 37B active, MLA attention, FP8 training",
        parameters="671B MoE", license_type="MIT",
        languages=["zh", "en"], capabilities=["reasoning", "code", "general", "math"],
        huggingface_id="deepseek-ai/DeepSeek-V3",
        github_url="https://github.com/deepseek-ai/DeepSeek-V3",
        is_moe=True, context_length=131072,
    ),
    AsianModel(
        name="DeepSeek-V4",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepSeek-V4"),
        description="1.6T MoE, Engram memory architecture, O(1) associative retrieval",
        parameters="1.6T MoE", license_type="MIT",
        languages=["zh", "en"], capabilities=["reasoning", "memory", "code", "general"],
        huggingface_id="deepseek-ai/DeepSeek-V4",
        github_url="https://github.com/bailaiOWO/DeepSeek-V4",
        is_moe=True, context_length=262144,
    ),
    AsianModel(
        name="DeepEP",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepEP"),
        description="Expert-parallel communication library for MoE training/inference",
        parameters="N/A", license_type="MIT",
        languages=["en"], capabilities=["infra", "distributed"],
        huggingface_id="",
        github_url="https://github.com/deepseek-ai/DeepEP",
    ),
    AsianModel(
        name="DeepGEMM",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepGEMM"),
        description="FP8 GEMM library for matrix multiplication, CUDA-optimized",
        parameters="N/A", license_type="MIT",
        languages=["en"], capabilities=["infra", "cuda", "performance"],
        huggingface_id="",
        github_url="https://github.com/deepseek-ai/DeepGEMM",
    ),
    AsianModel(
        name="DeepSpec",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "DeepSpec"),
        description="Speculative decoding acceleration for LLM inference",
        parameters="N/A", license_type="MIT",
        languages=["en"], capabilities=["infra", "inference", "optimization"],
        huggingface_id="",
        github_url="https://github.com/deepseek-ai/DeepSpec",
    ),
    AsianModel(
        name="3FS",
        country="china", vendor="DeepSeek",
        repo_path=os.path.join("chinese", "3FS"),
        description="Fire-Flyer File System - high-performance distributed FS for AI",
        parameters="N/A", license_type="MIT",
        languages=["en"], capabilities=["infra", "storage", "distributed"],
        huggingface_id="",
        github_url="https://github.com/deepseek-ai/3FS",
    ),
    AsianModel(
        name="Qwen",
        country="china", vendor="Alibaba Cloud (QwenLM)",
        repo_path=os.path.join("chinese", "Qwen"),
        description="Qwen series base repo - 2.5, 3, 3.5 family, SOTA multilingual",
        parameters="0.5B-236B MoE", license_type="Apache 2.0",
        languages=["zh", "en", "multilingual"], capabilities=["general", "code", "math", "reasoning"],
        huggingface_id="Qwen/Qwen3-235B-A22B",
        github_url="https://github.com/QwenLM/Qwen",
        is_moe=True, context_length=131072,
    ),
    AsianModel(
        name="Qwen3",
        country="china", vendor="Alibaba Cloud (QwenLM)",
        repo_path=os.path.join("chinese", "Qwen3"),
        description="Qwen3 series - 0.6B to 235B MoE, 201 languages support",
        parameters="0.6B-235B MoE", license_type="Apache 2.0",
        languages=["zh", "en", "multilingual"], capabilities=["general", "code", "math", "multilingual"],
        huggingface_id="Qwen/Qwen3-235B-A22B",
        github_url="https://github.com/QwenLM/Qwen3",
        is_moe=True, context_length=131072,
    ),
    AsianModel(
        name="GLM-5",
        country="china", vendor="Zhipu AI (zai-org)",
        repo_path=os.path.join("chinese", "GLM-5"),
        description="GLM-5 series - competitive with GPT-4, strong Chinese understanding",
        parameters="~130B", license_type="MIT",
        languages=["zh", "en"], capabilities=["general", "reasoning", "code"],
        huggingface_id="zai-org/GLM-5",
        github_url="https://github.com/zai-org/GLM-5",
        context_length=131072,
    ),
    AsianModel(
        name="MiniMax-M2",
        country="china", vendor="MiniMax",
        repo_path=os.path.join("chinese", "MiniMax-M2"),
        description="MiniMax-M2 - coding and agentic model, 456B MoE",
        parameters="456B MoE", license_type="MIT",
        languages=["zh", "en"], capabilities=["code", "agentic", "general"],
        huggingface_id="MiniMaxAI/MiniMax-M2",
        github_url="https://github.com/MiniMax-AI/MiniMax-M2",
        is_moe=True, context_length=262144,
    ),
    AsianModel(
        name="MetaGPT",
        country="china", vendor="MetaGPT",
        repo_path=os.path.join("chinese", "MetaGPT"),
        description="Multi-agent framework simulating software company with SOPs",
        parameters="N/A", license_type="MIT",
        languages=["en", "zh"], capabilities=["agentic", "multi-agent", "code-gen"],
        huggingface_id="",
        github_url="https://github.com/geekan/MetaGPT",
    ),
    AsianModel(
        name="RAGFlow",
        country="china", vendor="InfiniFlow",
        repo_path=os.path.join("chinese", "RAGFlow"),
        description="Open-source RAG engine with deep document understanding",
        parameters="N/A", license_type="Apache 2.0",
        languages=["zh", "en", "multilingual"], capabilities=["rag", "document", "search"],
        huggingface_id="",
        github_url="https://github.com/infiniflow/ragflow",
    ),
    AsianModel(
        name="FastGPT",
        country="china", vendor="Labring",
        repo_path=os.path.join("chinese", "FastGPT"),
        description="Knowledge-based Q&A platform with workflow automation",
        parameters="N/A", license_type="MIT",
        languages=["zh", "en"], capabilities=["rag", "qa", "workflow"],
        huggingface_id="",
        github_url="https://github.com/labring/FastGPT",
    ),
    AsianModel(
        name="Dify",
        country="china", vendor="Langgenius",
        repo_path=os.path.join("chinese", "Dify"),
        description="LLM app development platform with RAG, agent, workflow",
        parameters="N/A", license_type="Apache 2.0",
        languages=["zh", "en", "multilingual"], capabilities=["rag", "agentic", "workflow", "llmops"],
        huggingface_id="",
        github_url="https://github.com/langgenius/dify",
    ),
    AsianModel(
        name="PaddleOCR",
        country="china", vendor="Baidu (PaddlePaddle)",
        repo_path=os.path.join("chinese", "PaddleOCR"),
        description="OCR engine with 80+ language support, PP-OCRv4",
        parameters="N/A", license_type="Apache 2.0",
        languages=["multilingual"], capabilities=["ocr", "vision", "document"],
        huggingface_id="",
        github_url="https://github.com/PaddlePaddle/PaddleOCR",
    ),
    AsianModel(
        name="GLM-4",
        country="china", vendor="THUDM (Tsinghua)",
        repo_path=os.path.join("chinese", "GLM-4"),
        description="GLM-4 series by Tsinghua University, strong Chinese LLM",
        parameters="~130B", license_type="MIT",
        languages=["zh", "en"], capabilities=["general", "reasoning", "code"],
        huggingface_id="THUDM/glm-4-9b",
        github_url="https://github.com/THUDM/GLM-4",
        context_length=131072,
    ),
    AsianModel(
        name="Qwen-Agent",
        country="china", vendor="Alibaba Cloud (QwenLM)",
        repo_path=os.path.join("chinese", "Qwen-Agent"),
        description="Agent framework for Qwen models with tool use, code interpreter",
        parameters="N/A", license_type="Apache 2.0",
        languages=["zh", "en"], capabilities=["agentic", "tools", "code-interpreter"],
        huggingface_id="",
        github_url="https://github.com/QwenLM/Qwen-Agent",
    ),

    # ═══════════════════════════════════════════════════════════
    # JAPANESE MODELS (HuggingFace-only, no public GitHub code)
    # ═══════════════════════════════════════════════════════════
    AsianModel(
        name="ELYZA-LLM-Diffusion",
        country="japan", vendor="ELYZA",
        repo_path="",
        description="Diffusion language model for Japanese, Dream 7B-based, fast generation",
        parameters="7B", license_type="MIT",
        languages=["ja"], capabilities=["generation", "japanese", "diffusion"],
        huggingface_id="elyza/ELYZA-Diffusion-Instruct-1.0-Dream-7B",
        github_url="https://huggingface.co/elyza",
    ),
    AsianModel(
        name="Llama-3-ELYZA-JP-70B",
        country="japan", vendor="ELYZA",
        repo_path="",
        description="Llama 3 finetuned for Japanese, exceeds GPT-4 on Japanese benchmarks",
        parameters="70B", license_type="Llama 3 Community",
        languages=["ja", "en"], capabilities=["general", "japanese", "reasoning"],
        huggingface_id="elyza/Llama-3-ELYZA-JP-70B",
        github_url="https://huggingface.co/elyza",
        context_length=8192,
    ),
    AsianModel(
        name="ELYZA-japanese-Llama-2-7b",
        country="japan", vendor="ELYZA",
        repo_path="",
        description="Llama 2 with Japanese continual pre-training, 7B params",
        parameters="7B", license_type="MIT",
        languages=["ja", "en"], capabilities=["general", "japanese"],
        huggingface_id="elyza/ELYZA-japanese-Llama-2-7b",
        github_url="https://huggingface.co/elyza",
    ),
    AsianModel(
        name="rinna-japanese-gpt-neox-3.6b",
        country="japan", vendor="rinna Co.",
        repo_path="",
        description="Japanese GPT-NeoX 3.6B, trained on 312B tokens CC-100 + Wikipedia",
        parameters="3.6B", license_type="MIT",
        languages=["ja"], capabilities=["generation", "japanese"],
        huggingface_id="rinna/japanese-gpt-neox-3.6b",
        github_url="https://huggingface.co/rinna",
    ),
    AsianModel(
        name="rinna-japanese-gpt-1b",
        country="japan", vendor="rinna Co.",
        repo_path="",
        description="Japanese GPT-1B, compact model for Japanese generation",
        parameters="1B", license_type="MIT",
        languages=["ja"], capabilities=["generation", "japanese"],
        huggingface_id="rinna/japanese-gpt-1b",
        github_url="https://huggingface.co/rinna",
    ),
    AsianModel(
        name="rinna-bilingual-gpt-neox-4b",
        country="japan", vendor="rinna Co.",
        repo_path="",
        description="Bilingual (JA/EN) GPT-NeoX 4B, instruction-tuned with PPO",
        parameters="4B", license_type="MIT",
        languages=["ja", "en"], capabilities=["generation", "bilingual", "instruction"],
        huggingface_id="rinna/bilingual-gpt-neox-4b-instruction-ppo",
        github_url="https://huggingface.co/rinna",
    ),
    AsianModel(
        name="Stockmark-LLM",
        country="japan", vendor="Stockmark",
        repo_path="",
        description="Japanese business LLM, strong on keigo and business Japanese",
        parameters="~13B", license_type="MIT",
        languages=["ja"], capabilities=["business", "japanese", "keigo"],
        huggingface_id="stockmark/stockmark-13b",
        github_url="https://huggingface.co/stockmark",
    ),
    AsianModel(
        name="PLaMo",
        country="japan", vendor="Preferred Networks (PFN)",
        repo_path="",
        description="Japanese LLM by Preferred Networks, strong multi-turn conversation",
        parameters="~13B", license_type="MIT",
        languages=["ja", "en"], capabilities=["general", "japanese", "conversation"],
        huggingface_id="pfnet/plamo-13b",
        github_url="https://huggingface.co/pfnet",
    ),
    AsianModel(
        name="Sakana-AI",
        country="japan", vendor="Sakana AI",
        repo_path="",
        description="Evolutionary model merging by Sakana AI (former Google researchers)",
        parameters="~7B-70B", license_type="Apache 2.0",
        languages=["ja", "en", "multilingual"], capabilities=["merging", "evolutionary", "general"],
        huggingface_id="sakana-ai",
        github_url="https://huggingface.co/sakana-ai",
    ),

    # ═══════════════════════════════════════════════════════════
    # KOREAN MODELS
    # ═══════════════════════════════════════════════════════════
    AsianModel(
        name="EXAONE-4.5",
        country="korea", vendor="LG AI Research",
        repo_path=os.path.join("korean", "EXAONE-4.5"),
        description="First open-weight VLM by LG, 33B, vision-language, multilingual",
        parameters="33B", license_type="EXAONE AI License 1.2-NC",
        languages=["ko", "en", "ja", "es", "de", "vi"], capabilities=["vision", "language", "multimodal", "reasoning"],
        huggingface_id="LGAI-EXAONE/EXAONE-4.5",
        github_url="https://github.com/LG-AI-EXAONE/EXAONE-4.5",
        is_multimodal=True, context_length=32768,
    ),
    AsianModel(
        name="EXAONE-4.0",
        country="korea", vendor="LG AI Research",
        repo_path=os.path.join("korean", "EXAONE-4.0"),
        description="Hybrid reasoning model 32B, non-reasoning + reasoning mode, agentic",
        parameters="32B", license_type="EXAONE AI License 1.2-NC",
        languages=["ko", "en", "es"], capabilities=["reasoning", "agentic", "general"],
        huggingface_id="LGAI-EXAONE/EXAONE-4.0-32B",
        github_url="https://github.com/LG-AI-EXAONE/EXAONE-4.0",
        context_length=32768,
    ),
    AsianModel(
        name="EXAONE-Deep",
        country="korea", vendor="LG AI Research",
        repo_path=os.path.join("korean", "EXAONE-Deep"),
        description="Reasoning-enhanced model series 2.4B-32B, deep CoT",
        parameters="2.4B-32B", license_type="EXAONE AI License 1.1-NC",
        languages=["ko", "en"], capabilities=["reasoning", "deep-think"],
        huggingface_id="LGAI-EXAONE/EXAONE-Deep-32B",
        github_url="https://github.com/LG-AI-EXAONE/EXAONE-Deep",
    ),
    AsianModel(
        name="K-EXAONE",
        country="korea", vendor="LG AI Research",
        repo_path="",
        description="236B MoE with 23B active, Korea's frontier-level model",
        parameters="236B MoE", license_type="EXAONE AI License 1.1-NC",
        languages=["ko", "en"], capabilities=["general", "reasoning", "korean"],
        huggingface_id="LGAI-EXAONE/K-EXAONE-236B",
        github_url="https://huggingface.co/LGAI-EXAONE",
        is_moe=True, context_length=65536,
    ),
    AsianModel(
        name="HyperCLOVA-X-SEED-Think-32B",
        country="korea", vendor="NAVER Cloud",
        repo_path=os.path.join("korean", "OmniServe"),
        description="Reasoning VLM 32B, image/video understanding, OmniServe inference",
        parameters="32B", license_type="Apache 2.0",
        languages=["ko", "en", "ja", "zh"], capabilities=["reasoning", "vision", "multimodal"],
        huggingface_id="naver-hyperclovax/HyperCLOVAX-SEED-Think-32B",
        github_url="https://github.com/NAVER-Cloud-HyperCLOVA-X/OmniServe",
        is_multimodal=True, context_length=32768,
    ),
    AsianModel(
        name="HyperCLOVA-X-SEED-Omni-8B",
        country="korea", vendor="NAVER Cloud",
        repo_path=os.path.join("korean", "OmniServe"),
        description="Full multimodal 8B: text, image, video, audio I/O",
        parameters="8B", license_type="Apache 2.0",
        languages=["ko", "en", "ja", "zh"], capabilities=["vision", "audio", "multimodal", "generation"],
        huggingface_id="naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B",
        github_url="https://github.com/NAVER-Cloud-HyperCLOVA-X/OmniServe",
        is_multimodal=True,
    ),
    AsianModel(
        name="SOLAR-10.7B",
        country="korea", vendor="Upstage",
        repo_path=os.path.join("korean", "Upstage-cookbook"),
        description="Depth Up-Scaling technique, outperformed Mixtral 8x7B at 10.7B",
        parameters="10.7B", license_type="CC BY-NC 4.0",
        languages=["en", "ko"], capabilities=["general", "reasoning", "code"],
        huggingface_id="upstage/SOLAR-10.7B-v1.0",
        github_url="https://github.com/UpstageAI/cookbook",
    ),
    AsianModel(
        name="Solar-Open-100B",
        country="korea", vendor="Upstage",
        repo_path="",
        description="100B MoE model, top Korean model on Open-LLM leaderboard",
        parameters="100B MoE", license_type="Upstage Solar License",
        languages=["en", "ko"], capabilities=["general", "reasoning", "code", "multilingual"],
        huggingface_id="upstage/Solar-Open-100B",
        github_url="https://huggingface.co/upstage",
        is_moe=True, context_length=32768,
    ),
    AsianModel(
        name="Solar-Pro",
        country="korea", vendor="Upstage",
        repo_path="",
        description="22B model, most intelligent LLM on a single GPU",
        parameters="22B", license_type="Upstage Solar License",
        languages=["en", "ko"], capabilities=["general", "reasoning", "single-gpu"],
        huggingface_id="upstage/solar-pro-preview-instruct",
        github_url="https://huggingface.co/upstage",
    ),
]


class AsianAIIntegration:
    """Central hub for Asian AI capabilities within MYTHOS."""

    def __init__(self) -> None:
        self.models: Dict[str, AsianModel] = {}
        self._repo_index: Dict[str, dict] = {}
        self._build_index()

    def _build_index(self) -> None:
        for m in ASIAN_MODELS_REGISTRY:
            self.models[m.name.lower()] = m

    def get_model(self, name: str) -> Optional[AsianModel]:
        key = name.lower().replace(" ", "-").replace("_", "-")
        return self.models.get(key)

    def list_by_country(self, country: str) -> List[AsianModel]:
        return [m for m in ASIAN_MODELS_REGISTRY if m.country == country]

    def list_by_capability(self, capability: str) -> List[AsianModel]:
        return [m for m in ASIAN_MODELS_REGISTRY if capability in m.capabilities]

    def list_by_vendor(self, vendor: str) -> List[AsianModel]:
        return [m for m in ASIAN_MODELS_REGISTRY if vendor.lower() in m.vendor.lower()]

    def list_all(self) -> List[AsianModel]:
        return list(ASIAN_MODELS_REGISTRY)

    def search_repos(self, query: str) -> List[dict]:
        results = []
        for root, dirs, files in os.walk(ASIAN_AI_DIR):
            rel = os.path.relpath(root, ASIAN_AI_DIR)
            if rel == "." or rel.startswith("."):
                continue
            for f in files:
                if f.endswith((".md", ".py", ".json", ".yaml", ".toml")):
                    path = os.path.join(root, f)
                    try:
                        with open(path, "r", encoding="utf-8", errors="ignore") as fp:
                            content = fp.read(4096)
                            if query.lower() in content.lower():
                                results.append({"path": rel, "file": f})
                    except Exception:
                        continue
        return results

    def get_repo_stats(self) -> Dict[str, Any]:
        stats = {"total": 0, "china": 0, "japan": 0, "korea": 0, "downloadable": 0}
        for m in ASIAN_MODELS_REGISTRY:
            stats[m.country] = stats.get(m.country, 0) + 1
            stats["total"] += 1
            if m.huggingface_id:
                stats["downloadable"] += 1
        return stats

    def get_system_prompt_enhancement(self) -> str:
        enhancements = []
        chinese = self.list_by_country("china")
        japanese = self.list_by_country("japan")
        korean = self.list_by_country("korea")

        enhancements.append("=== ASIAN AI KNOWLEDGE INTEGRATION ===")
        enhancements.append(f"Chinese AI Models ({len(chinese)}):")
        for m in chinese[:5]:
            enhancements.append(f"  - {m.name}: {m.description[:80]}")
        enhancements.append(f"Japanese AI Models ({len(japanese)}):")
        for m in japanese[:5]:
            enhancements.append(f"  - {m.name}: {m.description[:80]}")
        enhancements.append(f"Korean AI Models ({len(korean)}):")
        for m in korean[:5]:
            enhancements.append(f"  - {m.name}: {m.description[:80]}")

        enhancements.append("")
        enhancements.append("You can leverage Asian AI techniques:")
        enhancements.append("- DeepSeek-style routing MoE for efficient scaling")
        enhancements.append("- GLM-5 / MiniMax-M2 code generation patterns")
        enhancements.append("- EXAONE hybrid reasoning (non-reasoning + reasoning mode)")
        enhancements.append("- HyperCLOVA X multilingual tokenizer optimized for Asian languages")
        enhancements.append("- ELYZA diffusion language model for faster generation")
        enhancements.append("- Upstage Depth Up-Scaling for model architecture")
        enhancements.append("- Qwen3 201-language multilingual support patterns")

        return "\n".join(enhancements)


asian_ai = AsianAIIntegration()
