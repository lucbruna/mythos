"""
╔══════════════════════════════════════════════════════════════╗
║              MODEL MANAGER - Download & Load LLMs            ║
║              Updated with 2025-2026 State-of-the-Art         ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import json
import time
import logging
from typing import Optional, Tuple

from core import config

_logger = logging.getLogger(__name__)

# ─── 2025-2026 Models (GGUF format) ──────────────────────────
# Organized by capability tier with latest models

AVAILABLE_MODELS = {
    # ── TIER 1: Ultra-lightweight (edge/mobile) ──
    "qwen3-0.6b": {
        "repo": "bartowski/Qwen_Qwen3-0.6B-GGUF",
        "file": "Qwen_Qwen3-0.6B-Q4_K_M.gguf",
        "size_mb": 500,
        "description": "Qwen3 0.6B - Ultra-rápido, ideal para tasks simples",
        "context": 32768,
        "quality": "Bom",
        "tier": "edge"
    },
    "qwen3-1.7b": {
        "repo": "bartowski/Qwen_Qwen3-1.7B-GGUF",
        "file": "Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        "size_mb": 1100,
        "description": "Qwen3 1.7B - Rápido e eficiente para CPU",
        "context": 32768,
        "quality": "Bom",
        "tier": "light"
    },

    # ── TIER 2: Sweet spot (local desktop) ──
    "qwen3-4b": {
        "repo": "bartowski/Qwen_Qwen3-4B-GGUF",
        "file": "Qwen_Qwen3-4B-Q4_K_M.gguf",
        "size_mb": 2500,
        "description": "Qwen3 4B - Excelente equilíbrio qualidade/velocidade",
        "context": 32768,
        "quality": "Muito Bom",
        "tier": "balanced"
    },
    "phi-4-mini": {
        "repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        "file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "size_mb": 2300,
        "description": "Phi-4 Mini - Microsoft, melhor raciocínio por tamanho",
        "context": 128000,
        "quality": "Muito Bom",
        "tier": "balanced"
    },
    "gemma-3-4b": {
        "repo": "bartowski/google_gemma-3-4b-it-GGUF",
        "file": "google_gemma-3-4b-it-Q4_K_M.gguf",
        "size_mb": 2500,
        "description": "Gemma 3 4B - Google, versátil e multilingual",
        "context": 128000,
        "quality": "Muito Bom",
        "tier": "balanced"
    },

    # ── TIER 3: High quality (powerful local) ──
    "qwen3-8b": {
        "repo": "bartowski/Qwen_Qwen3-8B-GGUF",
        "file": "Qwen_Qwen3-8B-Q4_K_M.gguf",
        "size_mb": 5000,
        "description": "Qwen3 8B - Excelente para código e raciocínio",
        "context": 32768,
        "quality": "Excelente",
        "tier": "high"
    },
    "phi-4": {
        "repo": "bartowski/phi-4-GGUF",
        "file": "phi-4-Q4_K_M.gguf",
        "size_mb": 9100,
        "description": "Phi-4 14B - Microsoft, raciocínio avançado",
        "context": 16384,
        "quality": "Excelente",
        "tier": "high"
    },
    "gemma-3-12b": {
        "repo": "bartowski/google_gemma-3-12b-it-GGUF",
        "file": "google_gemma-3-12b-it-Q4_K_M.gguf",
        "size_mb": 7500,
        "description": "Gemma 3 12B - Google,全能 com multimodal",
        "context": 128000,
        "quality": "Excelente",
        "tier": "high"
    },
    "llama-3.3-8b": {
        "repo": "bartowski/allura-forge_Llama-3.3-8B-Instruct-GGUF",
        "file": "allura-forge_Llama-3.3-8B-Instruct-Q4_K_M.gguf",
        "size_mb": 5100,
        "description": "Llama 3.3 8B - Meta, geral e confiável",
        "context": 128000,
        "quality": "Excelente",
        "tier": "high"
    },

    # ── TIER 4: Premium (precisa de GPU/RAM) ──
    "qwen3-14b": {
        "repo": "bartowski/Qwen_Qwen3-14B-GGUF",
        "file": "Qwen_Qwen3-14B-Q4_K_M.gguf",
        "size_mb": 9000,
        "description": "Qwen3 14B - Premium, raciocínio avançado",
        "context": 32768,
        "quality": "Excepcional",
        "tier": "premium"
    },
    "deepseek-r1-8b": {
        "repo": "mradermacher/DeepSeek-R1-Distill-Qwen-8B-Abliterated-i1-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-8B-Abliterated.i1-Q4_K_M.gguf",
        "size_mb": 4900,
        "description": "DeepSeek R1 8B - Raciocínio profundo, thinking mode",
        "context": 65536,
        "quality": "Excepcional",
        "tier": "premium"
    },

    # ── ASIAN AI MODELS (Chinese/Japanese/Korean GGUF) ──

    # ── Chinese Models ──
    "deepseek-v3-7b": {
        "repo": "bartowski/DeepSeek-V3-7B-GGUF",
        "file": "DeepSeek-V3-7B-Q4_K_M.gguf",
        "size_mb": 4500,
        "description": "DeepSeek V3 7B - MoE reasoning, Chinese/English bilingual",
        "context": 131072,
        "quality": "Excelente",
        "tier": "high"
    },
    "glm-5-9b": {
        "repo": "bartowski/GLM-5-9B-GGUF",
        "file": "GLM-5-9B-Q4_K_M.gguf",
        "size_mb": 5500,
        "description": "GLM-5 9B - Zhipu AI, Chinese/English bilingual, rivaling GPT-4",
        "context": 131072,
        "quality": "Excelente",
        "tier": "high"
    },

    # ── Japanese Models ──
    "elyza-japanese-llama-3-8b": {
        "repo": "elyza/Llama-3-ELYZA-JP-8B-GGUF",
        "file": "Llama-3-ELYZA-JP-8B-Q4_K_M.gguf",
        "size_mb": 5000,
        "description": "ELYZA Llama 3 JP 8B - Japanese-optimized, exceeds GPT-3.5 on JP tasks",
        "context": 8192,
        "quality": "Excelente",
        "tier": "high"
    },
    "rinna-japanese-gpt-neox-3.6b": {
        "repo": "rinna/japanese-gpt-neox-3.6b",
        "file": "japanese-gpt-neox-3.6b-Q4_K_M.gguf",
        "size_mb": 2200,
        "description": "rinna Japanese GPT-NeoX 3.6B - compact Japanese generation model",
        "context": 4096,
        "quality": "Bom",
        "tier": "balanced"
    },
    "stockmark-13b": {
        "repo": "stockmark/stockmark-13b-GGUF",
        "file": "stockmark-13b-Q4_K_M.gguf",
        "size_mb": 7800,
        "description": "Stockmark 13B - Japanese business LLM, strong keigo",
        "context": 4096,
        "quality": "Muito Bom",
        "tier": "high"
    },

    # ── Korean Models ──
    "exaone-4.0-8b": {
        "repo": "LGAI-EXAONE/EXAONE-4.0-8B-GGUF",
        "file": "EXAONE-4.0-8B-Q4_K_M.gguf",
        "size_mb": 4800,
        "description": "EXAONE 4.0 8B - LG, hybrid reasoning (fast+deep), bilingual KO/EN",
        "context": 32768,
        "quality": "Excelente",
        "tier": "high"
    },
    "solar-10.7b": {
        "repo": "upstage/SOLAR-10.7B-v1.0-GGUF",
        "file": "SOLAR-10.7B-v1.0-Q4_K_M.gguf",
        "size_mb": 6500,
        "description": "SOLAR 10.7B - Upstage, Depth Up-Scaling, outperforms Mixtral 8x7B",
        "context": 4096,
        "quality": "Excelente",
        "tier": "high"
    },
    "solar-pro-22b": {
        "repo": "upstage/solar-pro-preview-instruct-GGUF",
        "file": "solar-pro-preview-instruct-Q4_K_M.gguf",
        "size_mb": 12000,
        "description": "Solar Pro 22B - Upstage, most intelligent LLM on single GPU",
        "context": 4096,
        "quality": "Excepcional",
        "tier": "premium"
    },
    "hyperclova-x-seed-1.5b": {
        "repo": "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-1.5B-GGUF",
        "file": "HyperCLOVAX-SEED-Text-Instruct-1.5B-Q4_K_M.gguf",
        "size_mb": 1000,
        "description": "HyperCLOVA X SEED 1.5B - NAVER, lightweight Korean model",
        "context": 4096,
        "quality": "Bom",
        "tier": "light"
    },

    # ── GLOBAL AI MODELS (USA, Russia, Europe GGUF) ──

    # ── USA Models ──
    "llama-4-scout-17b": {
        "repo": "bartowski/Llama-4-Scout-17B-16E-GGUF",
        "file": "Llama-4-Scout-17B-16E-Q4_K_M.gguf",
        "size_mb": 10000,
        "description": "Llama 4 Scout 17B MoE - Meta, 10M token context, open-weight",
        "context": 10_000_000,
        "quality": "Excepcional",
        "tier": "premium"
    },
    "gemma-3-12b": {
        "repo": "bartowski/google_gemma-3-12b-it-GGUF",
        "file": "google_gemma-3-12b-it-Q4_K_M.gguf",
        "size_mb": 7500,
        "description": "Gemma 3 12B - Google, multilingual 128K context",
        "context": 131072,
        "quality": "Excelente",
        "tier": "high"
    },
    "gemma-3-4b": {
        "repo": "bartowski/google_gemma-3-4b-it-GGUF",
        "file": "google_gemma-3-4b-it-Q4_K_M.gguf",
        "size_mb": 2500,
        "description": "Gemma 3 4B - Google, versátil e multilingual para CPU",
        "context": 131072,
        "quality": "Muito Bom",
        "tier": "balanced"
    },

    # ── Europe Models ──
    "mistral-small-4-24b": {
        "repo": "bartowski/Mistral-Small-4-24B-GGUF",
        "file": "Mistral-Small-4-24B-Q4_K_M.gguf",
        "size_mb": 14000,
        "description": "Mistral Small 4 24B - França, Apache 2.0, raciocínio forte",
        "context": 32768,
        "quality": "Excepcional",
        "tier": "premium"
    },
    "mistral-7b": {
        "repo": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "file": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "size_mb": 4200,
        "description": "Mistral 7B - França, Apache 2.0, clássico e confiável",
        "context": 32768,
        "quality": "Excelente",
        "tier": "high"
    },

    # ── Russia Models ──
    "yandexgpt-5-lite-8b": {
        "repo": "yandex/YandexGPT-5-Lite-8B-GGUF",
        "file": "YandexGPT-5-Lite-8B-Q4_K_M.gguf",
        "size_mb": 5000,
        "description": "YandexGPT 5 Lite 8B - Russo otimizado, Llama-compatível",
        "context": 8192,
        "quality": "Muito Bom",
        "tier": "high"
    },

    # ── LEGACY (kept for compatibility) ──
    "qwen2.5-7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "file": "qwen2.5-7b-instruct-q4_k_m.gguf",
        "size_mb": 4500,
        "description": "Qwen 2.5 7B - Legacy, ainda confiável",
        "context": 32768,
        "quality": "Bom",
        "tier": "legacy"
    },
    "gemma-2-2b": {
        "repo": "bartowski/gemma-2-2b-it-GGUF",
        "file": "gemma-2-2b-it-Q4_K_M.gguf",
        "size_mb": 1600,
        "description": "Gemma 2 2B - Legacy, rápido e compacto",
        "context": 8192,
        "quality": "Bom",
        "tier": "legacy"
    },
}

# Default priority: prefer newer, higher-quality models
DEFAULT_PRIORITY = [
    "qwen3-1.7b",
    "qwen3-4b", "phi-4-mini", "gemma-3-4b",
    "phi-4", "qwen3-8b", "gemma-3-12b", "llama-3.3-8b",
    "deepseek-v3-7b", "glm-5-9b", "exaone-4.0-8b",
    "solar-10.7b", "elyza-japanese-llama-3-8b",
    "mistral-7b", "yandexgpt-5-lite-8b",
    "llama-4-scout-17b", "mistral-small-4-24b",
    "qwen3-14b", "deepseek-r1-8b", "solar-pro-22b",
    "qwen3-0.6b",
    "hyperclova-x-seed-1.5b", "rinna-japanese-gpt-neox-3.6b", "stockmark-13b",
    "qwen2.5-7b", "gemma-2-2b"
]


class ModelManager:
    """Manages model downloading, listing, and loading."""

    def __init__(self) -> None:
        self.models_dir = config.MODELS_DIR
        os.makedirs(self.models_dir, exist_ok=True)

    def list_downloaded(self) -> list:
        downloaded = []
        for name, info in AVAILABLE_MODELS.items():
            model_path = os.path.join(self.models_dir, info["file"])
            if os.path.exists(model_path):
                size = os.path.getsize(model_path) / (1024 * 1024)
                downloaded.append({
                    "id": name,
                    "file": info["file"],
                    "path": model_path,
                    "size_mb": round(size, 1),
                    "description": info["description"],
                    "quality": info["quality"],
                    "tier": info.get("tier", "unknown"),
                    "context": info.get("context", 4096)
                })
        return downloaded

    def list_available(self) -> list:
        models = []
        for name, info in AVAILABLE_MODELS.items():
            model_path = os.path.join(self.models_dir, info["file"])
            models.append({
                "id": name,
                "repo": info["repo"],
                "file": info["file"],
                "size_mb": info["size_mb"],
                "description": info["description"],
                "quality": info["quality"],
                "tier": info.get("tier", "unknown"),
                "context": info.get("context", 4096),
                "downloaded": os.path.exists(model_path),
                "path": model_path if os.path.exists(model_path) else None
            })
        # Sort by tier preference
        tier_order = {"premium": 0, "high": 1, "balanced": 2, "light": 3, "edge": 4, "legacy": 5}
        models.sort(key=lambda m: (tier_order.get(m["tier"], 9), m["size_mb"]))
        return models

    def download_model(self, model_id: str, progress_callback=None) -> Tuple[bool, str]:
        if model_id not in AVAILABLE_MODELS:
            return False, f"Modelo desconhecido: {model_id}"

        info = AVAILABLE_MODELS[model_id]
        model_path = os.path.join(self.models_dir, info["file"])

        if os.path.exists(model_path):
            return True, f"Modelo já existe: {model_path}"

        __logger.info("Download modelo: %s | Tamanho: ~%s MB | Repo: %s", info['description'], info['size_mb'], info['repo'])

        try:
            from huggingface_hub import hf_hub_download
            if progress_callback:
                progress_callback(f"Iniciando download de {info['file']}...")

            path = hf_hub_download(
                repo_id=info["repo"],
                filename=info["file"],
                local_dir=self.models_dir,
                local_dir_use_symlinks=False
            )

            __logger.info("Modelo baixado: %s", path)
            return True, path

        except Exception as e:
            error_msg = f"Erro ao baixar modelo: {str(e)}"
            __logger.error("%s", error_msg)
            return False, error_msg

    def get_default_model(self) -> Optional[str]:
        downloaded = self.list_downloaded()
        if not downloaded:
            return None
        user_pref = self._load_user_pref()
        if user_pref:
            for d in downloaded:
                if d["id"] == user_pref:
                    return d["path"]
        for pref in DEFAULT_PRIORITY:
            for d in downloaded:
                if d["id"] == pref:
                    return d["path"]
        return downloaded[0]["path"]

    def set_user_default(self, model_id: str) -> bool:
        for d in self.list_downloaded():
            if d["id"] == model_id:
                self._save_user_pref(model_id)
                return True
        return False

    def get_user_default(self) -> str:
        return self._load_user_pref() or ""

    def _load_user_pref(self) -> str:
        try:
            if os.path.exists(config.USER_PREFS_FILE):
                with open(config.USER_PREFS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("default_model", "")
        except Exception:
            _logger.warning("except Exception suppressed", exc_info=True)
        return ""

    def _save_user_pref(self, model_id: str):
        try:
            data = {}
            if os.path.exists(config.USER_PREFS_FILE):
                with open(config.USER_PREFS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            data["default_model"] = model_id
            os.makedirs(os.path.dirname(config.USER_PREFS_FILE), exist_ok=True)
            with open(config.USER_PREFS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            _logger.warning("except Exception suppressed", exc_info=True)

    def remove_model(self, model_id: str) -> Tuple[bool, str]:
        if model_id not in AVAILABLE_MODELS:
            return False, f"Modelo desconhecido: {model_id}"
        info = AVAILABLE_MODELS[model_id]
        model_path = os.path.join(self.models_dir, info["file"])
        if not os.path.exists(model_path):
            return False, "Modelo não encontrado"
        try:
            os.remove(model_path)
            return True, f"Modelo removido: {info['file']}"
        except Exception as e:
            return False, f"Erro ao remover: {str(e)}"

    def get_model_info(self, model_id: str) -> Optional[dict]:
        if model_id not in AVAILABLE_MODELS:
            return None
        info = AVAILABLE_MODELS[model_id].copy()
        info["downloaded"] = os.path.exists(
            os.path.join(self.models_dir, info["file"])
        )
        return info


manager = ModelManager()