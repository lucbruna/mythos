"""Providers locais de geração de imagem/vídeo (ComfyUI / WanGP)."""

from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

COMFY_URL = "http://127.0.0.1:8188"
COMFY_DIR = Path(r"C:\ComfyUI")
WANGP_DIR = Path(r"E:\WanGP-main")


def detectar_providers() -> dict[str, Any]:
    """Detecta ComfyUI/WanGP instalados e modelos locais."""
    comfy_running = False
    try:
        r = httpx.get(f"{COMFY_URL}/system_stats", timeout=1.5)
        comfy_running = r.status_code == 200
    except Exception:
        comfy_running = False

    checkpoints = []
    ckpt_dir = COMFY_DIR / "ComfyUI" / "models" / "checkpoints"
    if ckpt_dir.exists():
        checkpoints = [p.name for p in sorted(ckpt_dir.glob("*.safetensors"))[:20]]

    wan_models = []
    wan_dir = WANGP_DIR / "models" / "wan"
    if wan_dir.exists():
        wan_models = [p.name for p in sorted(wan_dir.glob("*.safetensors"))]

    return {
        "comfyui": {
            "installed": COMFY_DIR.exists(),
            "running": comfy_running,
            "url": COMFY_URL,
            "checkpoints": checkpoints,
        },
        "wangp": {
            "installed": WANGP_DIR.exists(),
            "path": str(WANGP_DIR),
            "wan_models": wan_models,
            "ready": bool(wan_models),
        },
    }


def _workflow_txt2img(prompt: str, negative: str, checkpoint: str, seed: int, width: int, height: int) -> dict[str, Any]:
    """Workflow mínimo SD1.5 txt2img para ComfyUI API."""
    client_id = uuid.uuid4().hex[:12]
    return {
        "client_id": client_id,
        "prompt": {
            "3": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": 22, "cfg": 7.0, "sampler_name": "euler_ancestral",
                "scheduler": "normal", "denoise": 1.0,
                "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0],
            }},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "mythos_vf", "images": ["8", 0]}},
        },
    }


def gerar_imagem_comfyui(
    prompt: str,
    destino: Path,
    negative: str = "text, watermark, logo, blurry, low quality, deformed, ugly, bad anatomy",
    checkpoint: str = "",
    width: int = 768,
    height: int = 1344,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Gera uma imagem por cena via ComfyUI local. Retorna metadados ou erro."""
    info = detectar_providers()
    if not info["comfyui"]["running"]:
        return {"ok": False, "erro": "ComfyUI não está rodando (inicie em http://127.0.0.1:8188)"}
    ckpts = info["comfyui"]["checkpoints"]
    if not ckpts:
        return {"ok": False, "erro": "Nenhum checkpoint SD encontrado no ComfyUI"}
    ckpt = checkpoint if checkpoint in ckpts else ("DreamShaper_8_pruned.safetensors" if "DreamShaper_8_pruned.safetensors" in ckpts else ckpts[0])

    payload = _workflow_txt2img(prompt, negative, ckpt, seed=int(time.time() * 1000) % 2**31, width=width, height=height)
    try:
        resp = httpx.post(f"{COMFY_URL}/prompt", json=payload, timeout=30.0)
        resp.raise_for_status()
        prompt_id = resp.json().get("prompt_id")
        if not prompt_id:
            return {"ok": False, "erro": "ComfyUI não retornou prompt_id"}
    except Exception as exc:
        return {"ok": False, "erro": f"Falha ao enviar para ComfyUI: {exc}"}

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            h = httpx.get(f"{COMFY_URL}/history/{prompt_id}", timeout=10.0)
            if h.status_code == 200:
                data = h.json().get(prompt_id)
                if data and data.get("outputs"):
                    outputs = data["outputs"]
                    for node_out in outputs.values():
                        images = node_out.get("images") or []
                        if images:
                            img = images[0]
                            filename = img.get("filename")
                            subfolder = img.get("subfolder", "")
                            img_type = img.get("type", "output")
                            view = httpx.get(
                                f"{COMFY_URL}/view",
                                params={"filename": filename, "subfolder": subfolder, "type": img_type},
                                timeout=30.0,
                            )
                            view.raise_for_status()
                            destino.parent.mkdir(parents=True, exist_ok=True)
                            destino.write_bytes(view.content)
                            return {"ok": True, "arquivo": str(destino), "checkpoint": ckpt, "prompt_id": prompt_id}
        except Exception:
            pass
        time.sleep(1.5)
    return {"ok": False, "erro": "Timeout aguardando ComfyUI gerar imagem"}


def prompt_cinematografico(cena_narracao: str, tema: str, estilo: str = "cinematic") -> str:
    """Monta prompt visual cinematográfico a partir da narração da cena."""
    estilos = {
        "cinematic": "cinematic film still, dramatic lighting, ultra detailed, 35mm, shallow depth of field",
        "historia_antiga": "ancient historical scene, epic oil painting, dramatic atmosphere, detailed, museum quality",
        "animacao": "animated movie scene, pixar style, vibrant colors, expressive, high quality 3d render",
        "anime": "anime key visual, detailed background, dynamic composition, studio quality",
        "documentario": "documentary photography, realistic, natural lighting, high detail",
        "noir": "film noir, high contrast, moody shadows, vintage cinematic",
    }
    sufixo = estilos.get(estilo, estilos["cinematic"])
    base = cena_narracao.strip().rstrip(".")
    return f"{base}, about {tema}, {sufixo}, masterpiece, 8k"