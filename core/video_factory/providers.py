"""Providers locais de geração de imagem/vídeo (ComfyUI / WanGP)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

COMFY_URL = "http://127.0.0.1:8188"
COMFY_DIR = Path(r"C:\ComfyUI")
WANGP_DIR = Path(r"E:\WanGP-main")
WANGP_SETTINGS = WANGP_DIR / "settings" / "fun_inp_1.3B_settings.json"
WANGP_PYTHON = Path(r"C:\Users\tomga\AppData\Local\Programs\Python\Python311\pythonw.exe")
WANGP_SITE = WANGP_DIR / "env_venv" / "Lib" / "site-packages"
WANGP_MODEL_TYPE = "fun_inp_1.3B"


def runtime_wangp() -> dict[str, Any]:
    """Resolve o interpretador compatível com os pacotes CUDA do WanGP."""
    if not WANGP_PYTHON.exists() or not WANGP_SITE.exists():
        return {"ok": False, "erro": "Runtime Python 3.11 do WanGP ausente"}
    return {"ok": True, "python": str(WANGP_PYTHON), "site_packages": str(WANGP_SITE)}


def detectar_providers() -> dict[str, Any]:
    """Detecta ComfyUI/WanGP instalados, modelos e runtime local."""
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
    rt = runtime_wangp()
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
            "model_type": WANGP_MODEL_TYPE,
            "runtime": rt,
            "ready": bool(wan_models) and rt["ok"] and WANGP_SETTINGS.exists(),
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


ESTILOS_VISUAIS = {
    "cinematic": "cinematic film still, dramatic lighting, ultra detailed, 35mm, shallow depth of field",
    "historia_antiga": "ancient historical scene, epic oil painting, dramatic atmosphere, museum quality, golden light, detailed period clothing",
    "animacao": "animated movie scene, vibrant colors, expressive characters, high quality 3d render, storytelling frame",
    "anime": "anime key visual, detailed background, dynamic composition, studio quality",
    "documentario": "documentary photography, realistic, natural lighting, high detail, historical reenactment",
    "noir": "film noir, high contrast, moody shadows, vintage cinematic",
    "biblico": "biblical epic scene, ancient middle east, cinematic painting, divine light, dramatic clouds, reverent atmosphere",
}


def prompt_cinematografico(cena_narracao: str, tema: str, estilo: str = "cinematic") -> str:
    """Monta prompt visual cinematográfico a partir da narração da cena."""
    sufixo = ESTILOS_VISUAIS.get(estilo, ESTILOS_VISUAIS["cinematic"])
    base = cena_narracao.strip().rstrip(".")
    return f"{base}, about {tema}, {sufixo}, masterpiece, highly detailed, no text, no watermark"


def presets_visuais() -> list[dict[str, str]]:
    """Lista presets disponíveis para o painel."""
    labels = {
        "cinematic": "Cinemático",
        "historia_antiga": "História Antiga",
        "animacao": "Animação",
        "anime": "Anime",
        "documentario": "Documentário",
        "noir": "Noir",
        "biblico": "Bíblico/Épico",
    }
    return [{"id": k, "nome": labels.get(k, k), "prompt": v} for k, v in ESTILOS_VISUAIS.items()]


ESTILOS_MOTION = {
    "cinematic": "slow cinematic camera push-in, subtle atmospheric dust and light drift, smooth 24fps film motion",
    "historia_antiga": "gentle parallax over an ancient scene, flickering torchlight, drifting smoke, epic slow dolly",
    "animacao": "fluid character and environment animation, subtle secondary motion, expressive storytelling camera",
    "anime": "dynamic anime camera pan, gentle wind on hair and fabric, cinematic parallax",
    "documentario": "handheld documentary micro-motion, natural light shift, realistic depth parallax",
    "noir": "slow moody tracking shot, drifting rain and neon reflections, film grain",
    "biblico": "reverent slow camera glide, volumetric divine rays, drifting clouds and dust",
}


def prompt_animacao_cena(cena_narracao: str, tema: str, estilo: str = "cinematic") -> str:
    """Monta prompt de image-to-video para Wan 2.1 a partir da narração da cena."""
    visual = prompt_cinematografico(cena_narracao, tema, estilo)
    movimento = ESTILOS_MOTION.get(estilo, ESTILOS_MOTION["cinematic"])
    return f"{visual}. {movimento}, consistent character, stable background, no text, no watermark"


def gerar_clipe_wangp(
    prompt: str,
    image_start: Path,
    destino: Path,
    resolucao: str = "384x672",
    frames: int = 25,
    steps: int = 12,
    seed: int = -1,
    timeout_s: float = 1200.0,
) -> dict[str, Any]:
    """Anima uma imagem por cena com Wan 2.1 1.3B via CLI headless do WanGP.

    Usa o modelo local `fun_inp_1.3B` (image-to-video), já baixado no PC, sem
    baixar nada da internet e sem chaves pagas. Retorna metadados ou erro.
    """
    rt = runtime_wangp()
    prov = detectar_providers()
    if not prov["wangp"]["ready"]:
        return {"ok": False, "erro": "WanGP/Wan 2.1 1.3B não disponível localmente"}
    if not image_start.exists():
        return {"ok": False, "erro": f"Imagem inicial ausente: {image_start}"}
    if not WANGP_SETTINGS.exists():
        return {"ok": False, "erro": f"Settings base ausente: {WANGP_SETTINGS}"}

    out_dir = destino.parent / "wangp"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads(WANGP_SETTINGS.read_text(encoding="utf-8"))
    settings.update({
        "model_type": WANGP_MODEL_TYPE,
        "prompt": prompt[:1200],
        "negative_prompt": "text, watermark, logo, blurry, low quality, distorted, deformed, flicker, jitter",
        "resolution": resolucao,
        "video_length": max(9, int(frames)),
        "num_inference_steps": max(4, int(steps)),
        "seed": int(seed),
        "image_start": str(image_start.resolve()),
        "output_filename": "",
    })
    settings_path = out_dir / f"settings-{uuid.uuid4().hex[:8]}.json"
    settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(WANGP_SITE)
    env["GRADIO_ANALYTICS_ENABLED"] = "False"
    inicio = time.time()
    comando = [
        rt["python"], "wgp.py", "--offline", "--output-dir", str(out_dir),
        "--process", str(settings_path),
    ]
    log_path = out_dir / f"wgp-{settings_path.stem}.log"
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.run(
                comando, cwd=str(WANGP_DIR), env=env,
                stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s,
            )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("WanGP timeout/erro: %s", exc)
        return {"ok": False, "erro": f"WanGP falhou: {exc}", "log": str(log_path)}

    candidatos = [
        p for p in out_dir.glob("*.mp4")
        if p.stat().st_mtime >= inicio - 2 and p.stat().st_size > 1024
    ]
    if proc.returncode != 0 or not candidatos:
        return {"ok": False, "erro": f"WanGP não produziu vídeo (exit={proc.returncode})", "log": str(log_path)}
    mais_recente = max(candidatos, key=lambda p: p.stat().st_mtime)
    shutil.copyfile(mais_recente, destino)
    return {
        "ok": True,
        "arquivo": str(destino),
        "modelo": WANGP_MODEL_TYPE,
        "resolucao": resolucao,
        "frames": frames,
        "steps": steps,
        "segundos": round(time.time() - inicio, 1),
        "log": str(log_path),
    }