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


def _workflow_txt2img(
    prompt: str, negative: str, checkpoint: str, seed: int, width: int, height: int, steps: int = 18
) -> dict[str, Any]:
    """Workflow mínimo SD1.5 txt2img para ComfyUI API."""
    client_id = uuid.uuid4().hex[:12]
    return {
        "client_id": client_id,
        "prompt": {
            "3": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": steps, "cfg": 7.0, "sampler_name": "euler_ancestral",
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
    negative: str = (
        "text, letters, subtitles, watermark, logo, blurry, low quality, deformed, ugly, "
        "bad anatomy, flat slide, powerpoint, infographic, chart, interface, UI"
    ),
    checkpoint: str = "",
    width: int = 512,
    height: int = 896,
    steps: int = 18,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Gera uma imagem por cena via ComfyUI local. Retorna metadados ou erro."""
    info = detectar_providers()
    if not info["comfyui"]["running"]:
        return {"ok": False, "erro": "ComfyUI não está rodando (inicie em http://127.0.0.1:8188)"}
    ckpts = info["comfyui"]["checkpoints"]
    if not ckpts:
        return {"ok": False, "erro": "Nenhum checkpoint SD encontrado no ComfyUI"}
    ckpt = checkpoint if checkpoint in ckpts else ("DreamShaper_8_pruned.safetensors" if "DreamShaper_8_pruned.safetensors" in ckpts else ckpts[0])

    payload = _workflow_txt2img(
        prompt, negative, ckpt, seed=int(time.time() * 1000) % 2**31,
        width=width, height=height, steps=steps,
    )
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
    "3d_ultra": (
        "3D ultra realistic, cinematic render, Unreal Engine 5, photorealistic textures, "
        "dramatic lighting, volumetric fog, dust particles, epic scale, 8K, ray tracing, "
        "shallow depth of field, intricate environmental detail"
    ),
    "cinematic_epico": (
        "epic cinematic film still, anamorphic lens, dramatic chiaroscuro lighting, "
        "volumetric god rays, floating dust particles, photorealistic textures, "
        "epic scale, 35mm film grain, 8K, masterpiece composition"
    ),
    "quadrinho": (
        "graphic novel illustration, premium comic book art, bold ink linework, "
        "detailed cross-hatching, dramatic panel composition, cel shading with rich painterly color, "
        "expressive character design, high detail"
    ),
    "animacao_3d": (
        "stylized 3D animated feature film, expressive characters, rich materials, "
        "cinematic lighting, vibrant color grading, detailed environments, 8K render"
    ),
    "historia_antiga": (
        "ancient historical scene, photorealistic 3D cinematic render, torchlight and golden sunbeams, "
        "period-accurate clothing and architecture, weathered stone, dust particles, "
        "volumetric smoke, epic scale, dramatic lighting, 8K"
    ),
    "biblico": (
        "biblical epic cinematic render, ancient middle east, volumetric divine rays, "
        "dramatic clouds, reverent atmosphere, photorealistic textures, epic scale, 8K"
    ),
    "anime": (
        "anime key visual, detailed painted background, dynamic composition, "
        "dramatic lighting, studio quality, crisp linework, 8K"
    ),
    "documentario": (
        "cinematic documentary reenactment, realistic photography, natural lighting, "
        "authentic period detail, shallow depth of field, high detail"
    ),
    "noir": (
        "film noir, high contrast chiaroscuro, moody shadows, rain-slicked surfaces, "
        "vintage cinematic grain, dramatic volumetric light"
    ),
    "cinematic": (
        "cinematic film still, dramatic lighting, ultra detailed, 35mm, shallow depth of field, "
        "photorealistic textures, volumetric fog, epic scale, 8K"
    ),
    "animacao": (
        "stylized 3D animated feature film, expressive characters, rich materials, "
        "cinematic lighting, vibrant color grading, detailed environments, 8K render"
    ),
}

NOME_PRESETS = {
    "3d_ultra": "3D Ultra Realista (UE5)",
    "cinematic_epico": "Cinemático Épico",
    "quadrinho": "Quadrinho / Graphic Novel",
    "animacao_3d": "Animação 3D",
    "historia_antiga": "História Antiga",
    "biblico": "Bíblico / Épico",
    "anime": "Anime",
    "documentario": "Documentário",
    "noir": "Noir",
    "cinematic": "Cinemático",
    "animacao": "Animação 3D (compatível)",
}

CAMERAS = {
    "whip pan zoom": "dynamic whip pan followed by rapid zoom-in",
    "extreme close-up": "extreme close-up shot, shallow depth of field",
    "drone fpv dive": "drone FPV dive shot, sweeping aerial perspective",
    "drone": "cinematic aerial drone shot",
    "close-up": "close-up shot, shallow depth of field",
    "wide shot": "wide establishing shot, epic scale",
    "slow push": "slow cinematic push-in",
    "tracking": "smooth tracking shot",
    "overhead": "overhead top-down shot",
    "low angle": "heroic low-angle shot",
}

STOPWORDS_PT = frozenset(
    "de da do das dos e em para com por sobre entre sem um uma uns umas o a os as "
    "que se ao nos nas no na foi eram são estava tinham tinha seu sua seus suas "
    "mais como quando depois antes finalmente primeiro então enquanto durante "
    "mundo já até muito todos toda todo não sim mas ou esse essa esses essas".split()
)


def _extrair_camera(direcao: str) -> str:
    """Mapeia indicações de câmera em português/inglês para termos de prompt."""
    baixo = direcao.lower()
    encontradas = [desc for chave, desc in CAMERAS.items() if chave in baixo]
    return ", ".join(encontradas[:2])


def prompt_cinematografico(
    cena_narracao: str,
    tema: str,
    estilo: str = "3d_ultra",
    direcao_visual: str = "",
) -> str:
    """Monta prompt visual detalhado e rico para ComfyUI/Wan 2.1 em inglês.

    Prioriza direção visual explícita (ex.: "Persian empire map India Egypt, whip pan zoom"),
    complementa com câmera, estilo e tokens de qualidade. Evita texto na imagem.
    """
    sufixo = ESTILOS_VISUAIS.get(estilo, ESTILOS_VISUAIS["3d_ultra"])
    direcao = (direcao_visual or "").strip()
    if direcao.lower().startswith("motion design"):
        direcao = ""
    camera = _extrair_camera(direcao)
    if direcao:
        sujeito = direcao.rstrip(". ")
        if len(cena_narracao.strip()) > 0 and not any(p in direcao.lower() for p in ("map", "throne", "king", "battle")):
            chaves = [w for w in cena_narracao.lower().replace(",", " ").replace(".", " ").split()
                      if len(w) > 3 and w not in STOPWORDS_PT][:6]
            if chaves:
                sujeito += f", depicting {' '.join(chaves)}"
    else:
        chaves = [
            w for w in (cena_narracao or tema).lower().replace(",", " ").replace(".", " ").replace('"', " ").split()
            if len(w) > 3 and w not in STOPWORDS_PT
        ][:12]
        sujeito = f"cinematic scene about {tema}, {' '.join(chaves)}"
    partes = [sujeito, sufixo]
    if camera and camera.lower() not in sujeito.lower():
        partes.append(camera)
    partes.append("sharp focus, rich contrast, highly detailed, no text, no subtitles, no watermark")
    return ", ".join(partes)


def presets_visuais() -> list[dict[str, str]]:
    """Lista presets disponíveis para o painel."""
    return [
        {"id": k, "nome": NOME_PRESETS.get(k, k), "prompt": v}
        for k, v in ESTILOS_VISUAIS.items()
    ]


ESTILOS_MOTION = {
    "3d_ultra": "slow cinematic camera push-in, volumetric fog drifting, dust particles floating, subtle cloth and light motion",
    "cinematic_epico": "epic slow dolly-in, drifting dust motes, dramatic god rays shifting, subtle camera breathe",
    "quadrinho": "subtle graphic-novel panel parallax, gentle ink-line shimmer, drifting atmosphere, dynamic camera drift",
    "animacao_3d": "fluid character and environment animation, secondary motion, expressive cinematic camera push",
    "animacao": "fluid character and environment animation, subtle secondary motion, expressive storytelling camera",
    "historia_antiga": "gentle parallax over an ancient scene, flickering torchlight, drifting smoke, epic slow dolly",
    "anime": "dynamic anime camera pan, gentle wind on hair and fabric, cinematic parallax",
    "documentario": "handheld documentary micro-motion, natural light shift, realistic depth parallax",
    "noir": "slow moody tracking shot, drifting rain and neon reflections, film grain",
    "biblico": "reverent slow camera glide, volumetric divine rays, drifting clouds and dust",
    "cinematic": "slow cinematic camera push-in, subtle atmospheric dust and light drift, smooth 24fps film motion",
}


def prompt_animacao_cena(
    cena_narracao: str,
    tema: str,
    estilo: str = "3d_ultra",
    direcao_visual: str = "",
) -> str:
    """Monta prompt de image-to-video (Wan 2.1) com direção de câmera e movimento."""
    visual = prompt_cinematografico(cena_narracao, tema, estilo, direcao_visual)
    movimento = ESTILOS_MOTION.get(estilo, ESTILOS_MOTION["3d_ultra"])
    camera = _extrair_camera(direcao_visual)
    extra = f", camera: {camera}" if camera else ""
    return f"{visual}. {movimento}{extra}, consistent subject, stable architecture, no text, no watermark"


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