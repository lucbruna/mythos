"""
╔══════════════════════════════════════════════════════════════╗
║          IMAGE GENERATOR - DALL-E / Stability / Local       ║
╚══════════════════════════════════════════════════════════════╝

Multi-backend image generation engine with auto-fallback:
- OpenAI DALL-E 3
- Stability AI (SD3.5 / Core / XL)
- Local Stable Diffusion (via diffusers)
- Prompt enhancement via LLM
- Image variation & image-to-image pipelines
"""

import os
import io
import re
import json
import time
import base64
import hashlib
import asyncio
import threading
import tempfile
import logging
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

from core import config

logger = logging.getLogger(__name__)

# ─── Conditional Imports ──────────────────────────────────────

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    logger.debug("requests not available (optional)")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    logger.debug("Pillow not available (optional)")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    logger.debug("python-dotenv not available (optional)")

DIFFUSERS_AVAILABLE = False
try:
    import torch
    from diffusers import (
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
        DiffusionPipeline,
    )
    DIFFUSERS_AVAILABLE = True
except ImportError:
    logger.debug("diffusers + torch not available (optional)")

# ─── Directories ──────────────────────────────────────────────

IMAGES_DIR = os.path.join(config.OUTPUT_DIR, "images")
CACHE_DIR = os.path.join(config.DATA_DIR, "image_cache")
VARIATIONS_DIR = os.path.join(IMAGES_DIR, "variations")

for d in [IMAGES_DIR, CACHE_DIR, VARIATIONS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Constants ────────────────────────────────────────────────

SUPPORTED_OUTPUT_FORMATS = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_FORMAT = "png"
DEFAULT_SIZE = "1024x1024"
MAX_CACHE_AGE = 86400 * 7  # 7 days

IMAGE_SIZES = {
    "square_small": "512x512",
    "square": "1024x1024",
    "square_large": "1792x1792",
    "landscape": "1792x1024",
    "portrait": "1024x1792",
    "wide": "1920x1080",
    "tall": "1080x1920",
}

QUALITY_MAP = {"standard": "standard", "hd": "hd"}

STYLES = {
    "vivid": "vivid",
    "natural": "natural",
    "cinematic": "cinematic",
    "anime": "anime",
    "photographic": "photographic",
    "digital_art": "digital-art",
    "fantasy": "fantasy-art",
    "neon": "neon-punk",
    "isometric": "isometric",
    "low_poly": "low-poly",
    "line_art": "line-art",
    "3d_render": "3d-model",
}

# ─── Environment / API Keys ──────────────────────────────────

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
STABILITY_API_KEY = os.environ.get("STABILITY_API_KEY", "")
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN", "")

_LOCAL_MODEL_CACHE: Dict[str, Any] = {}
_local_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════
# BACKEND CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════

BACKENDS = {
    "openai": {
        "name": "DALL-E 3",
        "env_key": "OPENAI_API_KEY",
        "api_url": "https://api.openai.com/v1/images/generations",
        "default_model": "dall-e-3",
        "supports_variations": False,
        "supports_img2img": False,
        "supports_quality": True,
        "supports_style": True,
        "sizes": ["1024x1024", "1792x1024", "1024x1792"],
        "quality": ["standard", "hd"],
        "cost_per_image": 0.040,
        "priority": 10,
    },
    "stability": {
        "name": "Stability AI",
        "env_key": "STABILITY_API_KEY",
        "api_url": "https://api.stability.ai/v2beta/stable-image/generate/sd3",
        "default_model": "sd3.5-large",
        "supports_variations": True,
        "supports_img2img": True,
        "supports_quality": False,
        "supports_style": False,
        "sizes": ["1024x1024", "1152x896", "1216x832", "1344x768", "1536x640",
                   "640x1536", "768x1344", "832x1216", "896x1152"],
        "cost_per_image": 0.035,
        "priority": 8,
    },
    "local": {
        "name": "Local Stable Diffusion (diffusers)",
        "env_key": "",
        "api_url": "",
        "default_model": "runwayml/stable-diffusion-v1-5",
        "supports_variations": True,
        "supports_img2img": True,
        "supports_quality": False,
        "supports_style": False,
        "sizes": ["512x512", "768x768", "1024x1024"],
        "cost_per_image": 0.0,
        "priority": 1,
    },
}


# ═══════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════

@dataclass
class ImageResult:
    success: bool
    output_path: Optional[str] = None
    url: Optional[str] = None
    prompt: str = ""
    enhanced_prompt: str = ""
    backend: str = ""
    size: str = ""
    format: str = ""
    duration: float = 0.0
    cached: bool = False
    error: str = ""
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════
# UTILITY HELPERS
# ═══════════════════════════════════════════════════════════════

def _generate_cache_key(prompt: str, size: str, backend: str, style: Optional[str] = None) -> str:
    raw = f"{prompt}:{size}:{backend}:{style or 'none'}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _parse_size(size: str) -> Tuple[int, int]:
    parts = size.lower().split("x")
    if len(parts) == 2:
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            logger.warning("except ValueError suppressed", exc_info=True)
    return 1024, 1024


def _get_output_filename(prompt: str, backend: str, ext: str = DEFAULT_FORMAT) -> str:
    safe = re.sub(r"[^\w\s-]", "", prompt)[:60].strip().replace(" ", "_").lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{backend}_{safe}_{ts}.{ext}"


def _image_to_bytes(image: Any, fmt: str = "PNG") -> Optional[bytes]:
    if PIL_AVAILABLE and isinstance(image, Image.Image):
        buf = io.BytesIO()
        image.save(buf, format=fmt)
        return buf.getvalue()
    return None


def _bytes_to_image(data: bytes) -> Optional[Any]:
    if PIL_AVAILABLE:
        try:
            return Image.open(io.BytesIO(data))
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
    return None


def _validate_image_size(size: str, backend: str) -> str:
    sizes = BACKENDS.get(backend, {}).get("sizes", [])
    if size in sizes:
        return size
    return "1024x1024" if "1024x1024" in sizes else (sizes[0] if sizes else "1024x1024")


# ═══════════════════════════════════════════════════════════════
# CACHE MANAGER
# ═══════════════════════════════════════════════════════════════

class ImageCache:
    def __init__(self, cache_dir: str = CACHE_DIR, max_age: int = MAX_CACHE_AGE):
        self.cache_dir = cache_dir
        self.max_age = max_age
        os.makedirs(cache_dir, exist_ok=True)
        self._index_path = os.path.join(cache_dir, "_index.json")
        self._index: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._load_index()
        self._cleanup_old()

    def _load_index(self):
        if os.path.exists(self._index_path):
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    self._index = json.load(f)
            except Exception:
                self._index = {}

    def _save_index(self):
        try:
            with open(self._index_path, "w", encoding="utf-8") as f:
                json.dump(self._index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save image cache index: {e}")

    def _cleanup_old(self):
        now = time.time()
        expired = [k for k, v in self._index.items() if now - v.get("created", 0) > self.max_age]
        for key in expired:
            entry = self._index.pop(key, {})
            path = entry.get("path", "")
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        if expired:
            self._save_index()

    def get(self, key: str) -> Optional[ImageResult]:
        with self._lock:
            entry = self._index.get(key)
            if not entry:
                return None
            path = entry.get("path", "")
            if not path or not os.path.exists(path):
                self._index.pop(key, None)
                self._save_index()
                return None
            return ImageResult(
                success=True,
                output_path=path,
                prompt=entry.get("prompt", ""),
                enhanced_prompt=entry.get("enhanced_prompt", ""),
                backend=entry.get("backend", ""),
                size=entry.get("size", ""),
                format=entry.get("format", ""),
                cached=True,
            )

    def set(self, key: str, result: ImageResult):
        with self._lock:
            path = result.output_path or ""
            self._index[key] = {
                "path": path,
                "prompt": result.prompt,
                "enhanced_prompt": result.enhanced_prompt,
                "backend": result.backend,
                "size": result.size,
                "format": result.format,
                "created": time.time(),
            }
            self._save_index()

    def invalidate(self, key: str):
        with self._lock:
            entry = self._index.pop(key, None)
            if entry and entry.get("path") and os.path.exists(entry["path"]):
                try:
                    os.remove(entry["path"])
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
            self._save_index()

    def clear(self):
        with self._lock:
            for entry in self._index.values():
                path = entry.get("path", "")
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
            self._index.clear()
            self._save_index()

    def stats(self) -> dict:
        with self._lock:
            total = len(self._index)
            size_bytes = 0
            for entry in self._index.values():
                p = entry.get("path", "")
                if p and os.path.exists(p):
                    try:
                        size_bytes += os.path.getsize(p)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
            return {"total_entries": total, "size_bytes": size_bytes, "size_mb": round(size_bytes / 1048576, 2)}


image_cache = ImageCache()


# ═══════════════════════════════════════════════════════════════
# PROMPT ENHANCER (LLM-POWERED)
# ═══════════════════════════════════════════════════════════════

PROMPT_ENHANCER_SYSTEM = """You are an expert prompt engineer for AI image generation.
Your role is to rewrite user prompts to produce better, more detailed, and more visually striking images.

Rules:
1. Keep the core subject and intent of the original prompt
2. Add visual details: lighting, composition, mood, color palette, texture, atmosphere
3. Use descriptive but concise language (max 300 characters)
4. Include technical photography terms when appropriate (e.g., "cinematic lighting", "shallow depth of field", "golden hour")
5. Specify art style or medium if not already present (e.g., "digital painting", "photorealistic", "oil painting")
6. NEVER include text generation instructions or text to render in the image
7. NEVER add NSFW or harmful content
8. Return ONLY the enhanced prompt, nothing else."""


class PromptEnhancer:
    def __init__(self, llm_router=None):
        self._router = llm_router
        self._enabled = bool(llm_router)

    def enhance(self, prompt: str, style: Optional[str] = None) -> str:
        if not self._enabled or not prompt.strip():
            return prompt.strip()

        style_hint = f" in {style} style" if style and style in STYLES else ""
        messages = [
            {"role": "system", "content": PROMPT_ENHANCER_SYSTEM},
            {"role": "user", "content": f"Enhance this prompt for AI image generation{style_hint}: {prompt}"},
        ]

        try:
            result = self._router.chat(messages, task_type="creative", max_tokens=300, temperature=0.7)
            enhanced = result.strip().strip('"').strip("'")
            if enhanced:
                logger.info(f"Enhanced prompt: {prompt[:50]}... -> {enhanced[:80]}...")
                return enhanced
        except Exception as e:
            logger.warning(f"Prompt enhancement failed: {e}")

        return prompt.strip()


# ═══════════════════════════════════════════════════════════════
# IMAGE GENERATOR (SINGLETON)
# ═══════════════════════════════════════════════════════════════

class ImageGenerator:
    """Multi-backend image generation engine with auto-fallback."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, llm_router=None, progress_callback: Optional[Callable] = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self._router = llm_router
        self._progress_callback = progress_callback
        self._executor = None
        self._available_backends: Dict[str, bool] = {}
        self._sessions: Dict[str, Any] = {}
        self._local_pipeline = None
        self._local_pipeline_lock = threading.Lock()
        self._enhancer = PromptEnhancer(llm_router) if llm_router else PromptEnhancer()
        self._check_backends()

    def _progress(self, msg: str, pct: int = 0):
        if self._progress_callback:
            try:
                self._progress_callback(msg, pct)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _check_backends(self):
        self._available_backends = {"local": DIFFUSERS_AVAILABLE}

        if OPENAI_API_KEY:
            self._available_backends["openai"] = True
        else:
            self._available_backends["openai"] = False

        stability_key = os.environ.get("STABILITY_API_KEY", "")
        if stability_key:
            self._available_backends["stability"] = True
        else:
            self._available_backends["stability"] = False

        logger.info(f"Image backends available: {[k for k, v in self._available_backends.items() if v]}")

    def get_available_backends(self) -> Dict[str, bool]:
        return dict(self._available_backends)

    def get_backend_config(self, backend: str) -> Optional[dict]:
        return BACKENDS.get(backend)

    # ─── PROMPT ENHANCEMENT ─────────────────────────────────

    def enhance_prompt(self, prompt: str, style: Optional[str] = None) -> str:
        return self._enhancer.enhance(prompt, style)

    # ─── GENERATE ───────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        size: str = DEFAULT_SIZE,
        style: Optional[str] = None,
        backend: str = "auto",
        quality: str = "standard",
        n: int = 1,
        enhance: bool = True,
        use_cache: bool = True,
        output_dir: Optional[str] = None,
    ) -> ImageResult:
        start = time.time()

        if not prompt or not prompt.strip():
            return ImageResult(success=False, error="Prompt cannot be empty")

        size = _validate_image_size(size, backend if backend != "auto" else "openai")

        # Prompt enhancement
        enhanced = self.enhance_prompt(prompt, style) if enhance else prompt.strip()

        # Check cache
        cache_key = _generate_cache_key(enhanced, size, backend, style)
        if use_cache:
            cached = image_cache.get(cache_key)
            if cached:
                cached.duration = time.time() - start
                return cached

        # Determine backend order
        backends = self._resolve_backend_order(backend)

        last_error = ""
        for bk in backends:
            result = self._try_generate(bk, enhanced, size, style, quality, n, output_dir)
            if result.success:
                result.prompt = prompt
                result.enhanced_prompt = enhanced
                result.duration = time.time() - start
                if use_cache and result.output_path:
                    image_cache.set(cache_key, result)
                return result
            last_error = result.error

        return ImageResult(
            success=False,
            prompt=prompt,
            enhanced_prompt=enhanced,
            error=f"All backends failed. Last error: {last_error}",
            duration=time.time() - start,
        )

    async def generate_async(
        self,
        prompt: str,
        size: str = DEFAULT_SIZE,
        style: Optional[str] = None,
        backend: str = "auto",
        quality: str = "standard",
        n: int = 1,
        enhance: bool = True,
        use_cache: bool = True,
        output_dir: Optional[str] = None,
    ) -> ImageResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self.generate,
            prompt, size, style, backend, quality, n, enhance, use_cache, output_dir,
        )

    def _resolve_backend_order(self, preferred: str) -> List[str]:
        priority = []
        if preferred and preferred != "auto":
            if self._available_backends.get(preferred, False):
                priority.append(preferred)
            else:
                logger.warning(f"Preferred backend '{preferred}' not available, using fallback")

        order = ["openai", "stability", "local"]
        for bk in order:
            if bk not in priority and self._available_backends.get(bk, False):
                priority.append(bk)

        return priority

    def _try_generate(
        self,
        backend: str,
        prompt: str,
        size: str,
        style: Optional[str] = None,
        quality: str = "standard",
        n: int = 1,
        output_dir: Optional[str] = None,
    ) -> ImageResult:
        try:
            self._progress(f"Generating via {BACKENDS[backend]['name']}...", 10)

            if backend == "openai":
                return self._generate_openai(prompt, size, style, quality, n, output_dir)
            elif backend == "stability":
                return self._generate_stability(prompt, size, output_dir)
            elif backend == "local":
                return self._generate_local(prompt, size, output_dir)
            else:
                return ImageResult(success=False, error=f"Unknown backend: {backend}")
        except Exception as e:
            logger.error(f"Backend {backend} failed: {e}", exc_info=True)
            return ImageResult(success=False, error=str(e))

    # ─── OPENAI DALL-E 3 ───────────────────────────────────

    def _generate_openai(
        self,
        prompt: str,
        size: str,
        style: Optional[str],
        quality: str,
        n: int,
        output_dir: Optional[str],
    ) -> ImageResult:
        if not REQUESTS_AVAILABLE:
            return ImageResult(success=False, error="requests library not available")

        url = BACKENDS["openai"]["api_url"]
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": "dall-e-3",
            "prompt": prompt,
            "n": n,
            "size": size,
            "quality": quality if quality in ("hd", "standard") else "standard",
        }
        if style and style in STYLES:
            payload["style"] = STYLES[style]

        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code != 200:
            err_msg = resp.json().get("error", {}).get("message", resp.text)
            return ImageResult(success=False, error=f"DALL-E API error: {err_msg}")

        data = resp.json()
        image_url = data["data"][0]["url"]

        self._progress("Downloading from DALL-E...", 60)
        img_resp = requests.get(image_url, timeout=30)
        if img_resp.status_code != 200:
            return ImageResult(success=False, error="Failed to download generated image")

        content_type = img_resp.headers.get("content-type", "image/png")
        ext = ".png"
        if "jpeg" in content_type or "jpg" in content_type:
            ext = ".jpg"
        elif "webp" in content_type:
            ext = ".webp"

        output_path = self._save_image_bytes(
            img_resp.content, prompt, backend="openai", ext=ext, output_dir=output_dir
        )

        revised = data["data"][0].get("revised_prompt", prompt)

        return ImageResult(
            success=True,
            output_path=output_path,
            url=image_url,
            prompt=prompt,
            enhanced_prompt=revised,
            backend="openai",
            size=size,
            format=ext.lstrip("."),
        )

    # ─── STABILITY AI ──────────────────────────────────────

    def _generate_stability(
        self,
        prompt: str,
        size: str,
        output_dir: Optional[str],
    ) -> ImageResult:
        if not REQUESTS_AVAILABLE:
            return ImageResult(success=False, error="requests library not available")

        api_key = os.environ.get("STABILITY_API_KEY", "")
        if not api_key:
            return ImageResult(success=False, error="STABILITY_API_KEY not configured")

        width, height = _parse_size(size)

        # Try SD3.5 first, fall back to SD3
        for model_ep in ["sd3.5-large", "sd3-large"]:
            url = f"https://api.stability.ai/v2beta/stable-image/generate/sd3"
            payload = {
                "prompt": prompt,
                "output_format": "png",
                "width": width,
                "height": height,
                "model": model_ep,
            }
            if HF_TOKEN:
                payload["accept"] = "application/json"

            headers = {
                "authorization": f"Bearer {api_key}",
                "accept": "application/json",
            }

            resp = requests.post(url, headers=headers, data=payload, timeout=90)
            if resp.status_code == 200:
                break
        else:
            return ImageResult(success=False, error=f"Stability AI API error: {resp.status_code} {resp.text[:200]}")

        self._progress("Processing Stability AI result...", 60)
        data = resp.json()
        b64 = data.get("image")
        if not b64:
            return ImageResult(success=False, error="No image data in Stability response")

        try:
            img_bytes = base64.b64decode(b64)
        except Exception as e:
            return ImageResult(success=False, error=f"Failed to decode image: {e}")

        output_path = self._save_image_bytes(
            img_bytes, prompt, backend="stability", output_dir=output_dir
        )

        return ImageResult(
            success=True,
            output_path=output_path,
            prompt=prompt,
            enhanced_prompt=prompt,
            backend="stability",
            size=size,
            format="png",
        )

    # ─── LOCAL DIFFUSERS ───────────────────────────────────

    def _load_local_pipeline(self, model_id: Optional[str] = None):
        if not DIFFUSERS_AVAILABLE:
            return None

        with self._local_pipeline_lock:
            model_id = model_id or BACKENDS["local"]["default_model"]

            if model_id in _LOCAL_MODEL_CACHE:
                return _LOCAL_MODEL_CACHE[model_id]

            if self._local_pipeline is not None:
                return self._local_pipeline

            try:
                self._progress(f"Loading local model {model_id}...", 5)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32

                pipe = StableDiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    safety_checker=None,
                    use_safetensors=True,
                )
                pipe = pipe.to(device)

                if device == "cuda":
                    pipe.enable_attention_slicing()

                _LOCAL_MODEL_CACHE[model_id] = pipe
                self._local_pipeline = pipe
                logger.info(f"Loaded local model: {model_id} on {device}")
                return pipe
            except Exception as e:
                logger.error(f"Failed to load local model: {e}", exc_info=True)
                return None

    def _generate_local(
        self,
        prompt: str,
        size: str,
        output_dir: Optional[str],
    ) -> ImageResult:
        if not DIFFUSERS_AVAILABLE:
            return ImageResult(success=False, error="diffusers library not available")
        if not PIL_AVAILABLE:
            return ImageResult(success=False, error="PIL not available")

        pipe = self._load_local_pipeline()
        if pipe is None:
            return ImageResult(success=False, error="Failed to load local model")

        width, height = _parse_size(size)
        width = min(width, 1024)
        height = min(height, 1024)
        width = (width // 8) * 8
        height = (height // 8) * 8

        try:
            self._progress("Running local inference...", 30)
            device = "cuda" if torch.cuda.is_available() else "cpu"

            generator = torch.Generator(device=device)
            generator.manual_seed(int(time.time()))

            result = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=25,
                guidance_scale=7.5,
                generator=generator,
            )

            image = result.images[0]
            ext = ".png"
            output_path = self._save_image_bytes(
                _image_to_bytes(image, "PNG"), prompt, backend="local", ext=ext, output_dir=output_dir
            )

            return ImageResult(
                success=True,
                output_path=output_path,
                prompt=prompt,
                enhanced_prompt=prompt,
                backend="local",
                size=f"{width}x{height}",
                format="png",
            )
        except Exception as e:
            logger.error(f"Local inference failed: {e}", exc_info=True)
            return ImageResult(success=False, error=f"Local inference failed: {e}")

    # ─── VARIATIONS ────────────────────────────────────────

    def generate_variation(
        self,
        image_path: str,
        prompt: Optional[str] = None,
        strength: float = 0.75,
        backend: str = "auto",
        n: int = 1,
        output_dir: Optional[str] = None,
    ) -> ImageResult:
        start = time.time()

        if not os.path.exists(image_path):
            return ImageResult(success=False, error=f"Image not found: {image_path}")

        if backend == "auto" or backend == "openai":
            return self._variation_openai(image_path, prompt, n, output_dir, start)

        if backend == "stability":
            return self._variation_stability(image_path, prompt, strength, output_dir, start)

        if backend == "local":
            return self._variation_local(image_path, prompt, strength, output_dir, start)

        return ImageResult(success=False, error=f"Backend {backend} does not support variations")

    def _variation_openai(
        self,
        image_path: str,
        prompt: Optional[str],
        n: int,
        output_dir: Optional[str],
        start: float,
    ) -> ImageResult:
        if not REQUESTS_AVAILABLE:
            return ImageResult(success=False, error="requests library not available")
        if not OPENAI_API_KEY:
            return ImageResult(success=False, error="OPENAI_API_KEY not configured")

        url = "https://api.openai.com/v1/images/variations"
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}

        with open(image_path, "rb") as f:
            files = {"image": f}
            data = {"n": n, "size": "1024x1024"}
            if prompt:
                data["prompt"] = prompt

            resp = requests.post(url, headers=headers, files=files, data=data, timeout=60)

        if resp.status_code != 200:
            return ImageResult(
                success=False,
                error=f"DALL-E variation error: {resp.json().get('error', {}).get('message', resp.text)}",
            )

        data = resp.json()
        image_url = data["data"][0]["url"]
        img_resp = requests.get(image_url, timeout=30)
        if img_resp.status_code != 200:
            return ImageResult(success=False, error="Failed to download variation")

        output_path = self._save_image_bytes(
            img_resp.content, "variation", backend="openai", ext=".png", output_dir=output_dir,
        )

        return ImageResult(
            success=True,
            output_path=output_path,
            url=image_url,
            prompt=prompt or "",
            enhanced_prompt=prompt or "",
            backend="openai",
            size="1024x1024",
            format="png",
            duration=time.time() - start,
        )

    def _variation_stability(
        self,
        image_path: str,
        prompt: Optional[str],
        strength: float,
        output_dir: Optional[str],
        start: float,
    ) -> ImageResult:
        if not REQUESTS_AVAILABLE:
            return ImageResult(success=False, error="requests library not available")

        api_key = os.environ.get("STABILITY_API_KEY", "")
        if not api_key:
            return ImageResult(success=False, error="STABILITY_API_KEY not configured")

        url = "https://api.stability.ai/v2beta/stable-image/edit/search-and-replace"
        headers = {"authorization": f"Bearer {api_key}", "accept": "application/json"}

        with open(image_path, "rb") as f:
            files = {"image": f}
            data = {"prompt": prompt or "same style and composition", "output_format": "png"}
            resp = requests.post(url, headers=headers, files=files, data=data, timeout=90)

        if resp.status_code != 200:
            return ImageResult(
                success=False,
                error=f"Stability variation error: {resp.status_code} {resp.text[:200]}",
            )

        result_data = resp.json()
        b64 = result_data.get("image")
        if not b64:
            return ImageResult(success=False, error="No image data in response")

        img_bytes = base64.b64decode(b64)
        output_path = self._save_image_bytes(
            img_bytes, "variation", backend="stability", output_dir=output_dir,
        )

        return ImageResult(
            success=True,
            output_path=output_path,
            prompt=prompt or "",
            enhanced_prompt=prompt or "",
            backend="stability",
            format="png",
            duration=time.time() - start,
        )

    def _variation_local(
        self,
        image_path: str,
        prompt: Optional[str],
        strength: float,
        output_dir: Optional[str],
        start: float,
    ) -> ImageResult:
        if not DIFFUSERS_AVAILABLE:
            return ImageResult(success=False, error="diffusers library not available")
        if not PIL_AVAILABLE:
            return ImageResult(success=False, error="PIL not available")

        init_image = Image.open(image_path).convert("RGB")
        init_image = init_image.resize((512, 512))

        pipe = self._load_local_pipeline()
        if pipe is None:
            return ImageResult(success=False, error="Failed to load local model")

        try:
            pipe_img2img = StableDiffusionImg2ImgPipeline(**pipe.components)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipe_img2img = pipe_img2img.to(device)

            result = pipe_img2img(
                prompt=prompt or "variation of this image",
                image=init_image,
                strength=strength,
                num_inference_steps=20,
                guidance_scale=7.5,
            )

            image = result.images[0]
            output_path = self._save_image_bytes(
                _image_to_bytes(image, "PNG"), "variation", backend="local", output_dir=output_dir,
            )

            return ImageResult(
                success=True,
                output_path=output_path,
                prompt=prompt or "",
                enhanced_prompt=prompt or "",
                backend="local",
                format="png",
                duration=time.time() - start,
            )
        except Exception as e:
            logger.error(f"Local variation failed: {e}", exc_info=True)
            return ImageResult(success=False, error=f"Local variation failed: {e}")

    # ─── IMAGE-TO-IMAGE ────────────────────────────────────

    def img2img(
        self,
        image_path: str,
        prompt: str,
        strength: float = 0.75,
        size: Optional[str] = None,
        backend: str = "local",
        output_dir: Optional[str] = None,
    ) -> ImageResult:
        start = time.time()

        if not os.path.exists(image_path):
            return ImageResult(success=False, error=f"Image not found: {image_path}")
        if not prompt or not prompt.strip():
            return ImageResult(success=False, error="Prompt cannot be empty")

        supported = []
        for bk in ["local", "stability"]:
            if self._available_backends.get(bk, False):
                supported.append(bk)

        if backend != "auto":
            if backend in supported:
                supported = [backend]
            else:
                supported = [b for b in supported if b == backend] or supported

        for bk in supported:
            result = self._try_img2img(bk, image_path, prompt, strength, size, output_dir)
            if result.success:
                result.duration = time.time() - start
                return result

        return ImageResult(
            success=False,
            error="All img2img backends failed",
            duration=time.time() - start,
        )

    def _try_img2img(
        self,
        backend: str,
        image_path: str,
        prompt: str,
        strength: float,
        size: Optional[str],
        output_dir: Optional[str],
    ) -> ImageResult:
        try:
            if backend == "local":
                return self._img2img_local(image_path, prompt, strength, size, output_dir)
            elif backend == "stability":
                return self._img2img_stability(image_path, prompt, strength, output_dir)
            else:
                return ImageResult(success=False, error=f"Backend {backend} does not support img2img")
        except Exception as e:
            return ImageResult(success=False, error=str(e))

    def _img2img_stability(
        self,
        image_path: str,
        prompt: str,
        strength: float,
        output_dir: Optional[str],
    ) -> ImageResult:
        if not REQUESTS_AVAILABLE:
            return ImageResult(success=False, error="requests library not available")

        api_key = os.environ.get("STABILITY_API_KEY", "")
        if not api_key:
            return ImageResult(success=False, error="STABILITY_API_KEY not configured")

        url = "https://api.stability.ai/v2beta/stable-image/edit/search-and-replace"
        headers = {"authorization": f"Bearer {api_key}", "accept": "application/json"}

        with open(image_path, "rb") as f:
            files = {"image": f}
            data = {"prompt": prompt, "output_format": "png"}
            resp = requests.post(url, headers=headers, files=files, data=data, timeout=90)

        if resp.status_code != 200:
            return ImageResult(
                success=False,
                error=f"Stability img2img error: {resp.status_code} {resp.text[:200]}",
            )

        result_data = resp.json()
        b64 = result_data.get("image")
        if not b64:
            return ImageResult(success=False, error="No image data in response")

        img_bytes = base64.b64decode(b64)
        output_path = self._save_image_bytes(
            img_bytes, prompt[:40], backend="stability", output_dir=output_dir,
        )

        return ImageResult(
            success=True,
            output_path=output_path,
            prompt=prompt,
            enhanced_prompt=prompt,
            backend="stability",
            format="png",
        )

    def _img2img_local(
        self,
        image_path: str,
        prompt: str,
        strength: float,
        size: Optional[str],
        output_dir: Optional[str],
    ) -> ImageResult:
        if not DIFFUSERS_AVAILABLE:
            return ImageResult(success=False, error="diffusers library not available")
        if not PIL_AVAILABLE:
            return ImageResult(success=False, error="PIL not available")

        init_image = Image.open(image_path).convert("RGB")
        w, h = _parse_size(size) if size else (512, 512)
        init_image = init_image.resize((w, h))

        pipe = self._load_local_pipeline()
        if pipe is None:
            return ImageResult(success=False, error="Failed to load local model")

        try:
            pipe_img2img = StableDiffusionImg2ImgPipeline(**pipe.components)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipe_img2img = pipe_img2img.to(device)

            result = pipe_img2img(
                prompt=prompt,
                image=init_image,
                strength=strength,
                num_inference_steps=25,
                guidance_scale=7.5,
            )

            image = result.images[0]
            output_path = self._save_image_bytes(
                _image_to_bytes(image, "PNG"), prompt[:40], backend="local", output_dir=output_dir,
            )

            return ImageResult(
                success=True,
                output_path=output_path,
                prompt=prompt,
                enhanced_prompt=prompt,
                backend="local",
                format="png",
            )
        except Exception as e:
            logger.error(f"Local img2img failed: {e}", exc_info=True)
            return ImageResult(success=False, error=f"Local img2img failed: {e}")

    # ─── SAVE UTILITIES ────────────────────────────────────

    def _save_image_bytes(
        self,
        data: bytes,
        prompt: str,
        backend: str = "unknown",
        ext: str = DEFAULT_FORMAT,
        output_dir: Optional[str] = None,
    ) -> str:
        base = output_dir or IMAGES_DIR
        os.makedirs(base, exist_ok=True)
        filename = _get_output_filename(prompt, backend, ext)
        path = os.path.join(base, filename)

        try:
            with open(path, "wb") as f:
                f.write(data)
            logger.info(f"Saved image: {path} ({len(data)} bytes)")
            return path
        except Exception as e:
            logger.error(f"Failed to save image: {e}")
            raise

    # ─── STATUS ────────────────────────────────────────────

    def get_status(self) -> dict:
        return {
            "backends": {
                name: {
                    "available": self._available_backends.get(name, False),
                    "name": BACKENDS[name]["name"],
                    "supports_variations": BACKENDS[name]["supports_variations"],
                    "supports_img2img": BACKENDS[name]["supports_img2img"],
                }
                for name in BACKENDS
            },
            "cache": image_cache.stats(),
            "prompt_enhancer": self._enhancer._enabled,
            "output_dir": IMAGES_DIR,
            "pillow": PIL_AVAILABLE,
            "diffusers": DIFFUSERS_AVAILABLE,
            "requests": REQUESTS_AVAILABLE,
        }


# ═══════════════════════════════════════════════════════════════
# SINGLETON INSTANCE
# ═══════════════════════════════════════════════════════════════

image_generator = ImageGenerator()