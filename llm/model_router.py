"""
ModelRouter - Intelligent Local Model Router

Scans available GGUF models, detects architecture, and
routes queries to the best model for each task.
"""

import os
import re
import struct
import logging
import threading
from functools import lru_cache
from typing import Optional
from dataclasses import dataclass, field

from core import config

_logger = logging.getLogger(__name__)


# ─── Architecture Support Matrix ──────────────────────────────
# Minimum llama-cpp-python version able to load each architecture. The
# installed wheel is detected at runtime, so the old hard-coded
# "v0.2.90 / v0.3.32" matrix is no longer needed.
_ARCH_MIN_VERSION: dict[str, tuple[int, ...]] = {
    "llama":  (0, 0),
    "gemma2": (0, 0),
    "gemma3": (0, 0),
    "phi3":   (0, 0),
    "qwen2":  (0, 0),
    "qwen3":  (0, 3),
}

# Conservative fallback when the installed version cannot be detected.
_ASSUMED_LLAMA_CPP_VERSION = (0, 3, 32)


def _parse_version(text: str) -> Optional[tuple[int, ...]]:
    """Parse the leading 'major.minor[.patch]' of a version string."""
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if not match:
        return None
    return tuple(int(part) for part in match.groups(default="0"))


@lru_cache(maxsize=1)
def installed_llama_cpp_version() -> Optional[tuple[int, ...]]:
    """Return (major, minor, patch) of the installed llama-cpp-python, if any."""
    try:
        from importlib.metadata import version as _package_version
        parsed = _parse_version(_package_version("llama_cpp_python"))
        if parsed:
            return parsed
    except Exception:
        pass
    try:
        import llama_cpp
        return _parse_version(str(getattr(llama_cpp, "__version__", "")))
    except Exception:
        return None


def architecture_capabilities(arch: str) -> dict:
    """Return support flags for an architecture on the installed wheel."""
    minimum = _ARCH_MIN_VERSION.get(arch)
    if minimum is None:
        return {"supported": False, "gpu": False}
    current = installed_llama_cpp_version() or _ASSUMED_LLAMA_CPP_VERSION
    supported = current >= minimum
    return {"supported": supported, "gpu": supported}


def supported_arch_matrix() -> dict[str, dict]:
    """Expose the resolved matrix for diagnostics/status endpoints."""
    return {arch: architecture_capabilities(arch) for arch in _ARCH_MIN_VERSION}


# ─── GGUF Architecture Detector ───────────────────────────────

def detect_gguf_architecture(path: str) -> Optional[str]:
    """Read GGUF header and return model architecture (e.g. 'qwen3', 'llama')."""
    try:
        with open(path, 'rb') as f:
            magic = f.read(4)
            if magic != b'GGUF':
                return None

            version = struct.unpack('<I', f.read(4))[0]
            stride = 8 if version >= 2 else 4

            f.read(stride)  # tensor count
            n_kv = struct.unpack('<Q' if stride == 8 else '<I', f.read(stride))[0]

            for _ in range(n_kv):
                k_len = struct.unpack('<Q' if stride == 8 else '<I', f.read(stride))[0]
                key = f.read(k_len).decode('utf-8')
                v_type = struct.unpack('<I', f.read(4))[0]

                if key == 'general.architecture':
                    if v_type == 8:
                        s_len = struct.unpack('<Q', f.read(8))[0]
                        return f.read(s_len).decode('utf-8')
                    elif v_type == 9:
                        f.read(4)  # arr type
                        arr_len = struct.unpack('<Q', f.read(8))[0]
                        if arr_len > 0:
                            s_len = struct.unpack('<Q', f.read(8))[0]
                            return f.read(s_len).decode('utf-8')
                        return None
                    return None

                # skip other KV values
                if v_type in (0, 1, 7, 14, 15):
                    f.read(1)
                elif v_type in (2, 3, 11, 16, 17):
                    f.read(2)
                elif v_type in (4, 5, 12, 18, 19):
                    f.read(4)
                elif v_type in (6, 10, 11, 13, 20, 21):
                    f.read(8)
                elif v_type == 8:
                    sl = struct.unpack('<Q', f.read(8))[0]
                    f.read(sl)
                elif v_type == 9:
                    f.read(4)
                    arr_len = struct.unpack('<Q', f.read(8))[0]
                    f.read(4 * arr_len)
                elif v_type in (22, 23, 24):
                    f.read(4)
                    arr_len = struct.unpack('<Q', f.read(8))[0]
                    f.read(4 * arr_len)
                else:
                    f.read(4)
        return None
    except Exception:
        return None


# ─── Model Profile ────────────────────────────────────────────

@dataclass
class ModelProfile:
    filename: str
    path: str
    arch: str
    size_mb: float
    params_b: float
    gpu_compatible: bool
    speed_tier: int       # 1=fastest, 5=slowest
    capability: str       # general, coding, reasoning, creative
    description: str = ""


def _estimate_params(filename: str, size_mb: float) -> float:
    """Estimate parameter count from filename heuristics."""
    m = re.search(r'(\d+\.?\d*)([bB])', filename)
    if m:
        v = float(m.group(1))
        # Check if 'M' appears right before the param number (e.g. "1.5M")
        before = filename[:m.start()]
        if before.rstrip('-_ ') and before.rstrip('-_ ')[-1] in ('M', 'm'):
            return v / 1000
        return v
    # fallback: rough estimate from file size
    if size_mb < 600:
        return 0.6
    elif size_mb < 1500:
        return 1.7
    elif size_mb < 3000:
        return 4
    elif size_mb < 6000:
        return 8
    else:
        return 14


def _speed_tier(params_b: float, gpu: bool) -> int:
    """1=fastest, 5=slowest on GTX 1060 6GB."""
    if gpu and params_b <= 2:
        return 1
    if gpu and params_b <= 4:
        return 2
    if gpu and params_b <= 8:
        return 3
    if not gpu and params_b <= 3:
        return 3
    if not gpu and params_b <= 8:
        return 4
    return 5


def _pick_capability(arch: str, params_b: float) -> str:
    """Assign default capability based on arch and size."""
    if params_b >= 8 and arch in ("qwen2", "qwen3"):
        return "reasoning"
    if arch == "phi3":
        return "coding"
    if arch == "gemma2":
        return "general"
    if arch in ("gemma3", "llama"):
        return "creative"
    return "general"


# ─── Model Router ─────────────────────────────────────────────

class ModelRouter:
    """Intelligent router that selects the best local model per query."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: list[ModelProfile] = []
        self._loaded_idx: Optional[int] = None
        self._llama_instance = None
        self._loaded = False
        self._current_path: Optional[str] = None
        self._refresh_on_next = True

    # ── Scan ───────────────────────────────────────────────────

    def scan_models(self, models_dir: str = None) -> list[ModelProfile]:
        """Scan models directory and build profiles."""
        models_dir = models_dir or config.MODELS_DIR
        profiles = []

        if not os.path.isdir(models_dir):
            _logger.warning("Models dir not found: %s", models_dir)
            return profiles

        for fn in sorted(os.listdir(models_dir)):
            if not fn.endswith('.gguf'):
                continue
            path = os.path.join(models_dir, fn)
            size_mb = os.path.getsize(path) / 1024 / 1024

            arch = detect_gguf_architecture(path)
            if not arch:
                _logger.warning("Could not detect arch: %s", fn)
                continue

            caps = architecture_capabilities(arch)
            gpu_compat = caps["supported"] and config.GPU_ENABLED
            params_b = _estimate_params(fn, size_mb)
            speed = _speed_tier(params_b, gpu_compat)
            capability = _pick_capability(arch, params_b)

            profiles.append(ModelProfile(
                filename=fn,
                path=path,
                arch=arch,
                size_mb=size_mb,
                params_b=params_b,
                gpu_compatible=gpu_compat,
                speed_tier=speed,
                capability=capability,
                description=f"{arch} ~{params_b}B {'GPU' if gpu_compat else 'CPU'}"
            ))

        with self._lock:
            self._models = sorted(profiles, key=lambda m: (
                not m.gpu_compatible,  # GPU first
                m.speed_tier,          # then fastest
                -m.params_b            # then smartest
            ))

        self._refresh_on_next = False
        return self._models

    def refresh(self):
        """Force re-scan on next access."""
        self._refresh_on_next = True

    @property
    def models(self) -> list[ModelProfile]:
        if self._refresh_on_next or not self._models:
            self.scan_models()
        return self._models

    # ── Selection ──────────────────────────────────────────────

    @staticmethod
    def classify_query(messages: list) -> str:
        """Classify the user's last message into a task type (PT-BR + EN)."""
        text = ""
        for m in reversed(messages):
            if m["role"] == "user":
                text = m["content"]
                break
        text_lower = text.lower()

        # coding keywords (PT-BR + EN)
        coding_patterns = [
            r'\b(code|script|function|class|def |import |api|endpoint)\b',
            r'\b(python|javascript|typescript|html|css|sql|bash)\b',
            r'\b(implement|refactor|debug|compile|deploy|test)\b',
            r'\b(codigo|código|funcao|função|classe|algoritmo)\b',
            r'\b(programa|script|automacao|automação)\b',
            r'```[\w]*\n',
        ]
        if any(re.search(p, text_lower) for p in coding_patterns):
            return "coding"

        # reasoning keywords (PT-BR + EN)
        reasoning_patterns = [
            r'\b(why|explain|analyze|compare|contrast|evaluate)\b',
            r'\b(prove|reason|logic|infer|deduce)\b',
            r'\b(por.que|explique|analise|analise|compare|contraste|avalie)\b',
            r'\b(raciocinio|raciocínio|logica|lógica|inferir|deduzir|provar)\b',
            r'\b(problema|solucao|solução|resolver|calcular)\b',
            r'\b(math|equation|calculus|algebra|geometry)\b',
            r'\b(matematica|matemática|equacao|equação|calculo|cálculo)\b',
            r'\b(summarize|resumir|resumo|abstract|sintese|síntese)\b',
            r'\b(como.funciona|o.que.e|qual.a.diferenca|diferenca.entre)\b',
        ]
        if any(re.search(p, text_lower) for p in reasoning_patterns):
            return "reasoning"

        # creative keywords (PT-BR + EN)
        creative_patterns = [
            r'\b(create|generate|design|draw|paint|write)\b',
            r'\b(criar|gerar|desenhar|pintar|escrever|crie|gere)\b',
            r'\b(story|poem|song|lyric|script|dialogue)\b',
            r'\b(historia|história|poema|musica|música|letra|dialogo|diálogo)\b',
            r'\b(imagine|fantasy|fiction|creative|imaginar|fantasia|ficcao|ficção)\b',
            r'\b(idea|brainstorm|inspire|ideia|inspirar)\b',
            r'\b(arte|art|design|diagrama|banner|svg|imagem)\b',
        ]
        if any(re.search(p, text_lower) for p in creative_patterns):
            return "creative"

        # research keywords (PT-BR + EN)
        research_patterns = [
            r'\b(research|investigate|find|search|look.up)\b',
            r'\b(pesquisar|pesquise|investigar|buscar|encontrar)\b',
            r'\b(report|paper|article|source|reference)\b',
            r'\b(relatorio|relatório|artigo|fonte|referencia|referência)\b',
            r'\b(news|latest|current|trend|noticia|notícias|ultimas|últimas)\b',
        ]
        if any(re.search(p, text_lower) for p in research_patterns):
            return "research"

        return "general"

    def select_model(self, task_type: str = "general") -> Optional[ModelProfile]:
        """Pick the best model for the given task type."""
        models = self.models
        if not models:
            return None

        if task_type == "coding":
            candidates = [m for m in models if m.capability in ("coding", "reasoning")]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 3]
            return candidates[0] if candidates else models[0]

        if task_type == "reasoning":
            candidates = [m for m in models if m.capability in ("reasoning",) and m.params_b >= 4 and m.gpu_compatible]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 4 and m.arch in ("qwen2", "llama") and m.gpu_compatible]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 4 and m.gpu_compatible]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 3]
            return candidates[0] if candidates else models[0]

        if task_type == "creative":
            candidates = [m for m in models if m.capability == "creative" and m.gpu_compatible]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 4 and m.gpu_compatible]
            if not candidates:
                candidates = models
            # prefer gemma3 or llama for creative
            for c in candidates:
                if c.arch in ("gemma3", "llama"):
                    return c
            return candidates[0]

        if task_type == "research":
            candidates = [m for m in models if m.params_b >= 4 and m.gpu_compatible and m.arch in ("qwen2", "llama", "gemma3")]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 4 and m.gpu_compatible]
            if not candidates:
                candidates = [m for m in models if m.params_b >= 3]
            return candidates[0] if candidates else models[0]

        # general: fastest GPU model
        for m in models:
            if m.gpu_compatible:
                return m
        return models[0]

    # ── Load & Inference ───────────────────────────────────────

    def load_model(self, profile: ModelProfile) -> bool:
        """Load a specific model via llama-cpp-python."""
        if not architecture_capabilities(profile.arch)["supported"]:
            _logger.warning(
                "%s: arquitetura %s nao suportada pelo llama-cpp-python instalado (%s).",
                profile.filename, profile.arch,
                installed_llama_cpp_version() or "desconhecida",
            )
            return False

        try:
            from llama_cpp import Llama

            n_gpu = config.MODEL_GPU_LAYERS if profile.gpu_compatible else 0
            self._llama_instance = Llama(
                model_path=profile.path,
                n_ctx=config.MODEL_CONTEXT_SIZE,
                n_threads=config.MODEL_THREADS,
                n_gpu_layers=n_gpu,
                verbose=False,
                use_mmap=True,
            )
            self._current_path = profile.path
            self._loaded = True
            status = "GPU" if profile.gpu_compatible else "CPU"
            _logger.info("%s carregado (%s)", profile.filename, status)
            return True

        except Exception as e:
            _logger.error("Erro ao carregar %s: %s", profile.filename, e)
            self._loaded = False
            self._llama_instance = None
            return False

    def ensure_loaded(self, task_type: str = "general") -> bool:
        """Make sure a suitable model is loaded for the given task."""
        profile = self.select_model(task_type)
        if not profile:
            _logger.warning("Nenhum modelo disponivel")
            return False

        if self._loaded and self._current_path == profile.path:
            return True

        return self.load_model(profile)

    def generate(self, prompt: str, max_tokens: int = None,
                 temperature: float = None, stop: list = None) -> str:
        """Generate text with current model."""
        if not self._loaded or not self._llama_instance:
            return "Nenhum modelo carregado."

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE

        try:
            response = self._llama_instance(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.MODEL_TOP_P,
                top_k=config.MODEL_TOP_K,
                repeat_penalty=config.MODEL_REPEAT_PENALTY,
                stop=stop or [],
                echo=False,
            )
            return response["choices"][0]["text"].strip()
        except Exception as e:
            return f"Erro na geracao: {e}"

    def chat(self, messages: list, max_tokens: int = None,
             temperature: float = None) -> str:
        """Chat completion, auto-selecting best model."""
        task_type = self.classify_query(messages)
        ok = self.ensure_loaded(task_type)
        if not ok:
            return "Nao foi possivel carregar modelo para esta consulta."

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE

        try:
            from llm.engine import LLMEngine
            safe = LLMEngine._ensure_alternating_roles(messages)
            response = self._llama_instance.create_chat_completion(
                messages=safe,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.MODEL_TOP_P,
                top_k=config.MODEL_TOP_K,
                repeat_penalty=config.MODEL_REPEAT_PENALTY,
            )
            import re
            text = response["choices"][0]["message"]["content"]
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
            return text.strip()
        except Exception as e:
            return f"Erro no chat: {e}"

    def chat_stream(self, messages: list, max_tokens: int = None,
                    temperature: float = None):
        """Stream chat completion with auto-model selection."""
        task_type = self.classify_query(messages)
        ok = self.ensure_loaded(task_type)
        if not ok:
            yield "Nao foi possivel carregar modelo para esta consulta."
            return

        max_tokens = max_tokens or min(config.MODEL_MAX_TOKENS, 1024)
        temperature = temperature or config.MODEL_TEMPERATURE

        try:
            from llm.engine import LLMEngine
            safe = LLMEngine._ensure_alternating_roles(messages)
            stream = self._llama_instance.create_chat_completion(
                messages=safe,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.MODEL_TOP_P,
                top_k=config.MODEL_TOP_K,
                repeat_penalty=config.MODEL_REPEAT_PENALTY,
                stream=True,
            )
            full = ""
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if not content:
                    continue
                full += content
                yield content
        except Exception as e:
            yield f"Erro no stream: {e}"

    def get_status(self) -> dict:
        """Return current routing status."""
        models = self.models
        loaded_profile = None
        if self._current_path and models:
            for m in models:
                if m.path == self._current_path:
                    loaded_profile = m
                    break

        return {
            "models_available": len(models),
            "current_model": {
                "filename": loaded_profile.filename if loaded_profile else None,
                "arch": loaded_profile.arch if loaded_profile else None,
                "gpu": loaded_profile.gpu_compatible if loaded_profile else False,
            } if loaded_profile else None,
            "loaded": self._loaded,
            "models": [
                {
                    "filename": m.filename,
                    "arch": m.arch,
                    "size_mb": round(m.size_mb, 0),
                    "params_b": m.params_b,
                    "gpu": m.gpu_compatible,
                    "speed": m.speed_tier,
                    "capability": m.capability,
                }
                for m in models
            ],
        }


# ─── Singleton ────────────────────────────────────────────────

router = ModelRouter()