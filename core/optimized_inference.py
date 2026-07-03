"""
MYTHOS AI v4.0 - Optimized Inference Engine
Multi-backend inference with auto-selection, speculative decoding, and batching
"""

import os, time, json, gc, threading, queue, logging
from typing import Optional, List, Dict, Any, Callable, Generator
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from core import config_v4 as config

logger = logging.getLogger(__name__)

@dataclass
class InferenceResult:
    text: str = ""
    tokens_per_second: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    speculative_hit_rate: float = 0.0
    time_ms: float = 0.0
    success: bool = True
    error: str = ""

@dataclass
class BatchItem:
    messages: List[Dict]
    max_tokens: int
    temperature: float
    result: Optional[InferenceResult] = None
    error: Optional[str] = None
    callback: Optional[Callable] = None


class BackendRegistry:
    _backends: Dict[str, Any] = {}
    _lock = threading.Lock()

    @classmethod
    def register(cls, name: str, backend):
        with cls._lock:
            cls._backends[name] = backend

    @classmethod
    def get(cls, name: str):
        with cls._lock:
            return cls._backends.get(name)

    @classmethod
    def available(cls) -> List[str]:
        with cls._lock:
            return list(cls._backends.keys())

    @classmethod
    def benchmark_all(cls, warmup_prompt: str = "hello world") -> Dict[str, float]:
        results = {}
        for name, backend in cls._backends.items():
            try:
                start = time.perf_counter()
                backend.generate(warmup_prompt, max_tokens=10)
                elapsed = time.perf_counter() - start
                results[name] = elapsed
            except Exception as e:
                logger.warning(f"Benchmark failed for {name}: {e}")
        return results


class LlamaCppBackend:
    def __init__(self):
        self.model = None
        self.draft_model = None
        self.model_path = None
        self.draft_path = None
        self._warm = False
        self._lock = threading.Lock()
        self._stats = {"inferences": 0, "total_tokens": 0, "total_time_ms": 0}
        self._batch_queue: queue.Queue = queue.Queue()
        self._batch_thread = None
        self._running = False

    def load(self, model_path: str, draft_path: str = "") -> bool:
        if not os.path.exists(model_path):
            return False
        try:
            from llama_cpp import Llama

            gpu_layers = -1 if self._has_gpu() else 0

            self.model = Llama(
                model_path=model_path,
                n_ctx=config.MODEL_CONTEXT_SIZE,
                n_threads=config.MODEL_THREADS,
                n_threads_batch=config.MODEL_THREADS_BATCH,
                n_gpu_layers=gpu_layers,
                verbose=False,
                use_mmap=config.GPU_MMAP,
                use_mlock=config.GPU_MLOCK,
                flash_attn=config.MODEL_FLASH_ATTN,
                cache_type_k=config.KV_CACHE_DTYPE,
                cache_type_v=config.KV_CACHE_DTYPE,
            )

            if not self._warm:
                self.model.create_completion("warmup", max_tokens=1, temperature=0.0)
                self._warm = True

            # Load draft model for speculative decoding
            if draft_path and os.path.exists(draft_path) and config.SPECULATIVE_DECODING_ENABLED:
                self._load_draft(draft_path)

            self.model_path = model_path
            BackendRegistry.register("llama_cpp", self)
            logger.info(f"Loaded {os.path.basename(model_path)} (GPU: {gpu_layers} layers)")
            return True
        except ImportError:
            logger.error("llama-cpp-python not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def _load_draft(self, draft_path: str):
        try:
            from llama_cpp import Llama
            draft = Llama(
                model_path=draft_path,
                n_ctx=512,
                n_threads=config.SPECULATIVE_DECODING_DRAFT_THREADS,
                verbose=False,
            )
            self.model.draft_model = draft
            self.model.speculative_decoding = True
            self.draft_path = draft_path
            logger.info(f"Draft model loaded: {os.path.basename(draft_path)}")
        except Exception as e:
            logger.warning(f"Draft model failed: {e}")

    def _has_gpu(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            logger.debug("except ImportError (optional dep missing)")
        try:
            import pynvml
            pynvml.nvmlInit()
            return True
        except Exception:
            return False

    def generate(self, prompt: str, max_tokens: int = None,
                 temperature: float = None, stop: List[str] = None,
                 **kwargs) -> InferenceResult:
        if not self.model:
            return InferenceResult(success=False, error="Model not loaded")

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE
        start = time.perf_counter()

        try:
            resp = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.MODEL_TOP_P,
                top_k=config.MODEL_TOP_K,
                repeat_penalty=config.MODEL_REPEAT_PENALTY,
                stop=stop or [],
                echo=False,
            )
            elapsed = time.perf_counter() - start
            text = resp["choices"][0]["text"].strip()
            usage = resp.get("usage", {})
            total = usage.get("total_tokens", 0) or max(1, len(text) // 4)
            prompt_t = usage.get("prompt_tokens", 0)

            with self._lock:
                self._stats["inferences"] += 1
                self._stats["total_tokens"] += total
                self._stats["total_time_ms"] += elapsed * 1000

            return InferenceResult(
                text=text,
                tokens_per_second=(total / elapsed) if elapsed > 0 else 0,
                total_tokens=total,
                prompt_tokens=prompt_t,
                completion_tokens=total - prompt_t,
                backend="llama_cpp",
                time_ms=elapsed * 1000,
            )
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return InferenceResult(success=False, error=str(e))

    def chat(self, messages: List[Dict], max_tokens: int = None,
             temperature: float = None, tools: List[Dict] = None,
             stream: bool = False, **kwargs) -> InferenceResult:
        if not self.model:
            return InferenceResult(success=False, error="Model not loaded")

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE
        start = time.perf_counter()

        safe = self._ensure_alternating_roles(messages)
        params = dict(
            messages=safe,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.MODEL_TOP_P,
            top_k=config.MODEL_TOP_K,
            repeat_penalty=config.MODEL_REPEAT_PENALTY,
            stream=stream,
        )
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        try:
            resp = self.model.create_chat_completion(**params)
            elapsed = time.perf_counter() - start

            if stream:
                return self._handle_stream(resp, start)

            msg = resp["choices"][0]["message"]
            text = msg.get("content", "")
            tool_calls = msg.get("tool_calls")

            result = InferenceResult(
                text=text,
                time_ms=elapsed * 1000,
                backend="llama_cpp",
            )

            if tool_calls:
                result.text = json.dumps({
                    "content": text,
                    "tool_calls": [{
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                    } for tc in tool_calls],
                }, ensure_ascii=False)

            return result
        except Exception as e:
            return InferenceResult(success=False, error=str(e))

    def _handle_stream(self, stream, start_time: float) -> InferenceResult:
        full = ""
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                full += content
        elapsed = time.perf_counter() - start_time
        return InferenceResult(
            text=full, time_ms=elapsed * 1000, backend="llama_cpp"
        )

    def generate_stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        if not self.model:
            yield "ERROR: Model not loaded"
            return

        safe = self._ensure_alternating_roles(messages)
        params = dict(
            messages=safe,
            max_tokens=kwargs.get("max_tokens", config.MODEL_MAX_TOKENS),
            temperature=kwargs.get("temperature", config.MODEL_TEMPERATURE),
            top_p=config.MODEL_TOP_P,
            top_k=config.MODEL_TOP_K,
            repeat_penalty=config.MODEL_REPEAT_PENALTY,
            stream=True,
        )
        tools = kwargs.get("tools")
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        try:
            stream = self.model.create_chat_completion(**params)
            tool_calls_buffer = []
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                tc_delta = delta.get("tool_calls")
                if tc_delta:
                    for tc in tc_delta:
                        idx = tc.get("index", 0)
                        while len(tool_calls_buffer) <= idx:
                            tool_calls_buffer.append({"id": "", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            tool_calls_buffer[idx]["id"] += tc["id"]
                        if tc.get("function", {}).get("name"):
                            tool_calls_buffer[idx]["function"]["name"] += tc["function"]["name"]
                        if tc.get("function", {}).get("arguments"):
                            tool_calls_buffer[idx]["function"]["arguments"] += tc["function"]["arguments"]
                if content:
                    yield content

            if tool_calls_buffer:
                for tc in tool_calls_buffer:
                    yield f"\n<tool_call>{json.dumps(tc)}</tool_call>\n"
        except Exception as e:
            yield f"\nError: {str(e)}\n"

    def _ensure_alternating_roles(self, messages: List[Dict]) -> List[Dict]:
        result = []
        pending_system = None
        for m in messages:
            if m.get("role") == "system":
                pending_system = (pending_system or "") + m.get("content", "")
            else:
                if pending_system:
                    msg = dict(m)
                    content = m.get("content") or ""
                    msg["content"] = f"[System]: {pending_system}\n{content}"
                    pending_system = None
                    result.append(msg)
                else:
                    result.append(dict(m))
        if pending_system and result:
            result[-1]["content"] = result[-1].get("content", "") + f"\n[System]: {pending_system}"

        merged = []
        for m in result:
            if merged and merged[-1]["role"] == m["role"] and merged[-1].get("content") is not None and m.get("content") is not None:
                merged[-1]["content"] += "\n" + m["content"]
            elif m["role"] == "tool" and not m.get("content"):
                continue
            else:
                merged.append(dict(m))

        if merged and merged[0]["role"] not in ("user", "system"):
            merged.insert(0, {"role": "user", "content": "."})
        return merged

    def start_batch_processor(self):
        if self._running:
            return
        self._running = True
        self._batch_thread = threading.Thread(target=self._batch_loop, daemon=True)
        self._batch_thread.start()

    def _batch_loop(self):
        while self._running:
            try:
                items = []
                item = self._batch_queue.get(timeout=0.1)
                items.append(item)
                while len(items) < config.CONTINUOUS_BATCHING_MAX_BATCH_SIZE:
                    try:
                        items.append(self._batch_queue.get_nowait())
                    except queue.Empty:
                        break

                if items and self.model:
                    self._process_batch(items)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Batch loop error: {e}")

    def _process_batch(self, items: List[BatchItem]):
        for item in items:
            try:
                result = self.chat(item.messages, item.max_tokens, item.temperature)
                item.result = result
                if item.callback:
                    item.callback(result)
            except Exception as e:
                item.error = str(e)

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._stats)
            if stats["total_time_ms"] > 0:
                stats["avg_tokens_per_second"] = stats["total_tokens"] / (stats["total_time_ms"] / 1000)
            else:
                stats["avg_tokens_per_second"] = 0
            return stats

    def unload(self):
        self._running = False
        if hasattr(self.model, 'draft_model') and self.model.draft_model:
            self.model.draft_model = None
        self.model = None
        gc.collect()


class OptimizedInferenceEngine:
    def __init__(self) -> None:
        self.backend = LlamaCppBackend()
        self.use_vllm = config.VLLM_ENABLED
        self.use_sglang = config.SGLANG_ENABLED
        self._loaded = False
        self._lock = threading.Lock()
        self._tokenizer = None
        self._benchmark_cache = {}

    def load_model(self, model_path: str, draft_path: str = "",
                   progress_callback: Callable = None) -> bool:
        if not os.path.exists(model_path):
            return False

        with self._lock:
            if self.backend.load(model_path, draft_path):
                self._loaded = True
                if config.CONTINUOUS_BATCHING_ENABLED:
                    self.backend.start_batch_processor()
                return True
            return False

    def generate(self, prompt: str, **kwargs) -> InferenceResult:
        if not self._loaded:
            return InferenceResult(success=False, error="No model loaded")
        return self.backend.generate(prompt, **kwargs)

    def chat(self, messages: List[Dict], **kwargs) -> InferenceResult:
        if not self._loaded:
            return InferenceResult(success=False, error="No model loaded")
        return self.backend.chat(messages, **kwargs)

    def chat_stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        if not self._loaded:
            yield "ERROR: No model loaded"
            return
        yield from self.backend.generate_stream(messages, **kwargs)

    def benchmark(self, prompt: str = "Olá, como você está?") -> Dict[str, Any]:
        start = time.perf_counter()
        result = self.generate(prompt, max_tokens=50)
        elapsed = time.perf_counter() - start
        return {
            "latency_ms": round(elapsed * 1000, 2),
            "tokens_per_second": round(result.tokens_per_second, 2),
            "total_tokens": result.total_tokens,
            "backend": result.backend,
        }

    def estimate_optimal_params(self, task_type: str = "general") -> Dict:
        params = {
            "general": {"max_tokens": 2048, "temperature": 0.7},
            "coding": {"max_tokens": 4096, "temperature": 0.2},
            "creative": {"max_tokens": 2048, "temperature": 0.9},
            "analysis": {"max_tokens": 2048, "temperature": 0.3},
            "reasoning": {"max_tokens": 4096, "temperature": 0.3},
            "chat": {"max_tokens": 1024, "temperature": 0.8},
            "quick": {"max_tokens": 128, "temperature": 0.5},
        }
        return params.get(task_type, params["general"])

    @property
    def loaded(self) -> bool:
        return self._loaded

    def unload(self):
        self.backend.unload()
        self._loaded = False

    def get_stats(self) -> Dict:
        return self.backend.get_stats()


engine = OptimizedInferenceEngine()