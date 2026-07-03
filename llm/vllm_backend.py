"""
╔══════════════════════════════════════════════════════════════╗
║        VLLM BACKEND - Automatic Prefix Caching + 200K        ║
╚══════════════════════════════════════════════════════════════╝

vLLM inference backend with:
- Automatic Prefix Caching (APC) for prompt reuse
- Context up to 200K tokens
- PagedAttention for efficient memory management
- OpenAI-compatible API
- No internal fallback - the router handles fallback between backends

Note: vLLM server requires Linux/WSL2/Docker (no native Windows).
This module connects to a running vLLM server via OpenAI-compatible API.

vLLM is faster than SGLang for throughput (batch processing),
while SGLang is faster for single-request latency (RadixAttention).
Use both for different workloads!
"""

import os
import json
import re
import time
import threading
import logging
from typing import Optional, List, Dict, Any, Generator
from dataclasses import dataclass
from core.speculative_decoding import (
    SpeculativeAlgorithm, SpeculativeBackend, SpeculativeConfig,
    get_speculative_config_for_backend, speculative_decoder
)

logger = logging.getLogger("vllm")


@dataclass
class VLLMConfig:
    """Configuration for connecting to a vLLM server."""

    host: str = "127.0.0.1"
    port: int = 8000
    model: str = "default"
    api_key: str = ""
    timeout: float = 120.0
    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.9
    max_context: int = 131072  # 131K default, up to 200K on capable GPUs
    enable_prefix_caching: bool = True
    
    # Speculative Decoding (EAGLE-3, P-EAGLE, MTP, NGRAM)
    speculative_algorithm: str = "auto"  # auto, eagle3, p_eagle, eagle, mtp, ngram, dflash, disabled
    speculative_draft_model_path: str = ""
    speculative_num_draft_tokens: int = 8
    speculative_eagle_topk: int = 4
    speculative_attention_mode: str = "prefill"
    speculative_draft_attention_backend: str = "flashinfer"
    speculative_enable_cuda_graph: bool = True
    speculative_force_greedy_verify: bool = False
    speculative_parallel_drafting: bool = False  # P-EAGLE

    # MoE + MLA (Sparse Activation & Latent Attention)
    moe_enabled: bool = True
    moe_num_experts: int = 64
    moe_top_k_experts: int = 4
    moe_strategy: str = "top_k"
    moe_load_balance_enabled: bool = True
    moe_router_z_loss_weight: float = 0.001
    mla_enabled: bool = True
    mla_kv_lora_rank: int = 512
    mla_q_lora_rank: int = 1536

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class VLLMBackend:
    """
    Inference backend that connects to a vLLM server via OpenAI-compatible API.

    vLLM provides:
    - PagedAttention (efficient KV cache memory management)
    - Automatic Prefix Caching (reuse KV cache across requests)
    - Continuous batching (high throughput)
    - Support for 200K+ context with sufficient GPU memory
    - Quantization (FP8, AWQ, GPTQ)
    """

    def __init__(self, cfg: Optional[VLLMConfig] = None) -> None:
        self.cfg = cfg or VLLMConfig()
        self._lock = threading.Lock()
        self._server_available = False
        self._last_health_check = 0.0
        self._health_check_interval = 30
        self._stats = {
            "vllm_calls": 0,
            "prefix_cache_hits": 0,
            "speculative_hits": 0,
            "speculative_total_tokens": 0,
            "speculative_acceptance_rate": 0.0,
            "errors": 0,
            "total_latency_ms": 0,
            "total_tokens": 0,
        }
        self._speculative_config = self._build_speculative_config()

    # ─── Health Check ──────────────────────────────────────────

    def _get_client(self):
        """Get or create a persistent httpx client for this server.
        Uses full cfg.timeout for chat operations (120s). Health checks
        pass a short per-request timeout instead."""
        local = threading.local()
        clients = getattr(local, 'vllm_clients', None)
        if clients is None:
            clients = {}
            local.vllm_clients = clients
        key = self.cfg.base_url
        if key not in clients:
            import httpx
            clients[key] = httpx.Client(
                base_url=self.cfg.base_url,
                timeout=httpx.Timeout(self.cfg.timeout, connect=5.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            )
        return clients[key]

    def check_server(self, force: bool = False) -> bool:
        """Check if vLLM server is healthy (cached, 30s interval)."""
        now = time.time()
        if not force and now - self._last_health_check < self._health_check_interval:
            return self._server_available
        self._last_health_check = now

        try:
            import httpx
            resp = httpx.get(f"{self.cfg.base_url}/health", timeout=2.0)
            self._server_available = resp.status_code == 200
        except Exception:
            try:
                import httpx
                resp = httpx.get(f"{self.cfg.base_url}/v1/models", timeout=2.0)
                self._server_available = resp.status_code == 200
            except Exception:
                self._server_available = False

        return self._server_available

    def wait_for_server(self, timeout: float = 120.0) -> bool:
        """Poll until vLLM server is available."""
        start = time.time()
        while time.time() - start < timeout:
            if self.check_server(force=True):
                logger.info("[vLLM] Server ready after %.1fs", time.time() - start)
                # Update speculative config from server info
                self._speculative_config = self._build_speculative_config()
                return True
            time.sleep(2)
        return False

    def _build_speculative_config(self) -> Dict:
        """Build speculative decoding configuration for API calls."""
        if self.cfg.speculative_algorithm.lower() == "disabled":
            return {}
        
        config = {}
        algo = self.cfg.speculative_algorithm.lower()
        
        if algo in ("auto", "eagle3"):
            config["speculative_algorithm"] = "EAGLE3"
        elif algo == "p_eagle":
            config["speculative_algorithm"] = "EAGLE3"
            config["parallel_drafting"] = True
        elif algo == "eagle":
            config["speculative_algorithm"] = "EAGLE"
        elif algo == "mtp":
            config["speculative_algorithm"] = "MTP"
        elif algo == "ngram":
            config["speculative_algorithm"] = "NGRAM"
        elif algo == "dflash":
            config["speculative_algorithm"] = "DFLASH"
        else:
            config["speculative_algorithm"] = "EAGLE3"
        
        if self.cfg.speculative_draft_model_path:
            config["speculative_draft_model_path"] = self.cfg.speculative_draft_model_path
        
        config["speculative_num_draft_tokens"] = self.cfg.speculative_num_draft_tokens
        config["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
        config["speculative_attention_mode"] = self.cfg.speculative_attention_mode
        config["speculative_draft_attention_backend"] = self.cfg.speculative_draft_attention_backend
        
        if self.cfg.speculative_enable_cuda_graph:
            config["speculative_enable_cuda_graph"] = True
        if self.cfg.speculative_force_greedy_verify:
            config["speculative_force_greedy_verify"] = True
        if self.cfg.speculative_parallel_drafting:
            config["parallel_drafting"] = True
        
        return config

    def get_model_info(self) -> Optional[Dict]:
        """Get model information from vLLM server."""
        if not self.check_server():
            return None
        try:
            import httpx
            client = self._get_client()
            resp = client.get(
                "/v1/models",
                timeout=5,
            )
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                if models:
                    return {
                        "id": models[0].get("id", "unknown"),
                        "max_context": self.cfg.max_context,
                        "prefix_caching": self.cfg.enable_prefix_caching,
                    }
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return None

    # ─── Core Inference ────────────────────────────────────────

    def chat(self, messages: list, max_tokens: int = None,
             temperature: float = None) -> Optional[str]:
        """
        Chat completion via vLLM server ONLY.
        Returns None if server is unavailable - the router handles fallback.
        vLLM's Automatic Prefix Caching (APC) caches KV pairs from common
        prefixes (system prompts, conversation history) for faster reuse.
        """
        if not self.check_server():
            return None
        try:
            return self._call_chat(messages, max_tokens, temperature)
        except Exception as e:
            logger.warning("[vLLM] Chat failed: %s", e)
            self._server_available = False
            return None

    def _call_chat(self, messages: list, max_tokens: int = None,
                   temperature: float = None) -> str:
        """
        Call vLLM server using OpenAI-compatible /v1/chat/completions.
        Automatic Prefix Caching reuses KV cache for repeated prefixes.
        Uses persistent httpx client for connection pooling.
        """
        max_tokens = max_tokens or self.cfg.max_tokens
        temperature = temperature if temperature is not None else self.cfg.temperature

        client = self._get_client()

        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        data = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": self.cfg.top_p,
            "stream": False,
        }

        # Enable Automatic Prefix Caching (APC) + Speculative Decoding via extra_body
        extra_body = {}
        if self.cfg.enable_prefix_caching:
            extra_body["enable_prefix_caching"] = True
            extra_body["max_tokens"] = max_tokens
        
        # Add speculative decoding parameters
        if self.cfg.speculative_algorithm != "disabled":
            spec_params = {
                "speculative_algorithm": self.cfg.speculative_algorithm.upper(),
                "speculative_num_draft_tokens": self.cfg.speculative_num_draft_tokens,
            }
            if self.cfg.speculative_algorithm.lower() in ("eagle3", "p_eagle", "eagle"):
                spec_params["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
                spec_params["speculative_attention_mode"] = self.cfg.speculative_attention_mode
                spec_params["speculative_draft_attention_backend"] = self.cfg.speculative_draft_attention_backend
            if self.cfg.speculative_algorithm.lower() == "p_eagle":
                spec_params["parallel_drafting"] = True
            if self.cfg.speculative_algorithm.lower() == "eagle3" and self.cfg.speculative_enable_cuda_graph:
                spec_params["speculative_enable_cuda_graph"] = True
            if self.cfg.speculative_force_greedy_verify:
                spec_params["speculative_force_greedy_verify"] = True
            if self.cfg.speculative_draft_model_path:
                spec_params["speculative_draft_model_path"] = self.cfg.speculative_draft_model_path
            
            extra_body.update(spec_params)
        
        if extra_body:
            data["extra_body"] = extra_body

        start = time.time()
        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=data,
        )
        resp.raise_for_status()
        latency = (time.time() - start) * 1000

        result = resp.json()
        choice = result["choices"][0]["message"]
        content = choice.get("content", "")

        # Track token usage
        usage = result.get("usage", {})
        tokens = usage.get("total_tokens", 0)

        with self._lock:
            self._stats["vllm_calls"] += 1
            self._stats["total_latency_ms"] += latency
            self._stats["total_tokens"] += tokens
            # Approximate prefix cache hit detection:
            # If prompt_tokens are much less than raw prompt length,
            # prefix caching reduced the needed computation
            prompt_tokens = usage.get("prompt_tokens", 0)
            if prompt_tokens > 0 and len(str(messages)) > prompt_tokens * 4:
                self._stats["prefix_cache_hits"] += 1

        return content

    # ─── Streaming ─────────────────────────────────────────────

    def chat_stream(self, messages: list, max_tokens: int = None,
                    temperature: float = None) -> Generator[str, None, None]:
        """
        Streaming chat completion via vLLM with prefix caching.
        Yields nothing if server is unavailable.
        """
        if not self.check_server():
            return
        try:
            yield from self._stream_chat(messages, max_tokens, temperature)
        except Exception:
            self._server_available = False

    def _stream_chat(self, messages: list, max_tokens: int = None,
                     temperature: float = None) -> Generator[str, None, None]:
        max_tokens = max_tokens or self.cfg.max_tokens
        temperature = temperature if temperature is not None else self.cfg.temperature

        client = self._get_client()

        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        data = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        
        # Enable Prefix Caching + Speculative Decoding via extra_body
        extra_body = {}
        if self.cfg.enable_prefix_caching:
            extra_body["enable_prefix_caching"] = True
        
        if self.cfg.speculative_algorithm != "disabled":
            spec_params = {
                "speculative_algorithm": self.cfg.speculative_algorithm.upper(),
                "speculative_num_draft_tokens": self.cfg.speculative_num_draft_tokens,
            }
            if self.cfg.speculative_algorithm.lower() in ("eagle3", "p_eagle", "eagle"):
                spec_params["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
                spec_params["speculative_attention_mode"] = self.cfg.speculative_attention_mode
                spec_params["speculative_draft_attention_backend"] = self.cfg.speculative_draft_attention_backend
            if self.cfg.speculative_algorithm.lower() == "p_eagle":
                spec_params["parallel_drafting"] = True
            if self.cfg.speculative_algorithm.lower() == "eagle3" and self.cfg.speculative_enable_cuda_graph:
                spec_params["speculative_enable_cuda_graph"] = True
            if self.cfg.speculative_force_greedy_verify:
                spec_params["speculative_force_greedy_verify"] = True
            if self.cfg.speculative_draft_model_path:
                spec_params["speculative_draft_model_path"] = self.cfg.speculative_draft_model_path
            
            extra_body.update(spec_params)
        
        if extra_body:
            data["extra_body"] = extra_body

        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json=data,
        ) as resp:
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                if raw_line.startswith("data: "):
                    chunk = line[6:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(chunk)
                        delta = chunk_data["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

    # ─── Structured Output ─────────────────────────────────────

    def generate_structured(self, messages: list, schema: dict,
                            max_tokens: int = None) -> Optional[dict]:
        """Generate structured JSON via vLLM's guided decoding / JSON mode."""
        if not self.check_server():
            return None

        max_tokens = max_tokens or min(self.cfg.max_tokens, 4096)

        try:
            client = self._get_client()

            headers = {"Content-Type": "application/json"}
            if self.cfg.api_key:
                headers["Authorization"] = f"Bearer {self.cfg.api_key}"

            data = {
                "model": self.cfg.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.1,
                "stream": False,
                "response_format": {"type": "json_object"},
            }

            resp = client.post(
                "/v1/chat/completions",
                headers=headers,
                json=data,
            )
            resp.raise_for_status()

            content = resp.json()["choices"][0]["message"]["content"]
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            return json.loads(content)

        except Exception as e:
            logger.warning("[vLLM] generate_structured() failed: %s", e)
            return None

    # ─── 200K Context Support ─────────────────────────────────

    def check_context_capacity(self) -> Dict:
        """
        Check if the vLLM server supports up to 200K context.
        Returns info about max context length and GPU memory.
        """
        if not self.check_server():
            return {"available": False, "max_context": 0}

        try:
            import httpx
            client = self._get_client()
            resp = client.get(
                "/v1/models",
                timeout=5,
            )
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                if models and "max_model_len" in models[0]:
                    max_len = models[0]["max_model_len"]
                    return {
                        "available": True,
                        "max_context": max_len,
                        "supports_200k": max_len >= 200000,
                        "model_id": models[0].get("id", "unknown"),
                    }
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return {
            "available": True,
            "max_context": self.cfg.max_context,
            "supports_200k": self.cfg.max_context >= 200000,
            "configured": self.cfg.max_context,
        }

    # ─── Stats ─────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            s = dict(self._stats)
            if s["vllm_calls"] > 0:
                s["avg_latency_ms"] = round(
                    s["total_latency_ms"] / s["vllm_calls"], 1
                )
                s["avg_tokens_per_call"] = round(
                    s["total_tokens"] / s["vllm_calls"], 0
                )
            else:
                s["avg_latency_ms"] = 0
                s["avg_tokens_per_call"] = 0
            s["server_available"] = self._server_available
            s["prefix_cache_rate"] = round(
                s["prefix_cache_hits"] / max(s["vllm_calls"], 1), 3
            )
            s["speculative_acceptance_rate"] = s.get("speculative_acceptance_rate", 0.0)
            s["speculative_algorithm"] = self.cfg.speculative_algorithm
            s["speculative_num_draft_tokens"] = self.cfg.speculative_num_draft_tokens
            s["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
            s["max_context"] = self.cfg.max_context
            return s


# ─── Singleton ─────────────────────────────────────────────────

vllm_backend = VLLMBackend(VLLMConfig(
    host=os.environ.get("VLLM_HOST", "127.0.0.1"),
    port=int(os.environ.get("VLLM_PORT", "8000")),
    model=os.environ.get("VLLM_MODEL", "default"),
    api_key=os.environ.get("VLLM_API_KEY", ""),
    max_context=int(os.environ.get("VLLM_MAX_CONTEXT", "131072")),
    speculative_algorithm=os.environ.get("VLLM_SPECULATIVE_ALGORITHM", "auto"),
    speculative_draft_model_path=os.environ.get("VLLM_SPECULATIVE_DRAFT_MODEL", ""),
    speculative_num_draft_tokens=int(os.environ.get("VLLM_SPECULATIVE_NUM_DRAFT_TOKENS", "8")),
    speculative_eagle_topk=int(os.environ.get("VLLM_SPECULATIVE_EAGLE_TOPK", "4")),
    speculative_attention_mode=os.environ.get("VLLM_SPECULATIVE_ATTENTION_MODE", "prefill"),
    speculative_draft_attention_backend=os.environ.get("VLLM_SPECULATIVE_DRAFT_ATTN_BACKEND", "flashinfer"),
    speculative_enable_cuda_graph=os.environ.get("VLLM_SPECULATIVE_CUDA_GRAPH", "true").lower() == "true",
    speculative_force_greedy_verify=os.environ.get("VLLM_SPECULATIVE_GREEDY_VERIFY", "false").lower() == "true",
    speculative_parallel_drafting=os.environ.get("VLLM_SPECULATIVE_PARALLEL_DRAFTING", "false").lower() == "true",
    moe_enabled=os.environ.get("VLLM_MOE_ENABLED", "true").lower() == "true",
    moe_num_experts=int(os.environ.get("VLLM_MOE_NUM_EXPERTS", "64")),
    moe_top_k_experts=int(os.environ.get("VLLM_MOE_TOP_K", "4")),
    moe_strategy=os.environ.get("VLLM_MOE_STRATEGY", "top_k"),
    moe_load_balance_enabled=os.environ.get("VLLM_MOE_LOAD_BALANCE", "true").lower() == "true",
    moe_router_z_loss_weight=float(os.environ.get("VLLM_MOE_Z_LOSS", "0.001")),
    mla_enabled=os.environ.get("VLLM_MLA_ENABLED", "true").lower() == "true",
    mla_kv_lora_rank=int(os.environ.get("VLLM_MLA_KV_LORA_RANK", "512")),
    mla_q_lora_rank=int(os.environ.get("VLLM_MLA_Q_LORA_RANK", "1536")),
))