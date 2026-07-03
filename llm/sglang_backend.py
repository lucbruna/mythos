"""
╔══════════════════════════════════════════════════════════════╗
║           SGLANG BACKEND - RadixAttention Inference          ║
╚══════════════════════════════════════════════════════════════╝

SGLang backend with:
- HTTP client to connect to a running SGLang server
- RadixAttention for automatic prompt caching (up to 5x faster agent loops)
- Structured decoding for reliable JSON/tool output
- No internal fallback - router handles fallback between backends

Note: SGLang server requires Linux/WSL2/Docker (no native Windows).
This module connects to a running server via OpenAI-compatible API.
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

logger = logging.getLogger("sglang")


@dataclass
class SGLangConfig:
    """Configuration for connecting to a SGLang server."""

    host: str = "127.0.0.1"
    port: int = 30000
    model: str = "default"
    api_key: str = ""
    timeout: float = 60.0
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    enable_radix_cache: bool = True
    enable_structured: bool = True
    
    # Speculative Decoding (SGLang)
    speculative_algorithm: str = "auto"       # auto, eagle3, eagle, mtp, ngram, disabled
    speculative_draft_model_path: str = ""    # Path or HF repo for draft model
    speculative_num_steps: int = 8            # Number of draft steps (tokens)
    speculative_eagle_topk: int = 4           # Branching factor for EAGLE
    speculative_attention_mode: str = "prefill"  # prefill or decode
    speculative_force_greedy_verify: bool = False  # Force greedy verification

    # MoE + MLA (Sparse Activation & Latent Attention)
    moe_enabled: bool = True
    moe_num_experts: int = 64
    moe_top_k_experts: int = 4
    moe_strategy: str = "top_k"
    mla_enabled: bool = True
    mla_kv_lora_rank: int = 512

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class SGLangBackend:
    """
    Inference backend that connects to a SGLang server via OpenAI-compatible API.
    No internal fallback - the router manages fallbacks between backends.
    SGLang provides RadixAttention for automatic prompt caching.
    """

    def __init__(self, cfg: Optional[SGLangConfig] = None) -> None:
        self.cfg = cfg or SGLangConfig()
        self._lock = threading.Lock()
        self._server_available = False
        self._last_health_check = 0.0
        self._health_check_interval = 30
        self._stats = {
            "sglang_calls": 0,
            "sglang_hits": 0,
            "speculative_hits": 0,
            "speculative_total_tokens": 0,
            "speculative_acceptance_rate": 0.0,
            "errors": 0,
            "total_latency_ms": 0,
        }
        self._speculative_config = self._build_speculative_config()

    def _build_speculative_config(self) -> Dict:
        """Build speculative decoding configuration for API calls."""
        if self.cfg.speculative_algorithm.lower() == "disabled":
            return {}
        
        config = {}
        algo = self.cfg.speculative_algorithm.lower()
        
        if algo in ("auto", "eagle3"):
            config["speculative_algorithm"] = "EAGLE3"
        elif algo == "eagle":
            config["speculative_algorithm"] = "EAGLE"
        elif algo == "mtp":
            config["speculative_algorithm"] = "MTP"
        elif algo == "ngram":
            config["speculative_algorithm"] = "NGRAM"
        else:
            config["speculative_algorithm"] = "EAGLE3"
        
        if self.cfg.speculative_draft_model_path:
            config["speculative_draft_model_path"] = self.cfg.speculative_draft_model_path
        
        config["speculative_num_steps"] = self.cfg.speculative_num_steps
        config["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
        config["speculative_attention_mode"] = self.cfg.speculative_attention_mode
        
        if self.cfg.speculative_force_greedy_verify:
            config["speculative_force_greedy_verify"] = True
        
        return config

    def wait_for_server(self, timeout: float = 60.0) -> bool:
        """Poll until SGLang server is available."""
        start = time.time()
        while time.time() - start < timeout:
            if self.check_server(force=True):
                logger.info("[SGLang] Server ready after %.1fs", time.time() - start)
                self._speculative_config = self._build_speculative_config()
                return True
            time.sleep(2)
        return False

    # ─── Core Inference ────────────────────────────────────────

    def chat(self, messages: list, max_tokens: int = None,
             temperature: float = None) -> Optional[str]:
        """
        Chat completion via SGLang server ONLY.
        Returns None if server is unavailable - the router handles fallback.
        """
        if not self.check_server():
            return None
        try:
            return self._call_chat(messages, max_tokens, temperature)
        except Exception:
            self._server_available = False
            return None

    def _call_chat(self, messages: list, max_tokens: int = None,
                   temperature: float = None) -> str:
        """
        Call SGLang server using OpenAI-compatible /v1/chat/completions.
        RadixAttention automatically caches system prompts (5x faster agent loops).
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
            "enable_radix_cache": self.cfg.enable_radix_cache,
        }
        
        # Add speculative decoding parameters
        if self.cfg.speculative_algorithm.lower() != "disabled":
            spec_params = self._speculative_config.copy()
            if spec_params:
                data.update(spec_params)

        start = time.time()
        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=data,
        )
        resp.raise_for_status()
        latency = (time.time() - start) * 1000

        result = resp.json()["choices"][0]["message"]["content"]

        with self._lock:
            self._stats["sglang_calls"] += 1
            self._stats["total_latency_ms"] += latency

        return result

    # ─── Streaming ─────────────────────────────────────────────

    def chat_stream(self, messages: list, max_tokens: int = None,
                    temperature: float = None) -> Generator[str, None, None]:
        """
        Streaming chat completion via SGLang.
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
        """Stream tokens from SGLang server via SSE."""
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
        
        # Add speculative decoding parameters
        if self.cfg.speculative_algorithm.lower() != "disabled":
            spec_params = self._speculative_config.copy()
            if spec_params:
                data.update(spec_params)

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
                    chunk = line[6:]
                    if chunk.strip() == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(chunk)
                        delta = chunk_data["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue

    # ─── Structured Output ─────────────────────────────────────

    def generate_structured(self, messages: list, schema: dict,
                            max_tokens: int = None) -> Optional[dict]:
        """Generate structured JSON via SGLang's constrained decoding."""
        if not self.check_server():
            return None

        max_tokens = max_tokens or min(self.cfg.max_tokens, 2048)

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
            logger.warning("generate_structured() failed: %s", e)
            return None

    # ─── Stats ─────────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._lock:
            s = dict(self._stats)
            if s["sglang_calls"] > 0:
                s["avg_latency_ms"] = round(
                    s["total_latency_ms"] / s["sglang_calls"], 1
                )
            else:
                s["avg_latency_ms"] = 0
            s["server_available"] = self._server_available
            s["speculative_acceptance_rate"] = s.get("speculative_acceptance_rate", 0.0)
            s["speculative_algorithm"] = self.cfg.speculative_algorithm
            s["speculative_num_steps"] = self.cfg.speculative_num_steps
            s["speculative_eagle_topk"] = self.cfg.speculative_eagle_topk
            return s


# ─── Singleton ─────────────────────────────────────────────────

sglang_backend = SGLangBackend(SGLangConfig(
    host=os.environ.get("SGLANG_HOST", "127.0.0.1"),
    port=int(os.environ.get("SGLANG_PORT", "30000")),
    model=os.environ.get("SGLANG_MODEL", "default"),
    api_key=os.environ.get("SGLANG_API_KEY", ""),
    speculative_algorithm=os.environ.get("SGLANG_SPECULATIVE_ALGORITHM", "auto"),
    speculative_draft_model_path=os.environ.get("SGLANG_SPECULATIVE_DRAFT_MODEL", ""),
    speculative_num_steps=int(os.environ.get("SGLANG_SPECULATIVE_NUM_STEPS", "8")),
    speculative_eagle_topk=int(os.environ.get("SGLANG_SPECULATIVE_EAGLE_TOPK", "4")),
    speculative_attention_mode=os.environ.get("SGLANG_SPECULATIVE_ATTENTION_MODE", "prefill"),
    speculative_force_greedy_verify=os.environ.get("SGLANG_SPECULATIVE_GREEDY_VERIFY", "false").lower() == "true",
    moe_enabled=os.environ.get("SGLANG_MOE_ENABLED", "true").lower() == "true",
    moe_num_experts=int(os.environ.get("SGLANG_MOE_NUM_EXPERTS", "64")),
    moe_top_k_experts=int(os.environ.get("SGLANG_MOE_TOP_K", "4")),
    moe_strategy=os.environ.get("SGLANG_MOE_STRATEGY", "top_k"),
    mla_enabled=os.environ.get("SGLANG_MLA_ENABLED", "true").lower() == "true",
    mla_kv_lora_rank=int(os.environ.get("SGLANG_MLA_KV_LORA_RANK", "512")),
))