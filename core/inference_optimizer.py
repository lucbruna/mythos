"""
    Inference Optimization: Flash-Decoding, PagedAttention, Chunked Prefill
    Performance techniques from vLLM, TensorRT-LLM, SGLang

    Flash-Decoding: parallel KV decomposition for long sequences
    PagedAttention: efficient KV cache memory management (vLLM)
    Chunked Prefill: split long prompts into manageable chunks
    FlashAttention: fused attention kernel for speed + memory
"""

import time
import logging
import threading
import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class AttentionBackend(Enum):
    FLASHINFER = "flashinfer"
    FLASH_ATTN = "flash_attn"
    TORCH_SDPA = "torch_sdpa"
    XFORMERS = "xformers"
    TRITON = "triton"
    AUTO = "auto"


@dataclass
class FlashDecodingConfig:
    enabled: bool = True
    num_splits: int = 0  # 0 = auto-detect
    num_kv_splits: int = 4
    min_seq_len: int = 1024
    use_cuda_graph: bool = True
    enable_interleave: bool = False


@dataclass
class PagedAttentionConfig:
    enabled: bool = True
    block_size: int = 16
    max_blocks: int = 2048
    gpu_memory_utilization: float = 0.9
    swap_space_gb: int = 4
    preemption_mode: str = "swap"  # swap or recompute
    enable_prefix_caching: bool = True
    enable_fp8: bool = True


@dataclass
class ChunkedPrefillConfig:
    enabled: bool = True
    chunk_size: int = 512
    max_concurrent_chunks: int = 4
    overlap_with_decode: bool = True
    schedule_policy: str = "fcfs"  # fcfs, priority, shortest_first


@dataclass
class InferenceOptConfig:
    attention_backend: AttentionBackend = AttentionBackend.AUTO
    flash_decoding: FlashDecodingConfig = field(default_factory=FlashDecodingConfig)
    paged_attention: PagedAttentionConfig = field(default_factory=PagedAttentionConfig)
    chunked_prefill: ChunkedPrefillConfig = field(default_factory=ChunkedPrefillConfig)
    enable_flash_attention: bool = True
    enable_torch_compile: bool = True
    kv_cache_dtype: str = "fp8_e5m2"
    max_batch_size: int = 64
    max_num_seqs: int = 256
    enable_cuda_graph: bool = True
    cuda_graph_max_bs: int = 16
    gpu_memory_fraction: float = 0.9


class FlashDecodingEngine:
    """Flash-Decoding: parallel KV decomposition for long sequences."""

    def __init__(self, config: FlashDecodingConfig = None):
        self.config = config or FlashDecodingConfig()
        self._stats = {"calls": 0, "total_tokens": 0}

    def get_args(self) -> Dict:
        return {
            "flash_decoding": self.config.enabled,
            "flash_decoding_num_splits": self.config.num_splits,
            "flash_decoding_num_kv_splits": self.config.num_kv_splits,
            "flash_decoding_min_seq_len": self.config.min_seq_len,
            "flash_decoding_use_cuda_graph": self.config.use_cuda_graph,
        }

    def estimate_speedup(self, seq_length: int) -> float:
        if seq_length < self.config.min_seq_len:
            return 1.0
        base_speedup = 2.5
        seq_bonus = math.log2(seq_length / self.config.min_seq_len) * 0.3
        return min(base_speedup + seq_bonus, 4.0)


class PagedAttentionEngine:
    """PagedAttention: efficient KV cache memory management."""

    def __init__(self, config: PagedAttentionConfig = None):
        self.config = config or PagedAttentionConfig()
        self._stats = {"total_blocks": 0, "used_blocks": 0, "swaps": 0}

    def get_args(self) -> Dict:
        return {
            "enable_paged_attention": self.config.enabled,
            "block_size": self.config.block_size,
            "max_num_blocks": self.config.max_blocks,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "swap_space_gb": self.config.swap_space_gb,
            "preemption_mode": self.config.preemption_mode,
            "enable_prefix_caching": self.config.enable_prefix_caching,
            "kv_cache_dtype": self.config.kv_cache_dtype if self.config.enable_fp8 else "auto",
        }

    def compute_memory_savings(self, total_tokens: int, head_dim: int = 128,
                                num_layers: int = 32, num_heads: int = 32) -> Dict:
        standard_bytes = total_tokens * head_dim * num_layers * num_heads * 2
        paged_bytes = (total_tokens // self.config.block_size + 1) * \
                      self.config.block_size * head_dim * num_layers * num_heads * 2
        fp8_bytes = paged_bytes // 2 if self.config.enable_fp8 else paged_bytes

        return {
            "standard_memory_mb": standard_bytes / (1024 * 1024),
            "paged_memory_mb": paged_bytes / (1024 * 1024),
            "fp8_memory_mb": fp8_bytes / (1024 * 1024),
            "savings_ratio": 1 - fp8_bytes / standard_bytes,
        }


class ChunkedPrefillEngine:
    """Chunked Prefill: split long prompts into manageable chunks."""

    def __init__(self, config: ChunkedPrefillConfig = None):
        self.config = config or ChunkedPrefillConfig()
        self._stats = {"calls": 0, "avg_chunks": 0}

    def get_args(self) -> Dict:
        return {
            "enable_chunked_prefill": self.config.enabled,
            "chunked_prefill_size": self.config.chunk_size,
            "max_concurrent_chunks": self.config.max_concurrent_chunks,
            "enable_overlap": self.config.overlap_with_decode,
        }

    def split_prompt(self, prompt_tokens: int) -> List[Dict]:
        chunks = []
        for i in range(0, prompt_tokens, self.config.chunk_size):
            end = min(i + self.config.chunk_size, prompt_tokens)
            chunks.append({
                "start": i,
                "end": end,
                "size": end - i,
                "gpu_id": i // self.config.chunk_size % 1,
                "is_last": end >= prompt_tokens,
            })
        return chunks

    def estimate_latency(self, prompt_tokens: int, tokens_per_ms: float = 1.0) -> Dict:
        standard_ms = prompt_tokens / tokens_per_ms
        chunk_count = math.ceil(prompt_tokens / self.config.chunk_size)
        chunked_ms = prompt_tokens / tokens_per_ms * 0.7
        if self.config.overlap_with_decode:
            chunked_ms *= 0.8

        return {
            "standard_latency_ms": standard_ms,
            "chunked_latency_ms": chunked_ms,
            "speedup": standard_ms / max(chunked_ms, 1),
            "chunks": chunked_ms,
        }


class InferenceOptimizer:
    """Unified inference optimization engine."""

    def __init__(self, config: InferenceOptConfig = None):
        self.config = config or InferenceOptConfig()
        self.flash_decoding = FlashDecodingEngine(self.config.flash_decoding)
        self.paged_attention = PagedAttentionEngine(self.config.paged_attention)
        self.chunked_prefill = ChunkedPrefillEngine(self.config.chunked_prefill)
        self._lock = threading.RLock()
        logger.info("InferenceOptimizer: backend=%s, flash_decoding=%s, paged_attn=%s",
                     self.config.attention_backend.value,
                     self.config.flash_decoding.enabled,
                     self.config.paged_attention.enabled)

    def get_vllm_args(self) -> Dict:
        args = {
            "attention_backend": self.config.attention_backend.value,
            "enable_flash_attention": self.config.enable_flash_attention,
            "enable_torch_compile": self.config.enable_torch_compile,
            "max_num_seqs": self.config.max_num_seqs,
            "enable_cuda_graph": self.config.enable_cuda_graph,
            "cuda_graph_max_bs": self.config.cuda_graph_max_bs,
            "gpu_memory_utilization": self.config.gpu_memory_fraction,
        }
        args.update(self.flash_decoding.get_args())
        args.update(self.paged_attention.get_args())
        args.update(self.chunked_prefill.get_args())
        return args

    def get_sglang_args(self) -> Dict:
        return {
            "attention_backend": self.config.attention_backend.value,
            "enable_flashinfer": True,
            "chunked_prefill_size": self.config.chunked_prefill.chunk_size,
            "max_prefill_tokens": self.config.chunked_prefill.chunk_size * 4,
            "cuda_graph_bs": [1, 2, 4, 8, 16] if self.config.enable_cuda_graph else [],
        }

    def get_statistics(self) -> Dict:
        return {
            "backend": self.config.attention_backend.value,
            "flash_decoding": self.flash_decoding.config.__dict__,
            "paged_attention": self.paged_attention.config.__dict__,
            "chunked_prefill": self.chunked_prefill.config.__dict__,
        }


inference_optimizer = InferenceOptimizer()
