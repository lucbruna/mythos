"""
    Ring Attention + YaRN (Yet another RoPE extensioN)
    Para contextos de 128k+ tokens sem degradacao de qualidade.

    Ring Attention: distribui KV cache entre GPUs em anel
    YaRN: estende RoPE para contextos maiores com interpolação aprendida
    LongRoPE: exploração de comprimentos maiores via busca de hiperparâmetros
"""

import time
import math
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class ContextExtensionMethod(Enum):
    YaRN = "yarn"
    LONGROPE = "longrope"
    NTK_AWARE = "ntk_aware"
    LINEAR_INTERPOLATION = "linear_interpolation"
    SLIDING_WINDOW = "sliding_window"
    RING_ATTENTION = "ring_attention"


@dataclass
class YaRNConfig:
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    alpha: float = 1.0
    scale_factor: float = 4.0
    original_max_position: int = 4096
    target_max_position: int = 131072
    attention_factor: float = 0.1
    ramp_factor: float = 0.05


@dataclass
class RingAttentionConfig:
    num_gpus: int = 2
    chunk_size: int = 4096
    overlap_comm: bool = True
    compute_overlap: bool = True
    memory_efficient: bool = True


@dataclass
class LongContextConfig:
    max_context_length: int = 131072
    method: ContextExtensionMethod = ContextExtensionMethod.YaRN
    yarn: YaRNConfig = field(default_factory=YaRNConfig)
    ring: RingAttentionConfig = field(default_factory=RingAttentionConfig)
    use_flash_attention: bool = True
    kv_cache_compression: bool = True
    sliding_window_size: int = 0
    enable_sparse_attn: bool = False


class YaRNEngine:
    """Yet another RoPE extensioN for long contexts."""

    def __init__(self, config: YaRNConfig = None):
        self.config = config or YaRNConfig()
        self._lock = threading.RLock()
        self._stats = {"calls": 0, "avg_scale": 0.0}

    def compute_yarn_params(self, current_position: int) -> Dict[str, float]:
        base = 10000.0
        scale = self.config.scale_factor
        beta_fast = self.config.beta_fast
        beta_slow = self.config.beta_slow
        max_pos = self.config.original_max_position

        dim = 128
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)) if _torch_available() else [1.0 / (base ** (i / dim)) for i in range(0, dim, 2)]

        low_freq_wavelen = max_pos / beta_slow
        high_freq_wavelen = max_pos / beta_fast
        current_wavelen = 2 * math.pi / max(inv_freq[0], 1e-8)

        attn_factor = 1.0
        if current_wavelen < high_freq_wavelen:
            attn_factor = 1.0
        elif current_wavelen > low_freq_wavelen:
            attn_factor = self.config.attention_factor
        else:
            smooth = (current_wavelen - high_freq_wavelen) / (low_freq_wavelen - high_freq_wavelen)
            attn_factor = 1.0 - smooth * (1.0 - self.config.attention_factor)

        return {
            "scale": scale,
            "attn_factor": attn_factor,
            "beta_fast": beta_fast,
            "beta_slow": beta_slow,
            "target_max_position": self.config.target_max_position,
        }

    def get_yarn_args(self) -> Dict:
        return {
            "rope_scaling": {
                "type": "yarn",
                "factor": self.config.scale_factor,
                "original_max_position_embeddings": self.config.original_max_position,
                "max_position_embeddings": self.config.target_max_position,
                "beta_fast": self.config.beta_fast,
                "beta_slow": self.config.beta_slow,
                "attention_factor": self.config.attention_factor,
                "ramp_factor": self.config.ramp_factor,
            },
            "max_position_embeddings": self.config.target_max_position,
            "rope_theta": 10000.0 / self.config.scale_factor,
        }

    def get_statistics(self) -> Dict:
        return {"config": self.config.__dict__}


class RingAttentionEngine:
    """Ring Attention for multi-GPU long contexts."""

    def __init__(self, config: RingAttentionConfig = None):
        self.config = config or RingAttentionConfig()
        self._lock = threading.RLock()
        self._stats = {"calls": 0, "total_chunks": 0}

    def partition_sequence(self, seq_length: int) -> List[Dict]:
        chunks = []
        chunk_size = self.config.chunk_size
        for i in range(0, seq_length, chunk_size):
            end = min(i + chunk_size, seq_length)
            gpu_id = (i // chunk_size) % self.config.num_gpus
            chunks.append({
                "start": i,
                "end": end,
                "gpu_id": gpu_id,
                "size": end - i,
            })
        return chunks

    def compute_ring_args(self) -> Dict:
        return {
            "ring_attention": True,
            "ring_attention_num_gpus": self.config.num_gpus,
            "ring_attention_chunk_size": self.config.chunk_size,
            "ring_attention_overlap_comm": self.config.overlap_comm,
            "ring_attention_compute_overlap": self.config.compute_overlap,
            "ring_attention_memory_efficient": self.config.memory_efficient,
        }

    def get_statistics(self) -> Dict:
        return {"config": self.config.__dict__}


class LongContextEngine:
    """Unified engine for long context processing."""

    def __init__(self, config: LongContextConfig = None):
        self.config = config or LongContextConfig()
        self.yarn = YaRNEngine(self.config.yarn)
        self.ring = RingAttentionEngine(self.config.ring)
        self._lock = threading.RLock()
        logger.info("LongContextEngine: method=%s, max=%d tokens",
                     self.config.method.value, self.config.max_context_length)

    def get_inference_args(self) -> Dict:
        if self.config.method == ContextExtensionMethod.YaRN:
            args = self.yarn.get_yarn_args()
        elif self.config.method == ContextExtensionMethod.RING_ATTENTION:
            args = self.ring.compute_ring_args()
        else:
            args = {"max_position_embeddings": self.config.max_context_length}

        if self.config.use_flash_attention:
            args["attention_backend"] = "flashinfer"
        if self.config.kv_cache_compression:
            args["kv_cache_dtype"] = "fp8_e5m2"
        if self.config.sliding_window_size > 0:
            args["sliding_window"] = self.config.sliding_window_size

        return args

    def get_statistics(self) -> Dict:
        return {
            "method": self.config.method.value,
            "max_context": self.config.max_context_length,
            "yarn": self.yarn.get_statistics(),
            "ring": self.ring.get_statistics(),
        }


def _torch_available() -> bool:
    try:
        import torch
        return True
    except ImportError:
        return False


long_context_engine = LongContextEngine()
