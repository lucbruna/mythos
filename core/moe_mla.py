"""
    Mixture-of-Experts (MoE) Routing + Multi-head Latent Attention (MLA)
    Baseado em DeepSeek-V3, Mixtral, Qwen MoE

    MoE: Sparse activation - only 2-8 experts per token out of 64-256
    MLA: Compresses KV cache via low-rank projections (DeepSeek-V3 innovation)
"""

import time
import logging
import threading
import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class MoEStrategy(Enum):
    TOP_K = "top_k"           # Standard: pick top-k experts
    EXPERT_CHOICE = "expert_choice"  # DeepSeek: experts choose tokens
    SOFT_MOE = "soft_moe"     # Google: soft assignment
    HASH_MOE = "hash_moe"     # Hash-based routing (no learned gating)


@dataclass
class MoEConfig:
    num_experts: int = 64
    top_k_experts: int = 4
    expert_capacity_factor: float = 1.25
    router_z_loss_weight: float = 0.001
    router_aux_loss_weight: float = 0.01
    strategy: MoEStrategy = MoEStrategy.TOP_K
    load_balance_enabled: bool = True
    expert_dropout: float = 0.0
    noise_std: float = 0.1


@dataclass
class MLAConfig:
    kv_lora_rank: int = 512       # DeepSeek-V3: 512
    q_lora_rank: int = 1536       # DeepSeek-V3: 1536
    qk_nope_head_dim: int = 128   # Non-positional heads
    qk_rope_head_dim: int = 64    # Rotary positional heads
    v_head_dim: int = 128
    compressed_kv_dim: int = 512  # Compressed KV dimension
    rope_theta: float = 10000.0
    max_position_embeddings: int = 131072


@dataclass
class ExpertState:
    expert_id: int = 0
    tokens_routed: int = 0
    utilization: float = 0.0
    avg_load: float = 0.0


class MoERouter:
    """Mixture-of-Experts sparse router."""

    def __init__(self, config: MoEConfig = None):
        self.config = config or MoEConfig()
        self._lock = threading.RLock()
        self._expert_states: Dict[int, ExpertState] = {}
        self._stats = {
            "total_tokens": 0,
            "total_routes": 0,
            "load_balance_loss": 0.0,
            "router_z_loss": 0.0,
        }
        for i in range(self.config.num_experts):
            self._expert_states[i] = ExpertState(expert_id=i)

    def route(self, token_logits: List[float], top_k: int = None) -> List[Tuple[int, float]]:
        k = top_k or self.config.top_k_experts
        scored = list(enumerate(token_logits))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:k]
        total = sum(math.exp(s) for _, s in top) + 1e-8
        result = [(idx, math.exp(score) / total) for idx, score in top]

        with self._lock:
            self._stats["total_tokens"] += 1
            self._stats["total_routes"] += len(result)
            for expert_id, weight in result:
                state = self._expert_states[expert_id]
                state.tokens_routed += 1
                state.utilization = state.tokens_routed / max(self._stats["total_tokens"], 1)

        return result

    def compute_load_balance_loss(self) -> float:
        with self._lock:
            f_i = []
            P_i = []
            total = self._stats["total_tokens"] or 1
            for eid in sorted(self._expert_states.keys()):
                state = self._expert_states[eid]
                f_i.append(state.utilization)
                P_i.append(state.tokens_routed / total)

            n = len(f_i) or 1
            avg_f = sum(f_i) / n
            loss = n * sum(f * p for f, p in zip(f_i, P_i))
            self._stats["load_balance_loss"] = loss
            return loss

    def get_vllm_moe_args(self) -> Dict:
        return {
            "num_local_experts": self.config.num_experts,
            "num_experts_per_tok": self.config.top_k_experts,
            "moe_router_topk": self.config.top_k_experts,
            "moe_router_enable_load_balance": self.config.load_balance_enabled,
            "moe_router_z_loss_weight": self.config.router_z_loss_weight,
        }

    def get_sglang_moe_args(self) -> Dict:
        return {
            "num_experts": self.config.num_experts,
            "top_k": self.config.top_k_experts,
            "moe_strategy": self.config.strategy.value,
        }

    def get_statistics(self) -> Dict:
        with self._lock:
            active = sum(1 for s in self._expert_states.values() if s.utilization > 0.01)
            return {
                "num_experts": self.config.num_experts,
                "top_k": self.config.top_k_experts,
                "active_experts": active,
                "utilization_rate": active / max(self.config.num_experts, 1),
                "load_balance_loss": self._stats["load_balance_loss"],
                "total_tokens": self._stats["total_tokens"],
                "total_routes": self._stats["total_routes"],
            }


class MLADecoder:
    """Multi-head Latent Attention decoder (DeepSeek-V3 innovation)."""

    def __init__(self, config: MLAConfig = None):
        self.config = config or MLAConfig()
        self._lock = threading.RLock()
        self._kv_cache_size = 0
        self._stats = {
            "total_queries": 0,
            "kv_cache_bytes": 0,
            "compression_ratio": 0.0,
        }

    def compress_kv(self, k: List[float], v: List[float]) -> Tuple[List[float], List[float]]:
        compressed_k = k[:self.config.kv_lora_rank]
        compressed_v = v[:self.config.kv_lora_rank]
        with self._lock:
            original_size = len(k) + len(v)
            compressed_size = len(compressed_k) + len(compressed_v)
            self._stats["kv_cache_bytes"] = compressed_size * 4
            self._stats["compression_ratio"] = (
                original_size / max(compressed_size, 1)
            )
        return compressed_k, compressed_v

    def get_mla_args(self) -> Dict:
        return {
            "kv_lora_rank": self.config.kv_lora_rank,
            "q_lora_rank": self.config.q_lora_rank,
            "qk_nope_head_dim": self.config.qk_nope_head_dim,
            "qk_rope_head_dim": self.config.qk_rope_head_dim,
            "v_head_dim": self.config.v_head_dim,
            "rope_theta": self.config.rope_theta,
            "max_position_embeddings": self.config.max_position_embeddings,
            "use_mla": True,
        }

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                "kv_lora_rank": self.config.kv_lora_rank,
                "compression_ratio": self._stats["compression_ratio"],
                "kv_cache_bytes": self._stats["kv_cache_bytes"],
                "max_positions": self.config.max_position_embeddings,
            }


class MoEMLAEngine:
    """Combined MoE + MLA engine for optimal inference."""

    def __init__(self, moe_config: MoEConfig = None, mla_config: MLAConfig = None):
        self.moe = MoERouter(moe_config)
        self.mla = MLADecoder(mla_config)
        logger.info("MoEMLAEngine: %d experts, top-%d, MLA rank=%d",
                     self.moe.config.num_experts, self.moe.config.top_k_experts,
                     self.mla.config.kv_lora_rank)

    def get_full_vllm_args(self) -> Dict:
        args = {}
        args.update(self.moe.get_vllm_moe_args())
        args.update(self.mla.get_mla_args())
        args["enable_prefix_caching"] = True
        args["enable_chunked_prefill"] = True
        args["kv_cache_dtype"] = "fp8_e5m2"
        return args

    def get_full_sglang_args(self) -> Dict:
        args = {}
        args.update(self.moe.get_sglang_moe_args())
        args.update(self.mla.get_mla_args())
        return args

    def get_statistics(self) -> Dict:
        return {
            "moe": self.moe.get_statistics(),
            "mla": self.mla.get_statistics(),
        }


moe_mla_engine = MoEMLAEngine()
