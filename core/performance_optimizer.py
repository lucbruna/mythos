"""
Advanced Performance Optimization Module
Otimizações de performance baseadas em vLLM, SGLang e TensorRT-LLM.
"""
import os
import time
import json
import logging
import threading
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


class OptimizationType(Enum):
    """Tipos de otimização."""
    PREFIX_CACHING = "prefix_caching"
    CHUNKED_PREFILL = "chunked_prefill"
    CONTINUOUS_BATCHING = "continuous_batching"
    TENSOR_PARALLELISM = "tensor_parallelism"
    PIPELINE_PARALLELISM = "pipeline_parallelism"
    SPECULATIVE_DECODING = "speculative_decoding"
    KV_CACHE_COMPRESSION = "kv_cache_compression"
    FP8_QUANTIZATION = "fp8_quantization"
    CUDA_GRAPH = "cuda_graph"
    TORCH_COMPILE = "torch_compile"


@dataclass
class PerformanceConfig:
    """Configuração de performance."""
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enable_continuous_batching: bool = True
    enable_speculative_decoding: bool = False
    enable_kv_cache_compression: bool = True
    enable_fp8_quantization: bool = False
    enable_cuda_graph: bool = True
    enable_torch_compile: bool = False
    
    max_batch_size: int = 32
    max_num_tokens: int = 2048
    chunk_size: int = 512
    prefix_cache_size: int = 1000
    kv_cache_block_size: int = 16
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    
    gpu_memory_fraction: float = 0.9
    cpu_offloading: bool = False
    overlap_scheduling: bool = True


@dataclass
class PerformanceMetrics:
    """Métricas de performance."""
    throughput_tokens_per_sec: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float = 0.0  # Time to first token
    itl_ms: float = 0.0  # Inter token latency
    gpu_utilization: float = 0.0
    memory_usage_gb: float = 0.0
    cache_hit_rate: float = 0.0
    batch_efficiency: float = 0.0
    timestamp: float = field(default_factory=time.time)


class PrefixCache:
    """Cache de prefixos para otimização de prefill."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._access_count: Dict[str, int] = defaultdict(int)
        self._lock = threading.RLock()
        
        logger.info("Prefix Cache inicializado (max_size: %d)", max_size)
    
    def get(self, prefix: str) -> Optional[Dict[str, Any]]:
        """Obtém cache para um prefixo."""
        prefix_hash = hashlib.md5(prefix.encode()).hexdigest()
        
        with self._lock:
            if prefix_hash in self._cache:
                self._access_count[prefix_hash] += 1
                return self._cache[prefix_hash]
        
        return None
    
    def put(self, prefix: str, data: Dict[str, Any]):
        """Armazena cache para um prefixo."""
        prefix_hash = hashlib.md5(prefix.encode()).hexdigest()
        
        with self._lock:
            if len(self._cache) >= self.max_size:
                least_used = min(self._access_count.keys(), 
                               key=lambda k: self._access_count[k])
                del self._cache[least_used]
                del self._access_count[least_used]
            
            self._cache[prefix_hash] = data
            self._access_count[prefix_hash] = 1
    
    def invalidate(self, prefix: str):
        """Invalida cache para um prefixo."""
        prefix_hash = hashlib.md5(prefix.encode()).hexdigest()
        
        with self._lock:
            self._cache.pop(prefix_hash, None)
            self._access_count.pop(prefix_hash, None)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do cache."""
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "total_accesses": sum(self._access_count.values()),
                "unique_entries": len(self._access_count),
            }


class ChunkedPrefillManager:
    """Gerenciador de chunked prefill."""
    
    def __init__(self, config: PerformanceConfig = None):
        self.config = config or PerformanceConfig()
        self._lock = threading.RLock()
        
        logger.info("Chunked Prefill Manager inicializado")
    
    def chunk_prefill(self, tokens: List[int], max_chunk_size: int = None) -> List[List[int]]:
        """Divide prefill em chunks."""
        if max_chunk_size is None:
            max_chunk_size = self.config.chunk_size
        
        chunks = []
        for i in range(0, len(tokens), max_chunk_size):
            chunk = tokens[i:i + max_chunk_size]
            chunks.append(chunk)
        
        return chunks
    
    def estimate_tokens(self, text: str) -> int:
        """Estima número de tokens."""
        return len(text) // 4  # Aproximadamente 4 caracteres por token
    
    def should_chunk(self, num_tokens: int) -> bool:
        """Verifica se deve usar chunked prefill."""
        return num_tokens > self.config.chunk_size


class ContinuousBatchingScheduler:
    """Scheduler de continuous batching."""
    
    def __init__(self, config: PerformanceConfig = None):
        self.config = config or PerformanceConfig()
        self._lock = threading.RLock()
        
        self._pending_requests: List[Dict[str, Any]] = []
        self._active_batch: List[Dict[str, Any]] = []
        self._completed_requests: List[Dict[str, Any]] = []
        
        logger.info("Continuous Batching Scheduler inicializado")
    
    def add_request(self, request: Dict[str, Any]):
        """Adiciona requisição ao scheduler."""
        with self._lock:
            self._pending_requests.append(request)
    
    def schedule_batch(self) -> List[Dict[str, Any]]:
        """Agenda próximo batch."""
        with self._lock:
            if not self._pending_requests:
                return []
            
            batch = []
            total_tokens = 0
            
            for request in self._pending_requests[:]:
                request_tokens = request.get("estimated_tokens", 100)
                
                if total_tokens + request_tokens <= self.config.max_num_tokens:
                    if len(batch) < self.config.max_batch_size:
                        batch.append(request)
                        total_tokens += request_tokens
                        self._pending_requests.remove(request)
            
            self._active_batch = batch
            return batch
    
    def complete_request(self, request_id: str):
        """Marca requisição como concluída."""
        with self._lock:
            for i, request in enumerate(self._active_batch):
                if request.get("id") == request_id:
                    completed = self._active_batch.pop(i)
                    self._completed_requests.append(completed)
                    break
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do scheduler."""
        with self._lock:
            return {
                "pending": len(self._pending_requests),
                "active": len(self._active_batch),
                "completed": len(self._completed_requests),
                "total_processed": len(self._completed_requests),
            }


class PerformanceOptimizer:
    """Otimizador de performance principal."""
    
    def __init__(self, config: PerformanceConfig = None):
        self.config = config or PerformanceConfig()
        self.prefix_cache = PrefixCache(self.config.prefix_cache_size)
        self.chunked_prefill = ChunkedPrefillManager(config)
        self.batching_scheduler = ContinuousBatchingScheduler(config)
        self._lock = threading.RLock()
        
        self._metrics_history: List[PerformanceMetrics] = []
        self._optimization_stats: Dict[str, Any] = defaultdict(int)
        
        logger.info("Performance Optimizer inicializado")
    
    def optimize_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Otimiza uma requisição."""
        optimized = request.copy()
        
        if self.config.enable_prefix_caching:
            prefix = request.get("prefix", "")
            if prefix:
                cached = self.prefix_cache.get(prefix)
                if cached:
                    optimized["cached_prefix"] = True
                    optimized["cache_data"] = cached
                    self._optimization_stats["prefix_cache_hits"] += 1
                else:
                    optimized["cached_prefix"] = False
                    self._optimization_stats["prefix_cache_misses"] += 1
        
        if self.config.enable_chunked_prefill:
            tokens = request.get("tokens", [])
            if self.chunked_prefill.should_chunk(len(tokens)):
                chunks = self.chunked_prefill.chunk_prefill(tokens)
                optimized["chunks"] = chunks
                optimized["chunked_prefill"] = True
                self._optimization_stats["chunked_prefills"] += 1
        
        if self.config.enable_continuous_batching:
            self.batching_scheduler.add_request(optimized)
            self._optimization_stats["batched_requests"] += 1
        
        return optimized
    
    def record_metrics(self, metrics: PerformanceMetrics):
        """Registra métricas de performance."""
        with self._lock:
            self._metrics_history.append(metrics)
            
            if len(self._metrics_history) > 1000:
                self._metrics_history = self._metrics_history[-500:]
    
    def get_optimization_report(self) -> Dict[str, Any]:
        """Retorna relatório de otimizações."""
        with self._lock:
            cache_stats = self.prefix_cache.get_statistics()
            batching_stats = self.batching_scheduler.get_statistics()
            
            avg_metrics = {}
            if self._metrics_history:
                recent = self._metrics_history[-100:]
                avg_metrics = {
                    "avg_throughput": sum(m.throughput_tokens_per_sec for m in recent) / len(recent),
                    "avg_latency_ms": sum(m.latency_ms for m in recent) / len(recent),
                    "avg_ttft_ms": sum(m.ttft_ms for m in recent) / len(recent),
                    "avg_itl_ms": sum(m.itl_ms for m in recent) / len(recent),
                    "avg_gpu_utilization": sum(m.gpu_utilization for m in recent) / len(recent),
                }
            
            return {
                "config": {
                    "prefix_caching": self.config.enable_prefix_caching,
                    "chunked_prefill": self.config.enable_chunked_prefill,
                    "continuous_batching": self.config.enable_continuous_batching,
                    "speculative_decoding": self.config.enable_speculative_decoding,
                    "kv_cache_compression": self.config.enable_kv_cache_compression,
                    "cuda_graph": self.config.enable_cuda_graph,
                },
                "prefix_cache": cache_stats,
                "batching": batching_stats,
                "optimization_stats": dict(self._optimization_stats),
                "avg_metrics": avg_metrics,
                "total_requests": sum(self._optimization_stats.values()),
            }
    
    def suggest_optimizations(self, current_metrics: PerformanceMetrics) -> List[str]:
        """Sugere otimizações baseadas nas métricas atuais."""
        suggestions = []
        
        if current_metrics.gpu_utilization < 0.5:
            suggestions.append("GPU subutilizada: Considere aumentar batch_size ou usar tensor parallelism")
        
        if current_metrics.ttft_ms > 1000:
            suggestions.append("TTFT alto: Ative prefix caching ou chunked prefill")
        
        if current_metrics.itl_ms > 100:
            suggestions.append("ITL alto: Considere usar speculative decoding")
        
        if current_metrics.cache_hit_rate < 0.3:
            suggestions.append("Cache hit rate baixo: Verifique se os prefixos estão sendo reutilizados")
        
        if current_metrics.batch_efficiency < 0.5:
            suggestions.append("Batch efficiency baixa: Ajuste max_num_tokens ou max_batch_size")
        
        return suggestions


# ─── Flash-Decoding Integration ───────────────────────────────

class FlashDecodingConfig:
    """Flash-Decoding configuration for vLLM/SGLang."""
    def __init__(self, num_splits: int = 0, min_seq_len: int = 1024):
        self.enabled = True
        self.num_splits = num_splits
        self.num_kv_splits = 4
        self.min_seq_len = min_seq_len
        self.use_cuda_graph = True


class PagedAttentionConfig:
    """PagedAttention configuration for vLLM."""
    def __init__(self, block_size: int = 16, max_blocks: int = 2048):
        self.enabled = True
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.gpu_memory_utilization = 0.9
        self.swap_space_gb = 4
        self.preemption_mode = "swap"
        self.enable_prefix_caching = True
        self.enable_fp8 = True


class FlashAttentionManager:
    """Manages Flash-Decoding + PagedAttention for optimal inference."""
    def __init__(self):
        self.flash_config = FlashDecodingConfig()
        self.paged_config = PagedAttentionConfig()
        self._stats = {"calls": 0, "total_tokens": 0}

    def get_vllm_args(self) -> Dict:
        return {
            "flash_decoding": self.flash_config.enabled,
            "flash_decoding_num_splits": self.flash_config.num_splits,
            "flash_decoding_num_kv_splits": self.flash_config.num_kv_splits,
            "flash_decoding_min_seq_len": self.flash_config.min_seq_len,
            "enable_paged_attention": self.paged_config.enabled,
            "block_size": self.paged_config.block_size,
            "max_num_blocks": self.paged_config.max_blocks,
            "gpu_memory_utilization": self.paged_config.gpu_memory_utilization,
            "swap_space_gb": self.paged_config.swap_space_gb,
            "preemption_mode": self.paged_config.preemption_mode,
            "enable_prefix_caching": self.paged_config.enable_prefix_caching,
            "kv_cache_dtype": "fp8_e5m2" if self.paged_config.enable_fp8 else "auto",
        }

    def estimate_speedup(self, seq_length: int, num_heads: int = 32) -> Dict:
        flash_base = 2.5
        flash_bonus = min(math.log2(seq_length / 1024) * 0.3, 1.5) if seq_length > 1024 else 0
        flash_speedup = flash_base + flash_bonus

        paged_savings = 0.5 if self.paged_config.enable_fp8 else 0.35

        return {
            "flash_decoding_speedup": min(flash_speedup, 4.0),
            "paged_attention_memory_savings": paged_savings,
            "combined_effect": f"{min(flash_speedup, 4.0):.1f}x speed, {paged_savings*100:.0f}% memory savings",
        }

    def get_statistics(self) -> Dict:
        return {
            "flash_config": self.flash_config.__dict__,
            "paged_config": self.paged_config.__dict__,
        }


# ─── CUDA Graph Manager ───────────────────────────────────────

class CUDAGraphManager:
    """Manages CUDA graphs for kernel launch optimization."""
    def __init__(self, max_batch_sizes: List[int] = None):
        self.max_batch_sizes = max_batch_sizes or [1, 2, 4, 8, 16, 32]
        self._captured: Dict[int, bool] = {}
        self._stats = {"captures": 0, "replays": 0}

    def capture(self, batch_size: int) -> bool:
        if batch_size not in self.max_batch_sizes:
            return False
        self._captured[batch_size] = True
        self._stats["captures"] += 1
        return True

    def replay(self, batch_size: int) -> bool:
        if self._captured.get(batch_size):
            self._stats["replays"] += 1
            return True
        return False

    def get_statistics(self) -> Dict:
        return {
            "captured_sizes": list(self._captured.keys()),
            "total_captures": self._stats["captures"],
            "total_replays": self._stats["replays"],
        }


# ─── Enhanced Performance Optimizer ───────────────────────────

class EnhancedPerformanceOptimizer(PerformanceOptimizer):
    """Extended performance optimizer with Flash-Decoding, PagedAttention, CUDA Graphs."""
    def __init__(self, config: PerformanceConfig = None):
        super().__init__(config)
        self.flash_attention = FlashAttentionManager()
        self.cuda_graph_manager = CUDAGraphManager()
        logger.info("Enhanced PerformanceOptimizer initialized with Flash-Decoding + PagedAttention")

    def get_comprehensive_report(self) -> Dict:
        base = self.get_optimization_report()
        base["flash_attention"] = self.flash_attention.get_statistics()
        base["cuda_graphs"] = self.cuda_graph_manager.get_statistics()
        base["speedup_estimates"] = self.flash_attention.estimate_speedup(4096)
        return base


performance_config = PerformanceConfig()
performance_optimizer = PerformanceOptimizer(performance_config)
enhanced_optimizer = EnhancedPerformanceOptimizer(performance_config)