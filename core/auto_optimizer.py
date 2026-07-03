"""
MYTHOS AI v4.0 - Auto Optimizer
Runtime benchmark, auto-tuning, and performance optimization pipeline
"""

import os, time, json, gc, threading, logging, statistics
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime

from core import config_v4 as config

logger = logging.getLogger(__name__)

@dataclass
class BenchmarkResult:
    timestamp: float = 0.0
    task_type: str = ""
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    total_tokens: int = 0
    backend: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    batch_size: int = 1
    success: bool = True

@dataclass
class OptimizationSuggestion:
    parameter: str = ""
    current_value: Any = None
    suggested_value: Any = None
    expected_improvement: float = 0.0
    confidence: float = 0.0
    reason: str = ""

class AutoOptimizer:
    def __init__(self) -> None:
        self._benchmarks: List[BenchmarkResult] = []
        self._lock = threading.Lock()
        self._best_params: Dict[str, Any] = {}
        self._optimization_history: List[Dict] = []
        self._running = False
        self._warmup_done = False
        self._profile_dir = os.path.join(config.DATA_DIR, "profiles")
        os.makedirs(self._profile_dir, exist_ok=True)

    def warmup(self, engine=None):
        if self._warmup_done:
            return
        if engine and hasattr(engine, 'backend') and engine.backend.model:
            try:
                engine.backend.chat([
                    {"role": "user", "content": "Olá, teste rápido de warmup."}
                ], max_tokens=20, temperature=0.5)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        self._warmup_done = True
        logger.info("Warmup complete")

    def run_benchmark(self, engine, task_type: str = "general",
                      n_runs: int = 3) -> BenchmarkResult:
        prompts = {
            "general": "Explique o que é inteligência artificial.",
            "coding": "Escreva uma função Python que calcula Fibonacci.",
            "creative": "Crie uma história curta sobre um robô.",
            "analysis": "Analise os prós e contras de usar Python vs JavaScript.",
            "reasoning": "Se 3 gatos pegam 3 ratos em 3 minutos, quantos gatos pegam 100 ratos em 100 minutos?",
            "quick": "Olá, tudo bem?",
        }

        prompt = prompts.get(task_type, prompts["general"])
        latencies = []
        tps_list = []
        total_tokens = 0

        for _ in range(n_runs):
            try:
                start = time.perf_counter()
                result = engine.generate(prompt, max_tokens=200)
                elapsed = time.perf_counter() - start
                if result.success:
                    latencies.append(elapsed * 1000)
                    tps_list.append(result.tokens_per_second)
                    total_tokens = result.total_tokens
            except Exception as e:
                logger.warning(f"Benchmark run failed: {e}")

        result = BenchmarkResult(
            timestamp=time.time(),
            task_type=task_type,
            latency_ms=statistics.median(latencies) if latencies else 0,
            tokens_per_second=statistics.median(tps_list) if tps_list else 0,
            total_tokens=total_tokens,
            backend=engine.backend.__class__.__name__ if hasattr(engine, 'backend') else "unknown",
            temperature=config.MODEL_TEMPERATURE,
            max_tokens=200,
            success=len(latencies) > 0,
        )

        with self._lock:
            self._benchmarks.append(result)

        logger.info(f"Benchmark [{task_type}]: {result.latency_ms:.1f}ms, {result.tokens_per_second:.1f} t/s")
        return result

    def full_benchmark(self, engine) -> Dict[str, BenchmarkResult]:
        results = {}
        for task_type in ["quick", "general", "coding", "creative", "analysis", "reasoning"]:
            results[task_type] = self.run_benchmark(engine, task_type, n_runs=2)
        self._save_profile(results)
        return results

    def analyze_parameters(self) -> List[OptimizationSuggestion]:
        suggestions = []
        with self._lock:
            if not self._benchmarks:
                return suggestions

            avg_tps = statistics.median(
                [b.tokens_per_second for b in self._benchmarks if b.tokens_per_second > 0]
            ) if any(b.tokens_per_second > 0 for b in self._benchmarks) else 0

            # Temperature tuning
            suggestions.append(OptimizationSuggestion(
                parameter="MODEL_TEMPERATURE",
                current_value=0.7,
                suggested_value=0.5 if avg_tps < 10 else 0.7,
                expected_improvement=15.0 if avg_tps < 10 else 0.0,
                confidence=0.6,
                reason="Lower temperature improves speed for slow inference",
            ))

            # Max tokens tuning
            suggestions.append(OptimizationSuggestion(
                parameter="MODEL_MAX_TOKENS",
                current_value=2048,
                suggested_value=1024 if avg_tps < 5 else 4096,
                expected_improvement=20.0 if avg_tps < 5 else 10.0,
                confidence=0.7,
                reason="Shorter generations for slow models",
            ))

            # Thread tuning
            cpu_count = os.cpu_count() or 4
            suggested_threads = min(cpu_count, max(2, cpu_count // 2))
            if config.MODEL_THREADS != suggested_threads:
                suggestions.append(OptimizationSuggestion(
                    parameter="MODEL_THREADS",
                    current_value=config.MODEL_THREADS,
                    suggested_value=suggested_threads,
                    expected_improvement=10.0,
                    confidence=0.5,
                    reason=f"Optimal thread count for {cpu_count} cores",
                ))

            # GPU layers tuning
            if avg_tps < 5:
                suggestions.append(OptimizationSuggestion(
                    parameter="MODEL_GPU_LAYERS",
                    current_value=-1,
                    suggested_value=-1,
                    expected_improvement=50.0,
                    confidence=0.8,
                    reason="GPU acceleration strongly recommended for current throughput",
                ))

            # Context size tuning
            suggestions.append(OptimizationSuggestion(
                parameter="MODEL_CONTEXT_SIZE",
                current_value=config.MODEL_CONTEXT_SIZE,
                suggested_value=min(config.MODEL_CONTEXT_SIZE, 8192) if avg_tps < 5 else config.MODEL_CONTEXT_SIZE,
                expected_improvement=30.0 if avg_tps < 5 else 0.0,
                confidence=0.6,
                reason="Smaller context reduces memory pressure",
            ))

        return suggestions

    def apply_suggestions(self, suggestions: List[OptimizationSuggestion]) -> int:
        applied = 0
        for s in suggestions:
            if hasattr(config, s.parameter) and s.confidence >= 0.5:
                setattr(config, s.parameter, s.suggested_value)
                self._optimization_history.append({
                    "timestamp": time.time(),
                    "parameter": s.parameter,
                    "from": s.current_value,
                    "to": s.suggested_value,
                    "reason": s.reason,
                })
                applied += 1
                logger.info(f"Auto-optimized {s.parameter}: {s.current_value} -> {s.suggested_value}")
        return applied

    def _save_profile(self, results: Dict[str, BenchmarkResult]):
        path = os.path.join(self._profile_dir, f"benchmark_{int(time.time())}.json")
        data = {
            "timestamp": time.time(),
            "results": {
                k: {
                    "latency_ms": v.latency_ms,
                    "tokens_per_second": v.tokens_per_second,
                    "total_tokens": v.total_tokens,
                    "backend": v.backend,
                    "success": v.success,
                }
                for k, v in results.items()
            },
            "config_snapshot": {
                "MODEL_THREADS": config.MODEL_THREADS,
                "MODEL_CONTEXT_SIZE": config.MODEL_CONTEXT_SIZE,
                "MODEL_GPU_LAYERS": config.MODEL_GPU_LAYERS,
                "MODEL_TEMPERATURE": config.MODEL_TEMPERATURE,
                "MODEL_MAX_TOKENS": config.MODEL_MAX_TOKENS,
                "SPECULATIVE_DECODING_ENABLED": config.SPECULATIVE_DECODING_ENABLED,
                "INFERENCE_BACKEND": config.INFERENCE_BACKEND,
            },
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save profile: {e}")

    def get_optimization_history(self) -> List[Dict]:
        return list(self._optimization_history)

    def get_benchmark_summary(self) -> Dict:
        with self._lock:
            if not self._benchmarks:
                return {"status": "no_data"}
            avg_latency = statistics.median(b.latency_ms for b in self._benchmarks if b.latency_ms > 0)
            avg_tps = statistics.median(b.tokens_per_second for b in self._benchmarks if b.tokens_per_second > 0)
            return {
                "total_benchmarks": len(self._benchmarks),
                "avg_latency_ms": round(avg_latency, 1),
                "avg_tokens_per_second": round(avg_tps, 1),
                "optimizations_applied": len(self._optimization_history),
                "last_optimization": self._optimization_history[-1]["timestamp"] if self._optimization_history else None,
            }

    def auto_tune(self, engine) -> Dict:
        if not engine.loaded:
            return {"error": "No model loaded"}
        logger.info("Starting auto-tune pipeline...")
        results = self.full_benchmark(engine)
        suggestions = self.analyze_parameters()
        applied = self.apply_suggestions(suggestions)
        return {
            "benchmark_results": {k: {"latency_ms": v.latency_ms, "tps": v.tokens_per_second} for k, v in results.items()},
            "suggestions": [{"param": s.parameter, "from": s.current_value, "to": s.suggested_value, "reason": s.reason} for s in suggestions],
            "applied": applied,
            "summary": self.get_benchmark_summary(),
        }


auto_optimizer = AutoOptimizer()