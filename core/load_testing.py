"""
Load Testing & Benchmarks
Testes de carga e benchmarks para avaliar performance do sistema.
"""
import os
import time
import json
import logging
import threading
import concurrent.futures
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import uuid

logger = logging.getLogger(__name__)


class TestType(Enum):
    """Tipos de teste."""
    LOAD = "load"
    STRESS = "stress"
    SPIKE = "spike"
    SOAK = "soak"
    BENCHMARK = "benchmark"


class MetricType(Enum):
    """Tipos de métricas."""
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    ERROR_RATE = "error_rate"
    CPU_USAGE = "cpu_usage"
    MEMORY_USAGE = "memory_usage"
    GPU_USAGE = "gpu_usage"
    TOKENS_PER_SECOND = "tokens_per_second"


@dataclass
class TestConfig:
    """Configuração de teste."""
    test_type: TestType = TestType.LOAD
    duration_seconds: int = 60
    concurrent_users: int = 10
    requests_per_second: int = 5
    ramp_up_seconds: int = 10
    think_time_ms: int = 1000
    timeout_seconds: int = 30


@dataclass
class TestResult:
    """Resultado de teste."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    test_type: TestType = TestType.LOAD
    start_time: float = 0.0
    end_time: float = 0.0
    duration_seconds: float = 0.0
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    min_latency_ms: float = 0.0
    throughput_rps: float = 0.0
    error_rate: float = 0.0
    metrics: Dict[str, List[float]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class LoadGenerator:
    """Gerador de carga para testes."""
    
    def __init__(self, config: TestConfig = None):
        self.config = config or TestConfig()
        self._lock = threading.RLock()
        
        self._running = False
        self._results: List[TestResult] = []
        
        logger.info("Load Generator inicializado (tipo: %s)", self.config.test_type.value)
    
    def run_test(self, target_func: Callable, config: TestConfig = None) -> TestResult:
        """Executa um teste de carga."""
        config = config or self.config
        
        result = TestResult(
            test_type=config.test_type,
            start_time=time.time(),
        )
        
        self._running = True
        latencies = []
        errors = 0
        
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=config.concurrent_users) as executor:
                futures = []
                
                for i in range(config.concurrent_users):
                    future = executor.submit(self._worker_task, target_func, config, i)
                    futures.append(future)
                
                for future in concurrent.futures.as_completed(futures, timeout=config.duration_seconds):
                    try:
                        worker_result = future.result()
                        latencies.extend(worker_result.get("latencies", []))
                        errors += worker_result.get("errors", 0)
                    except Exception as e:
                        errors += 1
                        logger.error("Erro no worker: %s", str(e))
            
            result.end_time = time.time()
            result.duration_seconds = result.end_time - result.start_time
            result.total_requests = len(latencies) + errors
            result.successful_requests = len(latencies)
            result.failed_requests = errors
            
            if latencies:
                latencies.sort()
                result.avg_latency_ms = sum(latencies) / len(latencies)
                result.p50_latency_ms = latencies[len(latencies) // 2]
                result.p95_latency_ms = latencies[int(len(latencies) * 0.95)]
                result.p99_latency_ms = latencies[int(len(latencies) * 0.99)]
                result.max_latency_ms = max(latencies)
                result.min_latency_ms = min(latencies)
            
            if result.duration_seconds > 0:
                result.throughput_rps = result.successful_requests / result.duration_seconds
            
            result.error_rate = result.failed_requests / result.total_requests if result.total_requests > 0 else 0
            
            with self._lock:
                self._results.append(result)
            
            logger.info(
                "Teste concluído: %d requisições, %.2f req/s, %.2f%% erro",
                result.total_requests,
                result.throughput_rps,
                result.error_rate * 100
            )
            
        except Exception as e:
            logger.error("Erro ao executar teste: %s", str(e))
            result.end_time = time.time()
            result.duration_seconds = result.end_time - result.start_time
        
        self._running = False
        return result
    
    def _worker_task(self, target_func: Callable, config: TestConfig, worker_id: int) -> Dict[str, Any]:
        """Tarefa do worker para teste de carga."""
        latencies = []
        errors = 0
        start_time = time.time()
        
        while time.time() - start_time < config.duration_seconds:
            try:
                request_start = time.time()
                target_func()
                request_time = (time.time() - request_start) * 1000
                latencies.append(request_time)
                
                time.sleep(config.think_time_ms / 1000)
                
            except Exception as e:
                errors += 1
                logger.debug("Erro no worker %d: %s", worker_id, str(e))
        
        return {
            "worker_id": worker_id,
            "latencies": latencies,
            "errors": errors,
        }
    
    def get_results(self) -> List[TestResult]:
        """Retorna resultados dos testes."""
        with self._lock:
            return self._results.copy()


class BenchmarkSuite:
    """Suite de benchmarks para avaliação de performance."""
    
    def __init__(self):
        self._lock = threading.RLock()
        self._benchmarks: Dict[str, Callable] = {}
        self._results: Dict[str, List[Dict[str, Any]]] = {}
        
        logger.info("Benchmark Suite inicializada")
    
    def register_benchmark(self, name: str, func: Callable):
        """Registra um benchmark."""
        with self._lock:
            self._benchmarks[name] = func
            logger.info("Benchmark registrado: %s", name)
    
    def run_benchmark(self, name: str, iterations: int = 100) -> Dict[str, Any]:
        """Executa um benchmark."""
        func = self._benchmarks.get(name)
        if not func:
            return {"error": f"Benchmark não encontrado: {name}"}
        
        latencies = []
        errors = 0
        
        for i in range(iterations):
            try:
                start_time = time.time()
                func()
                latency = (time.time() - start_time) * 1000
                latencies.append(latency)
            except Exception as e:
                errors += 1
                logger.error("Erro no benchmark %s: %s", name, str(e))
        
        if latencies:
            latencies.sort()
            result = {
                "benchmark": name,
                "iterations": iterations,
                "successful": len(latencies),
                "errors": errors,
                "avg_latency_ms": sum(latencies) / len(latencies),
                "p50_latency_ms": latencies[len(latencies) // 2],
                "p95_latency_ms": latencies[int(len(latencies) * 0.95)],
                "p99_latency_ms": latencies[int(len(latencies) * 0.99)],
                "min_latency_ms": min(latencies),
                "max_latency_ms": max(latencies),
                "throughput_per_second": 1000 / (sum(latencies) / len(latencies)) if latencies else 0,
            }
        else:
            result = {
                "benchmark": name,
                "iterations": iterations,
                "successful": 0,
                "errors": errors,
            }
        
        with self._lock:
            if name not in self._results:
                self._results[name] = []
            self._results[name].append(result)
        
        return result
    
    def run_all_benchmarks(self, iterations: int = 100) -> Dict[str, Dict[str, Any]]:
        """Executa todos os benchmarks."""
        results = {}
        
        for name in self._benchmarks:
            results[name] = self.run_benchmark(name, iterations)
        
        return results
    
    def get_comparison(self, benchmark_name: str) -> Dict[str, Any]:
        """Compara resultados de execuções anteriores."""
        results = self._results.get(benchmark_name, [])
        
        if len(results) < 2:
            return {"error": "Dados insuficientes para comparação"}
        
        latest = results[-1]
        previous = results[-2]
        
        comparison = {
            "benchmark": benchmark_name,
            "latest": latest,
            "previous": previous,
            "improvements": {},
        }
        
        metrics = ["avg_latency_ms", "p95_latency_ms", "throughput_per_second"]
        for metric in metrics:
            if metric in latest and metric in previous:
                diff = latest[metric] - previous[metric]
                if previous[metric] != 0:
                    improvement = (diff / previous[metric]) * 100
                    comparison["improvements"][metric] = {
                        "change": diff,
                        "improvement_percent": improvement,
                        "is_improvement": (improvement < 0) if "latency" in metric else (improvement > 0),
                    }
        
        return comparison
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas dos benchmarks."""
        with self._lock:
            return {
                "total_benchmarks": len(self._benchmarks),
                "benchmarks_run": len(self._results),
                "total_runs": sum(len(r) for r in self._results.values()),
            }


class PerformanceProfiler:
    """Profiler de performance para diagnóstico."""
    
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._profiles: Dict[str, List[Dict[str, Any]]] = {}
        
        logger.info("Performance Profiler inicializado")
    
    def profile(self, name: str, func: Callable, *args, **kwargs) -> Dict[str, Any]:
        """Executa uma função com profiling."""
        import cProfile
        import pstats
        import io
        
        profiler = cProfile.Profile()
        profiler.enable()
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            success = True
        except Exception as e:
            result = None
            success = False
            error = str(e)
        
        end_time = time.time()
        profiler.disable()
        
        stream = io.StringIO()
        stats = pstats.Stats(profiler, stream=stream)
        stats.sort_stats('cumulative')
        stats.print_stats(10)
        
        profile_data = {
            "name": name,
            "success": success,
            "duration_ms": (end_time - start_time) * 1000,
            "profile_output": stream.getvalue(),
            "timestamp": time.time(),
        }
        
        if not success:
            profile_data["error"] = error
        
        with self._lock:
            if name not in self._profiles:
                self._profiles[name] = []
            self._profiles[name].append(profile_data)
        
        return profile_data
    
    def get_profiles(self, name: str = None) -> List[Dict[str, Any]]:
        """Retorna perfis de performance."""
        with self._lock:
            if name:
                return self._profiles.get(name, [])
            
            all_profiles = []
            for profiles in self._profiles.values():
                all_profiles.extend(profiles)
            
            return all_profiles


load_generator = LoadGenerator()
benchmark_suite = BenchmarkSuite()
performance_profiler = PerformanceProfiler()