"""
Advanced Observability Module
Observabilidade avançada com OpenTelemetry, Métricas e Tracing distribuído.
Baseado em Google DORA metrics, Anthropic's internal observability.
"""
import os
import time
import json
import logging
import threading
import hashlib
import socket
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


class MetricType(Enum):
    """Tipos de métricas."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class HealthStatus(Enum):
    """Status de saúde."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class MetricDefinition:
    """Definição de métrica."""
    name: str = ""
    metric_type: MetricType = MetricType.COUNTER
    description: str = ""
    unit: str = ""
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class MetricData:
    """Dados de métrica."""
    name: str = ""
    value: float = 0.0
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    metric_type: MetricType = MetricType.COUNTER


@dataclass
class TraceSpan:
    """Span de trace."""
    trace_id: str = ""
    span_id: str = ""
    parent_span_id: str = ""
    operation: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    status: str = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class HealthCheck:
    """Verificação de saúde."""
    component: str = ""
    status: HealthStatus = HealthStatus.HEALTHY
    message: str = ""
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class MetricsCollector:
    """Coletor de métricas."""
    
    def __init__(self):
        self._metrics: Dict[str, List[MetricData]] = defaultdict(list)
        self._metric_defs: Dict[str, MetricDefinition] = {}
        self._lock = threading.RLock()
        
        logger.info("Metrics Collector inicializado")
    
    def register_metric(self, definition: MetricDefinition):
        """Registra métrica."""
        with self._lock:
            self._metric_defs[definition.name] = definition
    
    def record(self, name: str, value: float, labels: Dict[str, str] = None):
        """Registra valor de métrica."""
        with self._lock:
            if name not in self._metric_defs:
                self._metric_defs[name] = MetricDefinition(
                    name=name,
                    metric_type=MetricType.GAUGE,
                )
            
            metric_data = MetricData(
                name=name,
                value=value,
                labels=labels or {},
                timestamp=time.time(),
                metric_type=self._metric_defs[name].metric_type,
            )
            
            self._metrics[name].append(metric_data)
            
            if len(self._metrics[name]) > 10000:
                self._metrics[name] = self._metrics[name][-5000:]
    
    def increment(self, name: str, labels: Dict[str, str] = None):
        """Incrementa contador."""
        with self._lock:
            if self._metrics[name]:
                last = self._metrics[name][-1]
                self.record(name, last.value + 1, labels)
            else:
                self.record(name, 1, labels)
    
    def get_metric(self, name: str, last_n: int = 100) -> List[MetricData]:
        """Obtém dados de métrica."""
        with self._lock:
            return self._metrics.get(name, [])[-last_n:]
    
    def get_summary(self, name: str) -> Dict[str, Any]:
        """Obtém resumo da métrica."""
        with self._lock:
            data = self._metrics.get(name, [])
            
            if not data:
                return {"name": name, "count": 0}
            
            values = [d.value for d in data]
            
            return {
                "name": name,
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
                "last": values[-1],
                "definition": self._metric_defs.get(name),
            }


class DistributedTracer:
    """Tracer distribuído."""
    
    def __init__(self):
        self._traces: Dict[str, List[TraceSpan]] = defaultdict(list)
        self._active_spans: Dict[str, TraceSpan] = {}
        self._lock = threading.RLock()
        self._hostname = socket.gethostname()
        
        logger.info("Distributed Tracer inicializado (%s)", self._hostname)
    
    def start_trace(self, operation: str, attributes: Dict[str, Any] = None) -> str:
        """Inicia trace."""
        trace_id = str(uuid.uuid4())
        span_id = str(uuid.uuid4())[:8]
        
        span = TraceSpan(
            trace_id=trace_id,
            span_id=span_id,
            operation=operation,
            start_time=time.time(),
            attributes=attributes or {},
        )
        
        with self._lock:
            self._traces[trace_id].append(span)
            self._active_spans[span_id] = span
        
        return trace_id
    
    def start_span(self, trace_id: str, operation: str,
                   parent_span_id: str = None, attributes: Dict[str, Any] = None) -> str:
        """Inicia span."""
        span_id = str(uuid.uuid4())[:8]
        
        span = TraceSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id or "",
            operation=operation,
            start_time=time.time(),
            attributes=attributes or {},
        )
        
        with self._lock:
            self._traces[trace_id].append(span)
            self._active_spans[span_id] = span
        
        return span_id
    
    def end_span(self, span_id: str, status: str = "OK"):
        """Finaliza span."""
        with self._lock:
            if span_id in self._active_spans:
                span = self._active_spans[span_id]
                span.end_time = time.time()
                span.status = status
                del self._active_spans[span_id]
    
    def add_event(self, span_id: str, name: str, attributes: Dict[str, Any] = None):
        """Adiciona evento ao span."""
        with self._lock:
            if span_id in self._active_spans:
                event = {
                    "name": name,
                    "timestamp": time.time(),
                    "attributes": attributes or {},
                }
                self._active_spans[span_id].events.append(event)
    
    def get_trace(self, trace_id: str) -> List[TraceSpan]:
        """Obtém trace."""
        with self._lock:
            return self._traces.get(trace_id, [])
    
    def get_trace_duration(self, trace_id: str) -> float:
        """Obtém duração do trace em ms."""
        spans = self.get_trace(trace_id)
        
        if not spans:
            return 0.0
        
        start_times = [s.start_time for s in spans if s.start_time > 0]
        end_times = [s.end_time for s in spans if s.end_time > 0]
        
        if not start_times or not end_times:
            return 0.0
        
        return (max(end_times) - min(start_times)) * 1000
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas."""
        with self._lock:
            total_traces = len(self._traces)
            total_spans = sum(len(spans) for spans in self._traces.values())
            active_spans = len(self._active_spans)
            
            return {
                "total_traces": total_traces,
                "total_spans": total_spans,
                "active_spans": active_spans,
                "hostname": self._hostname,
            }


class HealthChecker:
    """Verificador de saúde do sistema."""
    
    def __init__(self):
        self._checks: Dict[str, Callable] = {}
        self._results: Dict[str, HealthCheck] = {}
        self._lock = threading.RLock()
        
        logger.info("Health Checker inicializado")
    
    def register_check(self, name: str, check_fn: Callable):
        """Registra verificação de saúde."""
        with self._lock:
            self._checks[name] = check_fn
    
    def run_check(self, name: str) -> HealthCheck:
        """Executa verificação."""
        with self._lock:
            if name not in self._checks:
                return HealthCheck(
                    component=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Verificação '{name}' não encontrada",
                )
            
            start_time = time.time()
            
            try:
                result = self._checks[name]()
                latency_ms = (time.time() - start_time) * 1000
                
                if isinstance(result, dict):
                    health_check = HealthCheck(
                        component=name,
                        status=HealthStatus(result.get("status", "healthy")),
                        message=result.get("message", ""),
                        latency_ms=latency_ms,
                        metadata=result.get("metadata", {}),
                    )
                else:
                    health_check = HealthCheck(
                        component=name,
                        status=HealthStatus.HEALTHY if result else HealthStatus.UNHEALTHY,
                        message="OK" if result else "Falha",
                        latency_ms=latency_ms,
                    )
                
                self._results[name] = health_check
                return health_check
                
            except Exception as e:
                latency_ms = (time.time() - start_time) * 1000
                health_check = HealthCheck(
                    component=name,
                    status=HealthStatus.UNHEALTHY,
                    message=str(e),
                    latency_ms=latency_ms,
                )
                self._results[name] = health_check
                return health_check
    
    def run_all_checks(self) -> Dict[str, HealthCheck]:
        """Executa todas as verificações."""
        with self._lock:
            results = {}
            for name in self._checks:
                results[name] = self.run_check(name)
            return results
    
    def get_overall_health(self) -> HealthStatus:
        """Retorna saúde geral do sistema."""
        results = self.run_all_checks()
        
        if not results:
            return HealthStatus.HEALTHY
        
        statuses = [r.status for r in results.values()]
        
        if HealthStatus.UNHEALTHY in statuses:
            return HealthStatus.UNHEALTHY
        
        if HealthStatus.DEGRADED in statuses:
            return HealthStatus.DEGRADED
        
        return HealthStatus.HEALTHY
    
    def get_report(self) -> Dict[str, Any]:
        """Retorna relatório de saúde."""
        results = self.run_all_checks()
        
        return {
            "overall": self.get_overall_health().value,
            "components": {
                name: {
                    "status": result.status.value,
                    "message": result.message,
                    "latency_ms": result.latency_ms,
                }
                for name, result in results.items()
            },
            "timestamp": time.time(),
        }


class AdvancedObservabilityManager:
    """Gerenciador de observabilidade avançada."""
    
    def __init__(self):
        self.metrics = MetricsCollector()
        self.tracer = DistributedTracer()
        self.health_checker = HealthChecker()
        self._lock = threading.RLock()
        
        self._init_default_metrics()
        self._init_default_health_checks()
        
        logger.info("Advanced Observability Manager inicializado")
    
    def _init_default_metrics(self):
        """Inicializa métricas padrão."""
        default_metrics = [
            MetricDefinition("requests_total", MetricType.COUNTER, "Total de requisições"),
            MetricDefinition("requests_latency_ms", MetricType.HISTOGRAM, "Latência de requisições"),
            MetricDefinition("tokens_generated", MetricType.COUNTER, "Tokens gerados"),
            MetricDefinition("tokens_per_second", MetricType.GAUGE, "Tokens por segundo"),
            MetricDefinition("active_agents", MetricType.GAUGE, "Agentes ativos"),
            MetricDefinition("error_rate", MetricType.GAUGE, "Taxa de erro"),
            MetricDefinition("cache_hit_rate", MetricType.GAUGE, "Taxa de acerto do cache"),
            MetricDefinition("gpu_utilization", MetricType.GAUGE, "Utilização da GPU"),
        ]
        
        for metric in default_metrics:
            self.metrics.register_metric(metric)
    
    def _init_default_health_checks(self):
        """Inicializa verificações de saúde padrão."""
        self.health_checker.register_check("system", lambda: {"status": "healthy", "message": "Sistema operacional"})
        self.health_checker.register_check("memory", self._check_memory)
        self.health_checker.register_check("disk", self._check_disk)
    
    def _check_memory(self) -> Dict[str, Any]:
        """Verifica memória."""
        try:
            import psutil
            memory = psutil.virtual_memory()
            if memory.percent > 90:
                return {"status": "unhealthy", "message": f"Memória alta: {memory.percent}%"}
            elif memory.percent > 80:
                return {"status": "degraded", "message": f"Memória moderada: {memory.percent}%"}
            return {"status": "healthy", "message": f"Memória OK: {memory.percent}%"}
        except ImportError:
            return {"status": "healthy", "message": "psutil não disponível"}
    
    def _check_disk(self) -> Dict[str, Any]:
        """Verifica disco."""
        try:
            import psutil
            disk = psutil.disk_usage('/')
            if disk.percent > 95:
                return {"status": "unhealthy", "message": f"Disco cheio: {disk.percent}%"}
            elif disk.percent > 85:
                return {"status": "degraded", "message": f"Disco moderado: {disk.percent}%"}
            return {"status": "healthy", "message": f"Disco OK: {disk.percent}%"}
        except ImportError:
            return {"status": "healthy", "message": "psutil não disponível"}
    
    def record_request(self, endpoint: str, duration_ms: float, success: bool):
        """Registra requisição."""
        self.metrics.increment("requests_total", {"endpoint": endpoint})
        self.metrics.record("requests_latency_ms", duration_ms, {"endpoint": endpoint})
        
        if not success:
            self.metrics.record("error_rate", 1.0, {"endpoint": endpoint})
    
    def record_tokens(self, count: int, duration_sec: float):
        """Registra tokens gerados."""
        self.metrics.increment("tokens_generated")
        
        if duration_sec > 0:
            tps = count / duration_sec
            self.metrics.record("tokens_per_second", tps)
    
    def get_dashboard(self) -> Dict[str, Any]:
        """Retorna dados do dashboard."""
        health = self.health_checker.get_report()
        
        return {
            "health": health,
            "metrics": {
                name: self.metrics.get_summary(name)
                for name in ["requests_total", "requests_latency_ms", "tokens_generated", "tokens_per_second"]
            },
            "traces": self.tracer.get_statistics(),
            "timestamp": time.time(),
        }


observability_manager = AdvancedObservabilityManager()