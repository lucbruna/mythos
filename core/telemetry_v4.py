"""
MYTHOS AI v4.0 - Telemetry & Monitoring
Prometheus metrics, OpenTelemetry tracing, and performance tracking
"""
import os, time, json, threading, logging
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from core import config_v4 as config

logger = logging.getLogger(__name__)

# OpenTelemetry support (optional)
try:
    from opentelemetry import trace, metrics
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader, ConsoleMetricExporter
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.trace import Status, StatusCode
    OPENTELEMETRY_AVAILABLE = True
except ImportError:
    OPENTELEMETRY_AVAILABLE = False
    logger.debug("OpenTelemetry não disponível")

@dataclass
class TraceSpan:
    name: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None
    span_id: str = ""
    children: List['TraceSpan'] = field(default_factory=list)
    status: str = "ok"
    error: str = ""


class MetricsRegistry:
    _metrics: Dict[str, Any] = {}
    _lock = threading.Lock()
    _counters: Dict[str, int] = defaultdict(int)
    _gauges: Dict[str, float] = {}
    _histograms: Dict[str, List[float]] = defaultdict(list)
    _timers: Dict[str, List[float]] = defaultdict(list)

    @classmethod
    def increment(cls, name: str, value: int = 1):
        with cls._lock:
            cls._counters[name] += value

    @classmethod
    def gauge(cls, name: str, value: float):
        with cls._lock:
            cls._gauges[name] = value

    @classmethod
    def observe(cls, name: str, value: float):
        with cls._lock:
            cls._histograms[name].append(value)
            if len(cls._histograms[name]) > 1000:
                cls._histograms[name] = cls._histograms[name][-1000:]

    @classmethod
    def time(cls, name: str) -> 'TimerContext':
        return TimerContext(name)

    @classmethod
    def get_metrics(cls) -> Dict:
        with cls._lock:
            return {
                "counters": dict(cls._counters),
                "gauges": dict(cls._gauges),
                "histograms": {
                    k: {
                        "count": len(v),
                        "min": min(v) if v else 0,
                        "max": max(v) if v else 0,
                        "avg": sum(v) / len(v) if v else 0,
                        "p50": sorted(v)[len(v) // 2] if v else 0,
                        "p95": sorted(v)[int(len(v) * 0.95)] if v else 0,
                        "p99": sorted(v)[int(len(v) * 0.99)] if v else 0,
                    }
                    for k, v in cls._histograms.items()
                },
                "timers": {
                    k: {
                        "count": len(v),
                        "avg": sum(v) / len(v) if v else 0,
                    }
                    for k, v in cls._timers.items()
                },
            }


class TimerContext:
    def __init__(self, name: str):
        self.name = name
        self.start = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = (time.perf_counter() - self.start) * 1000
        MetricsRegistry.observe(f"timer.{self.name}", elapsed)


class Tracer:
    _traces: List[TraceSpan] = []
    _lock = threading.Lock()
    _active_spans: Dict[str, TraceSpan] = {}
    _sample_rate: float = config.TELEMETRY_SAMPLE_RATE

    @classmethod
    def start_span(cls, name: str, attributes: Dict = None,
                   parent_id: str = None) -> TraceSpan:
        import uuid
        span = TraceSpan(
            name=name,
            start_time=time.time(),
            span_id=uuid.uuid4().hex[:16],
            attributes=attributes or {},
            parent_id=parent_id,
        )
        with cls._lock:
            cls._active_spans[span.span_id] = span
        return span

    @classmethod
    def end_span(cls, span: TraceSpan, status: str = "ok", error: str = ""):
        span.end_time = time.time()
        span.status = status
        span.error = error
        with cls._lock:
            if span.parent_id and span.parent_id in cls._active_spans:
                parent = cls._active_spans[span.parent_id]
                parent.children.append(span)
            cls._traces.append(span)
            cls._active_spans.pop(span.span_id, None)
            if len(cls._traces) > 10000:
                cls._traces = cls._traces[-5000:]

    @classmethod
    def trace(cls, name: str, attributes: Dict = None):
        return TraceContext(name, attributes)

    @classmethod
    def get_traces(cls, limit: int = 100) -> List[Dict]:
        with cls._lock:
            recent = cls._traces[-limit:]
            return [
                {
                    "name": t.name,
                    "duration_ms": (t.end_time - t.start_time) * 1000 if t.end_time else 0,
                    "status": t.status,
                    "attributes": t.attributes,
                    "children": len(t.children),
                }
                for t in recent
            ]


class TraceContext:
    def __init__(self, name: str, attributes: Dict = None):
        self.span = Tracer.start_span(name, attributes)

    def __enter__(self):
        return self.span

    def __exit__(self, *args):
        status = "error" if args[0] is not None else "ok"
        error = str(args[1]) if args[1] else ""
        Tracer.end_span(self.span, status, error)


class TelemetrySystem:
    def __init__(self):
        self._enabled = config.TELEMETRY_ENABLED
        self._callbacks: Dict[str, List[Callable]] = defaultdict(list)
        self._prometheus_enabled = config.TELEMETRY_BACKEND == "prometheus"
        self._otel_enabled = config.TELEMETRY_BACKEND == "otel"
        self._prom_server = None
        self._lock = threading.Lock()

    def record_llm_call(self, model: str, latency_ms: float,
                        tokens_in: int, tokens_out: int, success: bool):
        if not self._enabled:
            return
        MetricsRegistry.increment("llm.calls.total")
        if success:
            MetricsRegistry.increment("llm.calls.success")
        else:
            MetricsRegistry.increment("llm.calls.error")
        MetricsRegistry.observe("llm.latency_ms", latency_ms)
        MetricsRegistry.observe("llm.tokens_in", tokens_in)
        MetricsRegistry.observe("llm.tokens_out", tokens_out)
        MetricsRegistry.gauge("llm.model_active", 1)
        self._notify("llm_call", locals())

    def record_agent_call(self, agent: str, action: str,
                          duration_ms: float, success: bool):
        if not self._enabled:
            return
        MetricsRegistry.increment(f"agent.{agent}.calls")
        MetricsRegistry.observe(f"agent.{agent}.duration_ms", duration_ms)
        if success:
            MetricsRegistry.increment(f"agent.{agent}.success")
        else:
            MetricsRegistry.increment(f"agent.{agent}.error")

    def record_tool_call(self, tool: str, duration_ms: float, success: bool):
        if not self._enabled:
            return
        MetricsRegistry.increment(f"tool.{tool}.calls")
        MetricsRegistry.observe(f"tool.{tool}.duration_ms", duration_ms)
        if success:
            MetricsRegistry.increment(f"tool.{tool}.success")
        else:
            MetricsRegistry.increment(f"tool.{tool}.error")

    def record_rag_query(self, latency_ms: float, results: int, sources: List[str]):
        if not self._enabled:
            return
        MetricsRegistry.observe("rag.latency_ms", latency_ms)
        MetricsRegistry.observe("rag.results_count", results)
        MetricsRegistry.gauge("rag.sources_count", len(sources))

    def start_prometheus_server(self):
        if not self._prometheus_enabled:
            return
        try:
            from prometheus_client import start_http_server
            port = config.TELEMETRY_PROMETHEUS_PORT
            start_http_server(port)
            logger.info(f"Prometheus metrics server started on port {port}")
        except Exception as e:
            logger.warning(f"Failed to start Prometheus: {e}")

    def on_event(self, event: str, callback: Callable):
        with self._lock:
            self._callbacks[event].append(callback)

    def _notify(self, event: str, data: Dict):
        with self._lock:
            for cb in self._callbacks.get(event, []):
                try:
                    cb(data)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

    def get_report(self) -> Dict:
        return {
            "enabled": self._enabled,
            "metrics": MetricsRegistry.get_metrics(),
            "traces": Tracer.get_traces(20),
            "prometheus": self._prometheus_enabled,
            "otel": self._otel_enabled,
        }


class OpenTelemetryIntegration:
    """Integração com OpenTelemetry para tracing e métricas distribuídas."""
    
    def __init__(self, service_name: str = "mythos-ai", endpoint: str = None):
        self.service_name = service_name
        self.endpoint = endpoint or os.environ.get("OTEL_ENDPOINT", "localhost:4317")
        self._tracer = None
        self._meter = None
        self._initialized = False
        self._lock = threading.Lock()
        
        if OPENTELEMETRY_AVAILABLE:
            self._init_opentelemetry()
    
    def _init_opentelemetry(self):
        """Inicializa OpenTelemetry."""
        try:
            resource = Resource.create({
                "service.name": self.service_name,
                "service.version": "4.0.0",
                "service.instance.id": os.environ.get("HOSTNAME", "local"),
            })
            
            trace_provider = TracerProvider(resource=resource)
            
            console_exporter = ConsoleSpanExporter()
            span_processor = BatchSpanProcessor(console_exporter)
            trace_provider.add_span_processor(span_processor)
            
            trace.set_tracer_provider(trace_provider)
            self._tracer = trace.get_tracer(self.service_name)
            
            console_metric_exporter = ConsoleMetricExporter()
            metric_reader = PeriodicExportingMetricReader(
                console_metric_exporter,
                export_interval_millis=30000,
            )
            meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
            metrics.set_meter_provider(meter_provider)
            self._meter = metrics.get_meter(self.service_name)
            
            self._initialized = True
            logger.info("OpenTelemetry inicializado com sucesso (console only)")
            
        except Exception as e:
            logger.error("Erro ao inicializar OpenTelemetry: %s", str(e))
    
    def start_span(self, name: str, attributes: Dict[str, Any] = None) -> Optional[Any]:
        """Inicia um span OpenTelemetry."""
        if not self._initialized or not self._tracer:
            return None
        
        try:
            span = self._tracer.start_span(
                name,
                attributes=attributes or {},
            )
            return span
        except Exception as e:
            logger.debug("Erro ao iniciar span: %s", str(e))
            return None
    
    def end_span(self, span, status: str = "ok", error: str = ""):
        """Finaliza um span OpenTelemetry."""
        if not span:
            return
        
        try:
            if status == "error":
                span.set_status(Status(StatusCode.ERROR, error))
            else:
                span.set_status(Status(StatusCode.OK))
            
            span.end()
        except Exception as e:
            logger.debug("Erro ao finalizar span: %s", str(e))
    
    def record_metric(self, name: str, value: float, attributes: Dict[str, str] = None):
        """Registra uma métrica OpenTelemetry."""
        if not self._initialized or not self._meter:
            return
        
        try:
            counter = self._meter.create_counter(
                name,
                description=f"Métrica {name}",
                unit="1",
            )
            counter.add(value, attributes or {})
        except Exception as e:
            logger.debug("Erro ao registrar métrica: %s", str(e))
    
    def create_counter(self, name: str, description: str = "", unit: str = "1"):
        """Cria um counter OpenTelemetry."""
        if not self._initialized or not self._meter:
            return None
        
        try:
            return self._meter.create_counter(name, description=description, unit=unit)
        except Exception as e:
            logger.debug("Erro ao criar counter: %s", str(e))
            return None
    
    def create_histogram(self, name: str, description: str = "", unit: str = "ms"):
        """Cria um histogram OpenTelemetry."""
        if not self._initialized or not self._meter:
            return None
        
        try:
            return self._meter.create_histogram(name, description=description, unit=unit)
        except Exception as e:
            logger.debug("Erro ao criar histogram: %s", str(e))
            return None
    
    def create_gauge(self, name: str, description: str = "", unit: str = "1"):
        """Cria um gauge OpenTelemetry."""
        if not self._initialized or not self._meter:
            return None
        
        try:
            return self._meter.create_observable_gauge(
                name,
                callbacks=[lambda: self._get_gauge_value(name)],
                description=description,
                unit=unit,
            )
        except Exception as e:
            logger.debug("Erro ao criar gauge: %s", str(e))
            return None
    
    def _get_gauge_value(self, name: str) -> float:
        """Obtém valor do gauge (para callbacks)."""
        return 0.0
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status da integração OpenTelemetry."""
        return {
            "available": OPENTELEMETRY_AVAILABLE,
            "initialized": self._initialized,
            "service_name": self.service_name,
            "endpoint": self.endpoint,
        }


class DistributedTracer:
    """Tracer distribuído para rastreamento de requisições entre serviços."""
    
    def __init__(self, otel_integration: OpenTelemetryIntegration = None):
        self.otel = otel_integration or OpenTelemetryIntegration()
        self._context: Dict[str, Any] = {}
        self._spans: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
    
    def trace_request(self, request_id: str, service: str, operation: str) -> Dict[str, Any]:
        """Inicia rastreamento de uma requisição."""
        span = self.otel.start_span(
            f"{service}.{operation}",
            attributes={
                "request.id": request_id,
                "service.name": service,
                "operation.name": operation,
            }
        )
        
        trace_context = {
            "request_id": request_id,
            "service": service,
            "operation": operation,
            "span": span,
            "start_time": time.time(),
        }
        
        with self._lock:
            self._context[request_id] = trace_context
        
        return trace_context
    
    def finish_request(self, request_id: str, status: str = "ok", error: str = ""):
        """Finaliza rastreamento de uma requisição."""
        with self._lock:
            trace_context = self._context.pop(request_id, None)
        
        if trace_context:
            duration_ms = (time.time() - trace_context["start_time"]) * 1000
            
            self.otel.end_span(
                trace_context["span"],
                status=status,
                error=error,
            )
            
            self.otel.record_metric(
                "request.duration_ms",
                duration_ms,
                attributes={
                    "service": trace_context["service"],
                    "operation": trace_context["operation"],
                    "status": status,
                }
            )
            
            with self._lock:
                self._spans.append({
                    "request_id": request_id,
                    "service": trace_context["service"],
                    "operation": trace_context["operation"],
                    "duration_ms": duration_ms,
                    "status": status,
                    "timestamp": time.time(),
                })
                
                if len(self._spans) > 1000:
                    self._spans = self._spans[-500:]
    
    def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        """Obtém trace de uma requisição."""
        with self._lock:
            return self._context.get(request_id)
    
    def get_recent_traces(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retorna traces recentes."""
        with self._lock:
            return self._spans[-limit:]


class MetricsCollector:
    """Coletor de métricas para dashboards e alertas."""
    
    def __init__(self, otel_integration: OpenTelemetryIntegration = None) -> None:
        self.otel = otel_integration or OpenTelemetryIntegration()
        self._metrics: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._lock = threading.Lock()
    
    def collect(self, name: str, value: float, tags: Dict[str, str] = None):
        """Coleta uma métrica."""
        metric = {
            "name": name,
            "value": value,
            "tags": tags or {},
            "timestamp": time.time(),
        }
        
        with self._lock:
            self._metrics[name].append(metric)
            
            if len(self._metrics[name]) > 10000:
                self._metrics[name] = self._metrics[name][-5000:]
        
        self.otel.record_metric(name, value, tags)
    
    def get_metrics(self, name: str = None, limit: int = 1000) -> List[Dict[str, Any]]:
        """Obtém métricas coletadas."""
        with self._lock:
            if name:
                return self._metrics.get(name, [])[-limit:]
            
            all_metrics = []
            for metrics_list in self._metrics.values():
                all_metrics.extend(metrics_list[-limit:])
            
            all_metrics.sort(key=lambda m: m["timestamp"], reverse=True)
            return all_metrics[:limit]
    
    def get_summary(self, name: str) -> Dict[str, Any]:
        """Retorna resumo de uma métrica."""
        with self._lock:
            metrics_list = self._metrics.get(name, [])
            
            if not metrics_list:
                return {"name": name, "count": 0}
            
            values = [m["value"] for m in metrics_list]
            
            return {
                "name": name,
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
                "sum": sum(values),
            }


otel_integration = OpenTelemetryIntegration()
distributed_tracer = DistributedTracer(otel_integration)
metrics_collector = MetricsCollector(otel_integration)

telemetry = TelemetrySystem()