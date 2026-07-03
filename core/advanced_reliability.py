"""
Advanced Reliability Module
Confiabilidade avançada com Circuit Breaker, Retry, Bulkhead e Rate Limiting.
Baseado em Netflix Hystrix, AWS resilience patterns.
"""
import os
import time
import json
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Estados do Circuit Breaker."""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ReliabilityConfig:
    """Configuração de confiabilidade."""
    enable_circuit_breaker: bool = True
    enable_retry: bool = True
    enable_bulkhead: bool = True
    enable_rate_limiting: bool = True
    enable_timeout: bool = True
    
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: int = 30
    circuit_breaker_half_open_max: int = 3
    
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0
    retry_exponential_base: float = 2.0
    
    bulkhead_max_concurrent: int = 10
    bulkhead_timeout: float = 30.0
    
    rate_limit_requests: int = 100
    rate_limit_window: float = 60.0
    
    default_timeout: float = 30.0


@dataclass
class CircuitBreakerState:
    """Estado do Circuit Breaker."""
    name: str = ""
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    last_state_change: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetryState:
    """Estado de Retry."""
    attempt: int = 0
    max_attempts: int = 3
    last_error: str = ""
    total_delay: float = 0.0
    success: bool = False


@dataclass
class BulkheadState:
    """Estado do Bulkhead."""
    name: str = ""
    max_concurrent: int = 10
    current_concurrent: int = 0
    waiting: int = 0
    total_processed: int = 0
    total_rejected: int = 0


class CircuitBreaker:
    """Circuit Breaker pattern."""
    
    def __init__(self, name: str, config: ReliabilityConfig = None):
        self.name = name
        self.config = config or ReliabilityConfig()
        self._state = CircuitBreakerState(name=name)
        self._lock = threading.RLock()
        
        logger.info("Circuit Breaker '%s' inicializado", name)
    
    def can_execute(self) -> bool:
        """Verifica se pode executar."""
        with self._lock:
            if self._state.state == CircuitState.CLOSED:
                return True
            
            if self._state.state == CircuitState.OPEN:
                time_since_failure = time.time() - self._state.last_failure_time
                
                if time_since_failure >= self.config.circuit_breaker_timeout:
                    self._state.state = CircuitState.HALF_OPEN
                    self._state.last_state_change = time.time()
                    logger.info("Circuit Breaker '%s' mudou para HALF_OPEN", self.name)
                    return True
                
                return False
            
            if self._state.state == CircuitState.HALF_OPEN:
                return self._state.success_count < self.config.circuit_breaker_half_open_max
            
            return False
    
    def record_success(self):
        """Registra sucesso."""
        with self._lock:
            self._state.success_count += 1
            
            if self._state.state == CircuitState.HALF_OPEN:
                if self._state.success_count >= self.config.circuit_breaker_half_open_max:
                    self._state.state = CircuitState.CLOSED
                    self._state.failure_count = 0
                    self._state.success_count = 0
                    self._state.last_state_change = time.time()
                    logger.info("Circuit Breaker '%s' mudou para CLOSED", self.name)
            
            elif self._state.state == CircuitState.CLOSED:
                self._state.failure_count = 0
    
    def record_failure(self):
        """Registra falha."""
        with self._lock:
            self._state.failure_count += 1
            self._state.last_failure_time = time.time()
            
            if self._state.state == CircuitState.HALF_OPEN:
                self._state.state = CircuitState.OPEN
                self._state.last_state_change = time.time()
                logger.warning("Circuit Breaker '%s' mudou para OPEN (meio-aberto falhou)", self.name)
            
            elif self._state.state == CircuitState.CLOSED:
                if self._state.failure_count >= self.config.circuit_breaker_threshold:
                    self._state.state = CircuitState.OPEN
                    self._state.last_state_change = time.time()
                    logger.warning("Circuit Breaker '%s' mudou para OPEN (falhas: %d)", 
                                 self.name, self._state.failure_count)
    
    def get_state(self) -> CircuitBreakerState:
        """Retorna estado atual."""
        with self._lock:
            return self._state
    
    def reset(self):
        """Reseta circuit breaker."""
        with self._lock:
            self._state = CircuitBreakerState(name=self.name)
            logger.info("Circuit Breaker '%s' resetado", self.name)


class RetryHandler:
    """Handler de Retry com backoff exponencial."""
    
    def __init__(self, config: ReliabilityConfig = None):
        self.config = config or ReliabilityConfig()
        self._lock = threading.RLock()
        
        logger.info("Retry Handler inicializado")
    
    def execute_with_retry(self, func: Callable, *args, **kwargs) -> Tuple[Any, RetryState]:
        """Executa função com retry."""
        state = RetryState(max_attempts=self.config.retry_max_attempts)
        
        for attempt in range(self.config.retry_max_attempts):
            state.attempt = attempt + 1
            
            try:
                result = func(*args, **kwargs)
                state.success = True
                return result, state
                
            except Exception as e:
                state.last_error = str(e)
                
                if attempt < self.config.retry_max_attempts - 1:
                    delay = self._calculate_delay(attempt)
                    state.total_delay += delay
                    
                    logger.warning("Tentativa %d falhou: %s. Retry em %.1fs", 
                                 attempt + 1, str(e), delay)
                    
                    time.sleep(delay)
                else:
                    logger.error("Todas as %d tentativas falharam", self.config.retry_max_attempts)
        
        return None, state
    
    def _calculate_delay(self, attempt: int) -> float:
        """Calcula delay com backoff exponencial."""
        delay = self.config.retry_base_delay * (self.config.retry_exponential_base ** attempt)
        return min(delay, self.config.retry_max_delay)


class Bulkhead:
    """Bulkhead pattern para limitação de concorrência."""
    
    def __init__(self, name: str, config: ReliabilityConfig = None):
        self.name = name
        self.config = config or ReliabilityConfig()
        self._state = BulkheadState(
            name=name,
            max_concurrent=config.bulkhead_max_concurrent if config else 10,
        )
        self._semaphore = threading.Semaphore(self._state.max_concurrent)
        self._lock = threading.RLock()
        
        logger.info("Bulkhead '%s' inicializado (max: %d)", name, self._state.max_concurrent)
    
    def acquire(self, timeout: float = None) -> bool:
        """Adquire semáforo."""
        if timeout is None:
            timeout = self.config.bulkhead_timeout
        
        with self._lock:
            self._state.waiting += 1
        
        acquired = self._semaphore.acquire(timeout=timeout)
        
        with self._lock:
            self._state.waiting -= 1
            
            if acquired:
                self._state.current_concurrent += 1
                self._state.total_processed += 1
            else:
                self._state.total_rejected += 1
        
        return acquired
    
    def release(self):
        """Libera semáforo."""
        with self._lock:
            if self._state.current_concurrent > 0:
                self._state.current_concurrent -= 1
        
        self._semaphore.release()
    
    def execute(self, func: Callable, *args, **kwargs) -> Tuple[Any, bool]:
        """Executa função com bulkhead."""
        if not self.acquire():
            return None, False
        
        try:
            result = func(*args, **kwargs)
            return result, True
        finally:
            self.release()
    
    def get_state(self) -> BulkheadState:
        """Retorna estado atual."""
        with self._lock:
            return self._state


class RateLimiter:
    """Rate Limiter baseado em janela deslizante."""
    
    def __init__(self, config: ReliabilityConfig = None):
        self.config = config or ReliabilityConfig()
        self._requests: List[float] = []
        self._lock = threading.RLock()
        
        logger.info("Rate Limiter inicializado (max: %d/%.0fs)", 
                    self.config.rate_limit_requests, self.config.rate_limit_window)
    
    def is_allowed(self) -> bool:
        """Verifica se requisição é permitida."""
        with self._lock:
            now = time.time()
            window_start = now - self.config.rate_limit_window
            
            self._requests = [t for t in self._requests if t > window_start]
            
            if len(self._requests) < self.config.rate_limit_requests:
                self._requests.append(now)
                return True
            
            return False
    
    def get_wait_time(self) -> float:
        """Retorna tempo de espera em segundos."""
        with self._lock:
            if not self._requests:
                return 0.0
            
            oldest = min(self._requests)
            wait_time = self.config.rate_limit_window - (time.time() - oldest)
            
            return max(0.0, wait_time)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas."""
        with self._lock:
            now = time.time()
            window_start = now - self.config.rate_limit_window
            recent_requests = [t for t in self._requests if t > window_start]
            
            return {
                "requests_in_window": len(recent_requests),
                "max_requests": self.config.rate_limit_requests,
                "window_seconds": self.config.rate_limit_window,
                "utilization": len(recent_requests) / self.config.rate_limit_requests,
            }


class TimeoutHandler:
    """Handler de Timeout."""
    
    def __init__(self, config: ReliabilityConfig = None):
        self.config = config or ReliabilityConfig()
        self._lock = threading.RLock()
        
        logger.info("Timeout Handler inicializado (default: %.1fs)", self.config.default_timeout)
    
    def execute_with_timeout(self, func: Callable, timeout: float = None, 
                            *args, **kwargs) -> Tuple[Any, bool]:
        """Executa função com timeout."""
        if timeout is None:
            timeout = self.config.default_timeout
        
        result = [None]
        exception = [None]
        
        def target():
            try:
                result[0] = func(*args, **kwargs)
            except Exception as e:
                exception[0] = e
        
        thread = threading.Thread(target=target)
        thread.daemon = True
        thread.start()
        thread.join(timeout=timeout)
        
        if thread.is_alive():
            logger.warning("Timeout após %.1fs", timeout)
            return None, False
        
        if exception[0]:
            raise exception[0]
        
        return result[0], True


class AdvancedReliabilityManager:
    """Gerenciador de confiabilidade avançada."""
    
    def __init__(self, config: ReliabilityConfig = None):
        self.config = config or ReliabilityConfig()
        self._lock = threading.RLock()
        
        self._circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._bulkheads: Dict[str, Bulkhead] = {}
        self.retry_handler = RetryHandler(config)
        self.rate_limiter = RateLimiter(config)
        self.timeout_handler = TimeoutHandler(config)
        
        logger.info("Advanced Reliability Manager inicializado")
    
    def get_circuit_breaker(self, name: str) -> CircuitBreaker:
        """Obtém ou cria circuit breaker."""
        with self._lock:
            if name not in self._circuit_breakers:
                self._circuit_breakers[name] = CircuitBreaker(name, self.config)
            return self._circuit_breakers[name]
    
    def get_bulkhead(self, name: str) -> Bulkhead:
        """Obtém ou cria bulkhead."""
        with self._lock:
            if name not in self._bulkheads:
                self._bulkheads[name] = Bulkhead(name, self.config)
            return self._bulkheads[name]
    
    def execute_with_resilience(self, func: Callable, service_name: str = "default",
                               *args, **kwargs) -> Tuple[Any, Dict[str, Any]]:
        """Executa função com todas as proteções de resiliência."""
        metadata = {
            "service": service_name,
            "timestamp": time.time(),
            "protections_applied": [],
        }
        
        if self.config.enable_rate_limiting:
            if not self.rate_limiter.is_allowed():
                metadata["rate_limited"] = True
                metadata["wait_time"] = self.rate_limiter.get_wait_time()
                return None, metadata
            metadata["protections_applied"].append("rate_limiting")
        
        circuit_breaker = self.get_circuit_breaker(service_name)
        
        if self.config.enable_circuit_breaker:
            if not circuit_breaker.can_execute():
                metadata["circuit_open"] = True
                return None, metadata
            metadata["protections_applied"].append("circuit_breaker")
        
        bulkhead = self.get_bulkhead(service_name)
        
        if self.config.enable_bulkhead:
            if not bulkhead.acquire(timeout=1.0):
                metadata["bulkhead_full"] = True
                return None, metadata
            metadata["protections_applied"].append("bulkhead")
        
        try:
            if self.config.enable_retry:
                result, retry_state = self.retry_handler.execute_with_retry(func, *args, **kwargs)
                metadata["retry_state"] = {
                    "attempts": retry_state.attempt,
                    "success": retry_state.success,
                    "total_delay": retry_state.total_delay,
                }
                metadata["protections_applied"].append("retry")
            else:
                result = func(*args, **kwargs)
            
            if self.config.enable_circuit_breaker:
                circuit_breaker.record_success()
            
            metadata["success"] = True
            return result, metadata
            
        except Exception as e:
            if self.config.enable_circuit_breaker:
                circuit_breaker.record_failure()
            
            metadata["success"] = False
            metadata["error"] = str(e)
            
            raise
            
        finally:
            if self.config.enable_bulkhead:
                bulkhead.release()
    
    def get_system_health(self) -> Dict[str, Any]:
        """Retorna saúde do sistema de confiabilidade."""
        with self._lock:
            circuit_breakers = {}
            for name, cb in self._circuit_breakers.items():
                state = cb.get_state()
                circuit_breakers[name] = {
                    "state": state.state.value,
                    "failure_count": state.failure_count,
                    "success_count": state.success_count,
                }
            
            bulkheads = {}
            for name, bh in self._bulkheads.items():
                state = bh.get_state()
                bulkheads[name] = {
                    "current_concurrent": state.current_concurrent,
                    "max_concurrent": state.max_concurrent,
                    "total_processed": state.total_processed,
                    "total_rejected": state.total_rejected,
                }
            
            return {
                "circuit_breakers": circuit_breakers,
                "bulkheads": bulkheads,
                "rate_limiter": self.rate_limiter.get_statistics(),
                "config": {
                    "circuit_breaker": self.config.enable_circuit_breaker,
                    "retry": self.config.enable_retry,
                    "bulkhead": self.config.enable_bulkhead,
                    "rate_limiting": self.config.enable_rate_limiting,
                },
            }


reliability_config = ReliabilityConfig()
reliability_manager = AdvancedReliabilityManager(reliability_config)