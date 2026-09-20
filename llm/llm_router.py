import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import threading
from typing import Optional, Callable, Dict, List, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import uuid

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    logger.debug("except ImportError (optional dep missing)")

import httpx
from core import config
from core.backend_metrics import backend_metrics


@dataclass
class TokenUsage:
    """Rastreamento de uso de tokens."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    timestamp: float = field(default_factory=time.time)
    backend: str = ""
    model: str = ""
    task_type: str = ""
    agent_role: str = ""


@dataclass
class BudgetConfig:
    """Configuração de orçamento."""
    daily_limit: float = 10.0  # Limite diário em dólares
    monthly_limit: float = 200.0  # Limite mensal em dólares
    per_request_limit: float = 1.0  # Limite por requisição
    alert_threshold: float = 0.8  # Alerta quando atingir 80% do limite
    enabled: bool = True


class CostTracker:
    """Rastreador de custos e uso de tokens."""
    
    def __init__(self):
        self.usage_history: List[TokenUsage] = []
        self.daily_usage: Dict[str, float] = {}  # data -> custo total
        self.monthly_usage: Dict[str, float] = {}  # mês -> custo total
        self.budget_config = BudgetConfig()
        self._lock = threading.RLock()
        
        self._load_usage_data()
    
    def _load_usage_data(self):
        """Carrega dados de uso do disco."""
        try:
            usage_file = "llm/usage_data.json"
            if os.path.exists(usage_file):
                with open(usage_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                self.daily_usage = data.get("daily_usage", {})
                self.monthly_usage = data.get("monthly_usage", {})
                
                for usage_data in data.get("recent_usage", []):
                    usage = TokenUsage(
                        prompt_tokens=usage_data["prompt_tokens"],
                        completion_tokens=usage_data["completion_tokens"],
                        total_tokens=usage_data["total_tokens"],
                        cost=usage_data["cost"],
                        timestamp=usage_data["timestamp"],
                        backend=usage_data["backend"],
                        model=usage_data["model"],
                        task_type=usage_data.get("task_type", ""),
                        agent_role=usage_data.get("agent_role", ""),
                    )
                    self.usage_history.append(usage)
                
                logger.info("Dados de uso carregados: %d registros", len(self.usage_history))
        except Exception as e:
            logger.warning("Erro ao carregar dados de uso: %s", str(e))
    
    def _save_usage_data(self):
        """Salva dados de uso no disco."""
        try:
            usage_file = "llm/usage_data.json"
            
            recent_usage = []
            for usage in self.usage_history[-100:]:  # Manter apenas os últimos 100 registros
                recent_usage.append({
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "cost": usage.cost,
                    "timestamp": usage.timestamp,
                    "backend": usage.backend,
                    "model": usage.model,
                    "task_type": usage.task_type,
                    "agent_role": usage.agent_role,
                })
            
            data = {
                "daily_usage": self.daily_usage,
                "monthly_usage": self.monthly_usage,
                "recent_usage": recent_usage,
                "last_updated": time.time(),
            }
            
            with open(usage_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.error("Erro ao salvar dados de uso: %s", str(e))
    
    def record_usage(self, prompt_tokens: int, completion_tokens: int, 
                    cost_per_token: float, backend: str, model: str,
                    task_type: str = "", agent_role: str = "") -> TokenUsage:
        """Registra uso de tokens."""
        with self._lock:
            total_tokens = prompt_tokens + completion_tokens
            cost = total_tokens * cost_per_token
            
            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost=cost,
                backend=backend,
                model=model,
                task_type=task_type,
                agent_role=agent_role,
            )
            
            self.usage_history.append(usage)
            
            today = datetime.now().strftime("%Y-%m-%d")
            self.daily_usage[today] = self.daily_usage.get(today, 0.0) + cost
            
            month = datetime.now().strftime("%Y-%m")
            self.monthly_usage[month] = self.monthly_usage.get(month, 0.0) + cost
            
            self._save_usage_data()
            
            if self.budget_config.enabled:
                self._check_budget_limits(cost)
            
            return usage
    
    def _check_budget_limits(self, new_cost: float):
        """Verifica limites de orçamento."""
        today = datetime.now().strftime("%Y-%m-%d")
        daily_total = self.daily_usage.get(today, 0.0)
        
        if daily_total > self.budget_config.daily_limit * self.budget_config.alert_threshold:
            logger.warning(
                "ALERTA: Uso diário atingiu %.2f%% do limite ($%.2f/$%.2f)",
                (daily_total / self.budget_config.daily_limit) * 100,
                daily_total,
                self.budget_config.daily_limit
            )
        
        if daily_total > self.budget_config.daily_limit:
            logger.error(
                "LIMITE DIÁRIO EXCEDIDO: $%.2f > $%.2f",
                daily_total,
                self.budget_config.daily_limit
            )
        
        month = datetime.now().strftime("%Y-%m")
        monthly_total = self.monthly_usage.get(month, 0.0)
        
        if monthly_total > self.budget_config.monthly_limit * self.budget_config.alert_threshold:
            logger.warning(
                "ALERTA: Uso mensal atingiu %.2f%% do limite ($%.2f/$%.2f)",
                (monthly_total / self.budget_config.monthly_limit) * 100,
                monthly_total,
                self.budget_config.monthly_limit
            )
    
    def can_afford(self, estimated_cost: float) -> bool:
        """Verifica se pode custear uma requisição."""
        if not self.budget_config.enabled:
            return True
        
        today = datetime.now().strftime("%Y-%m-%d")
        daily_total = self.daily_usage.get(today, 0.0)
        
        if daily_total + estimated_cost > self.budget_config.daily_limit:
            return False
        
        if estimated_cost > self.budget_config.per_request_limit:
            return False
        
        return True
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas de uso."""
        with self._lock:
            today = datetime.now().strftime("%Y-%m-%d")
            month = datetime.now().strftime("%Y-%m")
            
            today_cost = self.daily_usage.get(today, 0.0)
            month_cost = self.monthly_usage.get(month, 0.0)
            
            total_tokens = sum(usage.total_tokens for usage in self.usage_history)
            total_cost = sum(usage.cost for usage in self.usage_history)
            
            backend_usage = {}
            for usage in self.usage_history:
                if usage.backend not in backend_usage:
                    backend_usage[usage.backend] = {"tokens": 0, "cost": 0.0, "count": 0}
                backend_usage[usage.backend]["tokens"] += usage.total_tokens
                backend_usage[usage.backend]["cost"] += usage.cost
                backend_usage[usage.backend]["count"] += 1
            
            return {
                "today_cost": today_cost,
                "month_cost": month_cost,
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "daily_limit": self.budget_config.daily_limit,
                "monthly_limit": self.budget_config.monthly_limit,
                "daily_usage_percent": (today_cost / self.budget_config.daily_limit * 100) if self.budget_config.daily_limit > 0 else 0,
                "monthly_usage_percent": (month_cost / self.budget_config.monthly_limit * 100) if self.budget_config.monthly_limit > 0 else 0,
                "backend_usage": backend_usage,
                "recent_requests": len(self.usage_history),
            }
    
    def set_budget(self, daily_limit: float = None, monthly_limit: float = None,
                  per_request_limit: float = None, enabled: bool = None):
        """Configura limites de orçamento."""
        if daily_limit is not None:
            self.budget_config.daily_limit = daily_limit
        if monthly_limit is not None:
            self.budget_config.monthly_limit = monthly_limit
        if per_request_limit is not None:
            self.budget_config.per_request_limit = per_request_limit
        if enabled is not None:
            self.budget_config.enabled = enabled
        
        self._save_usage_data()
        logger.info(
            "Orçamento atualizado: diário=$%.2f, mensal=$%.2f, por requisição=$%.2f, habilitado=%s",
            self.budget_config.daily_limit,
            self.budget_config.monthly_limit,
            self.budget_config.per_request_limit,
            self.budget_config.enabled
        )


cost_tracker = CostTracker()


# ═══ Speculative Decoding Integration ═══
try:
    from core.speculative_decoding import speculative_manager, SpeculativeConfig, SpeculativeMode
    SPECULATIVE_AVAILABLE = True
except ImportError:
    SPECULATIVE_AVAILABLE = False
    logger.debug("Speculative decoding não disponível")

# ═══ Persistent HTTP Client Pool (thread-safe, connection reuse) ═══
# httpx.Client is NOT thread-safe, so we use threading.local() to
# give each thread its own client per base_url. Connections are
# reused within the same thread (connection pooling).
_thread_local = threading.local()
_http_clients_lock = threading.Lock()  # only for __del__ cleanup

def _get_http_client(base_url: str) -> httpx.Client:
    """Get or create a persistent httpx.Client for a base URL.
    Each thread gets its own client per base_url (thread-safe)."""
    clients = getattr(_thread_local, 'http_clients', None)
    if clients is None:
        clients = {}
        _thread_local.http_clients = clients
    if base_url not in clients:
        clients[base_url] = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            http2=True,
        )
    return clients[base_url]


@dataclass
class LLMConfig:
    backend: str = "auto"
    model: str = ""
    api_key: str = ""
    api_url: str = ""
    max_tokens: int = 4096
    temperature: float = 0.7
    context_size: int = 32768
    priority: int = 0
    cost_per_token: float = 0.0
    available: bool = True


BACKENDS = {
    "llama_server": {
        "models": [os.environ.get("LLAMA_SERVER_MODEL", "mythos-local")],
        "default_model": os.environ.get("LLAMA_SERVER_MODEL", "mythos-local"),
        "env_key": "",
        "api_url": os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1"),
        "cost_per_token": 0.0,
        "context_size": int(os.environ.get("LLAMA_SERVER_CONTEXT", "32768")),
    },
    "vllm": {
        "models": ["default"],
        "default_model": "default",
        "env_key": "VLLM_API_KEY",
        "api_url": os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1"),
        "cost_per_token": 0.0,
        "context_size": 131072,
    },
    "sglang": {
        "models": ["default"],
        "default_model": "default",
        "env_key": "SGLANG_API_KEY",
        "api_url": os.environ.get("SGLANG_URL", "http://127.0.0.1:30000/v1"),
        "cost_per_token": 0.0,
        "context_size": 131072,
    },
    "openai": {
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1", "o3-mini"],
        "default_model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
        "api_url": "https://api.openai.com/v1",
        "cost_per_token": 0.0000025,
    },
    "anthropic": {
        "models": ["claude-3-5-sonnet", "claude-3-opus", "claude-3-haiku"],
        "default_model": "claude-3-5-sonnet",
        "env_key": "ANTHROPIC_API_KEY",
        "api_url": "https://api.anthropic.com/v1",
        "cost_per_token": 0.000003,
    },
    "google": {
        "models": ["gemini-2.0-flash", "gemini-2.0-pro", "gemini-1.5-pro"],
        "default_model": "gemini-2.0-flash",
        "env_key": "GOOGLE_API_KEY",
        "api_url": "https://generativelanguage.googleapis.com/v1beta",
        "cost_per_token": 0.0,
    },
    "deepseek": {
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
        "api_url": "https://api.deepseek.com/v1",
        "cost_per_token": 0.0000005,
    },
    "groq": {
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b", "qwen/qwen3.6-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        "default_model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
        "api_url": "https://api.groq.com/openai/v1",
        "cost_per_token": 0.0,
    },
    "local": {
        "models": [],
        "default_model": "",
        "env_key": "",
        "api_url": "",
        "cost_per_token": 0.0,
    },
}


class LLMRouter:
    def __init__(self) -> None:
        self.backends = {}
        self.local_llm = None
        self.local_loaded = False
        self._lock = threading.Lock()
        self.cost_tracker = cost_tracker
        self.speculative_decoders: Dict[str, Any] = {}
        self._rate_limit_cooldown: Dict[str, float] = {}  # backend -> cooldown_until timestamp
        self._rate_limit_counts: Dict[str, int] = {}  # backend -> consecutive 429 count
        self._backend_latency_ms: Dict[str, float] = {}
        self._backend_failures: Dict[str, int] = {}
        self._load_config()
        
        if SPECULATIVE_AVAILABLE:
            self._init_speculative_decoding()

    def _load_config(self):
        self.available_backends = {"local": True}

        for name, info in BACKENDS.items():
            if name == "local":
                continue

            # Local OpenAI-compatible runtimes are auto-detected.
            if name in ("llama_server", "sglang", "vllm"):
                if self._check_local_server(info["api_url"]):
                    self.available_backends[name] = True
                    self.backends[name] = LLMConfig(
                        backend=name,
                        model=info["default_model"],
                        api_key="",
                        api_url=info["api_url"],
                        cost_per_token=0.0,
                        priority=self._get_priority(name),
                        context_size=info.get("context_size", 131072),
                    )
                else:
                    self.available_backends[name] = False
                continue

            key = os.environ.get(info["env_key"], "")
            if key:
                self.available_backends[name] = True
                self.backends[name] = LLMConfig(
                    backend=name,
                    model=info["default_model"],
                    api_key=key,
                    api_url=info["api_url"],
                    cost_per_token=info["cost_per_token"],
                    priority=self._get_priority(name),
                )
            else:
                self.available_backends[name] = False
    
    def _init_speculative_decoding(self):
        """Inicializa decodificação especulativa para backends suportados."""
        if not SPECULATIVE_AVAILABLE:
            return
        
        for backend_name in ["vllm", "sglang"]:
            if backend_name in self.available_backends and self.available_backends[backend_name]:
                try:
                    from core.speculative_decoding import get_speculative_config_for_backend
                    config = get_speculative_config_for_backend(backend_name)
                    self.speculative_decoders[backend_name] = speculative_manager
                    logger.info("Decodificação especulativa habilitada para %s", backend_name)
                except Exception as e:
                    logger.warning("Erro ao inicializar speculative decoding para %s: %s", backend_name, str(e))

    def _check_local_server(self, url: str) -> bool:
        """Quick check if a local server (SGLang/vLLM) is reachable."""
        try:
            resp = httpx.get(f"{url}/health", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            try:
                resp = httpx.get(f"{url}/v1/models", timeout=2.0)
                return resp.status_code == 200
            except Exception:
                return False

    def _get_priority(self, backend: str) -> int:
        priorities = {
            "llama_server": 16,
            "sglang": 15,  # SGLang (RadixAttention) - best for single-request latency
            "vllm": 14,    # vLLM (PagedAttention) - best for throughput + batch
            "groq": 10,
            "google": 9,
            "deepseek": 8,
            "openai": 7,
            "anthropic": 6,
            "local": 1,
        }
        return priorities.get(backend, 5)

    def _is_in_cooldown(self, backend: str) -> bool:
        """Check if a backend is in rate-limit cooldown."""
        if backend not in self._rate_limit_cooldown:
            return False
        return time.time() < self._rate_limit_cooldown[backend]

    def _set_cooldown(self, backend: str):
        """Set cooldown for a backend after 429. Exponential: 10s, 20s, 40s, max 120s."""
        count = self._rate_limit_counts.get(backend, 0) + 1
        self._rate_limit_counts[backend] = count
        cooldown = min(10 * (2 ** (count - 1)), 120)
        self._rate_limit_cooldown[backend] = time.time() + cooldown
        logger.warning("Backend %s em cooldown por %ds (429 #%d)", backend, cooldown, count)

    def _clear_cooldown(self, backend: str):
        """Clear cooldown after successful request."""
        if backend in self._rate_limit_counts:
            del self._rate_limit_counts[backend]
        if backend in self._rate_limit_cooldown:
            del self._rate_limit_cooldown[backend]

    def get_best_backend(self, task_type: str = "general", max_cost: float = None,
                         agent_role: str = None) -> str:
        """Get best backend, optionally considering agent role specialization."""
        with self._lock:
            candidates = []
            for name, cfg in self.backends.items():
                if not cfg.available:
                    continue
                if max_cost and cfg.cost_per_token > max_cost:
                    continue
                if self._is_in_cooldown(name):
                    logger.debug("Backend %s em cooldown, pulando", name)
                    continue

                score = cfg.priority
                latency_ms = self._backend_latency_ms.get(name)
                if latency_ms is not None:
                    # Preserve configured capability priority while preferring
                    # a healthy backend with consistently lower observed delay.
                    score -= min(5.0, latency_ms / 1_000)
                score -= min(4, self._backend_failures.get(name, 0))
                if task_type == "coding" and name in ("deepseek", "openai"):
                    score += 3
                if task_type == "reasoning" and name in ("anthropic", "openai"):
                    score += 3
                if task_type == "creative" and name in ("google", "openai"):
                    score += 2
                if task_type == "quick" and name in ("groq", "google"):
                    score += 4
                if task_type == "research" and name in ("openai", "google"):
                    score += 2
                if task_type == "orchestration" and name in ("anthropic", "openai"):
                    score += 3
                if task_type == "analysis" and name in ("anthropic", "deepseek"):
                    score += 3
                if task_type == "planning" and name in ("anthropic", "openai"):
                    score += 2

                # Observed runtime quality: TTFT, tok/s, in-flight load, queue, VRAM
                score += backend_metrics.score_adjustment(name, task_type)

                # Agent role bonuses
                if agent_role:
                    role_backend_map = {
                        "Codificador": ("deepseek", 5),
                        "Criador": ("google", 4),
                        "Clonador": ("groq", 3),
                        "Aprendiz": ("google", 4),
                        "WebScraper": ("groq", 3),
                        "Planejador": ("anthropic", 4),
                        "Analisador": ("anthropic", 4),
                        "Evolutor": ("openai", 4),
                        "MediaAgent": ("google", 3),
                        "ProjectManager": ("anthropic", 3),
                        "Orquestrador": ("anthropic", 4),
                    }
                    preferred, bonus = role_backend_map.get(agent_role, ("", 0))
                    if name == preferred:
                        score += bonus

                candidates.append((score, name))

            if not candidates:
                return "local"

            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]

    def _record_backend_result(self, backend: str, latency_ms: float, success: bool) -> None:
        """Update bounded EWMA health signals used by backend selection."""
        if success and latency_ms > 0:
            previous = self._backend_latency_ms.get(backend, latency_ms)
            self._backend_latency_ms[backend] = round((previous * 0.8) + (latency_ms * 0.2), 2)
        if success:
            self._backend_failures[backend] = 0
        else:
            self._backend_failures[backend] = min(10, self._backend_failures.get(backend, 0) + 1)
        backend_metrics.record_result(backend, success)
        if latency_ms > 0:
            backend_metrics.record_latency(backend, latency_ms)

    def chat(self, messages: list, backend: str = None, task_type: str = "general",
             max_tokens: int = None, temperature: float = None, agent_role: str = None) -> str:
        result = self.chat_with_tools(messages, tools=None, backend=backend,
                                       task_type=task_type, max_tokens=max_tokens,
                                       temperature=temperature, agent_role=agent_role)
        if isinstance(result, dict) and result.get("content"):
            return result["content"]
        return result if isinstance(result, str) else ""

    def chat_stream(self, messages: list, backend: str = None, task_type: str = "general",
                    max_tokens: int = None, temperature: float = None):
        """Stream chat completion token by token.
        Yields token strings as they arrive from the API.
        Falls back to non-streaming if the backend doesn't support it.
        """
        if not backend or backend == "auto":
            backend = self.get_best_backend(task_type)

        if backend == "local":
            # Local model streaming is handled by LLMEngine.chat_stream directly
            yield "❌ Use LLMEngine.chat_stream for local model."
            return

        if backend not in self.backends or not self.backends.get(backend):
            yield "❌ Backend não disponível."
            return

        cfg = self.backends[backend]
        max_tokens = max_tokens or cfg.max_tokens
        temperature = temperature or cfg.temperature

        started = time.perf_counter()
        first_token_at: Optional[float] = None
        token_count = 0
        backend_metrics.begin_call(backend)

        try:
            client = _get_http_client(cfg.api_url)
            data = {
                "model": cfg.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            }

            with client.stream(
                "POST",
                "/chat/completions",
                headers={"Authorization": f"Bearer {cfg.api_key}"},
                json=data,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    if line.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                                backend_metrics.record_ttft(backend, (first_token_at - started) * 1_000)
                            token_count += 1
                            yield content
                    except (json.JSONDecodeError, IndexError, KeyError):
                        logger.debug("llm_router: streaming chunk parse failed, skipping")
                        continue

        except Exception as e:
            backend_metrics.record_result(backend, success=False)
            # Fallback: non-streaming call
            try:
                result = self._call_api_with_tools(cfg, messages, None, max_tokens, temperature)
                content = result.get("content", "")
                if content:
                    yield content
            except Exception:
                yield f"❌ Erro no streaming: {str(e)}"
        else:
            if first_token_at is not None:
                backend_metrics.record_result(backend, success=True)
        finally:
            backend_metrics.end_call(backend)
            if first_token_at is not None and token_count:
                backend_metrics.record_throughput(
                    backend, token_count, (time.perf_counter() - started) * 1_000
                )

    def chat_stream_with_tools(self, messages: list, tools: list = None,
                               backend: str = None, task_type: str = "general",
                               max_tokens: int = None, temperature: float = None):
        """Stream chat with tools support.
        Returns dict with 'content' (yielded tokens collected) and/or 'tool_calls'.
        If tool calls are detected, falls back to non-streaming for that call.
        """
        if not backend or backend == "auto":
            backend = self.get_best_backend(task_type)

        if backend == "local":
            text = self._chat_local(messages, max_tokens, temperature)
            return {"content": text}

        if backend not in self.backends or not self.backends.get(backend):
            return {"content": "Backend não disponível"}

        cfg = self.backends[backend]
        max_tokens = max_tokens or cfg.max_tokens
        temperature = temperature or cfg.temperature

        # If tools are needed, use non-streaming to detect tool calls
        if tools:
            return self._call_api_with_tools(cfg, messages, tools, max_tokens, temperature)

        # Stream without tools
        full_response = ""
        for token in self.chat_stream(messages, backend=backend, task_type=task_type,
                                       max_tokens=max_tokens, temperature=temperature):
            full_response += token
            yield {"token": token, "done": False}

        yield {"content": full_response, "tool_calls": None, "done": True}

    def chat_with_tools(self, messages: list, tools: list = None,
                        backend: str = None, task_type: str = "general",
                        max_tokens: int = None, temperature: float = None,
                        agent_role: str = None) -> dict:
        """Chat completion with optional tools. Returns dict with content and/or tool_calls."""
        if not backend or backend == "auto":
            backend = self.get_best_backend(task_type, agent_role=agent_role)

        if backend == "local":
            text = self._chat_local(messages, max_tokens, temperature)
            return {"content": text}

        if backend in self.backends:
            cfg = self.backends.get(backend)
            if not cfg:
                return {"content": "Backend não disponível"}
            max_tokens = max_tokens or cfg.max_tokens
            temperature = temperature or cfg.temperature
            
            estimated_tokens = max_tokens + sum(len(m.get("content", "")) // 4 for m in messages)
            estimated_cost = estimated_tokens * cfg.cost_per_token
            
            if not self.cost_tracker.can_afford(estimated_cost):
                logger.warning(
                    "Requisição excede orçamento estimado: $%.4f (limite: $%.2f)",
                    estimated_cost,
                    self.cost_tracker.budget_config.per_request_limit
                )
            
            try:
                start_time = time.time()
                result = self._call_api_with_tools(cfg, messages, tools, max_tokens, temperature)
                execution_time = time.time() - start_time
                self._record_backend_result(backend, execution_time * 1_000, success=True)
                
                if "content" in result and result["content"]:
                    prompt_tokens = sum(len(m.get("content", "")) // 4 for m in messages)
                    completion_tokens = len(result["content"]) // 4
                    
                    self.cost_tracker.record_usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_per_token=cfg.cost_per_token,
                        backend=backend,
                        model=cfg.model,
                        task_type=task_type,
                        agent_role=agent_role or "",
                    )
                
                return result
            except Exception as e:
                self._record_backend_result(backend, 0.0, success=False)
                logger.warning("Backend %s failed: %s", backend, str(e)[:100])
                for fallback_name in ["groq", "google", "deepseek", "openai", "anthropic"]:
                    if fallback_name != backend and fallback_name in self.backends and not self._is_in_cooldown(fallback_name):
                        try:
                            fb_cfg = self.backends[fallback_name]
                            return self._call_api_with_tools(fb_cfg, messages, tools, max_tokens, temperature)
                        except Exception:
                            continue
                return {"content": "Backend primário falhou e fallbacks também."}

        return {"content": self._chat_local(messages, max_tokens, temperature)}

    def _chat_api(self, backend: str, messages: list, max_tokens: int = None,
                  temperature: float = None) -> str:
        cfg = self.backends.get(backend)
        if not cfg:
            return "Backend não disponível"

        max_tokens = max_tokens or cfg.max_tokens
        temperature = temperature or cfg.temperature

        try:
            if backend == "sglang":
                return self._call_sglang(cfg, messages, max_tokens, temperature)
            elif backend == "vllm":
                return self._call_vllm(cfg, messages, max_tokens, temperature)
            elif backend == "openai":
                return self._call_openai(cfg, messages, max_tokens, temperature)
            elif backend == "anthropic":
                return self._call_anthropic(cfg, messages, max_tokens, temperature)
            elif backend == "google":
                return self._call_google(cfg, messages, max_tokens, temperature)
            elif backend == "deepseek":
                return self._call_deepseek(cfg, messages, max_tokens, temperature)
            elif backend == "groq":
                return self._call_groq(cfg, messages, max_tokens, temperature)
            else:
                return f"Backend '{backend}' não implementado"
        except Exception as e:
            return f"Erro no backend {backend}: {str(e)}"

    def _call_sglang(self, cfg: LLMConfig, messages: list, max_tokens: int,
                     temperature: float) -> str:
        """Call SGLang server via its OpenAI-compatible API.
        SGLang provides RadixAttention for prompt caching and structured decoding.
        """
        from llm.sglang_backend import sglang_backend
        result = sglang_backend.chat(messages, max_tokens, temperature)
        if result is None:
            raise RuntimeError("SGLang server unavailable")
        return result

    def _call_vllm(self, cfg: LLMConfig, messages: list, max_tokens: int,
                   temperature: float) -> str:
        """Call vLLM server via its OpenAI-compatible API.
        vLLM provides PagedAttention and Automatic Prefix Caching.
        Supports up to 200K context with sufficient GPU memory.
        """
        from llm.vllm_backend import vllm_backend
        result = vllm_backend.chat(messages, max_tokens, temperature)
        if result is None:
            raise RuntimeError("vLLM server unavailable")
        return result

    def _call_openai(self, cfg: LLMConfig, messages: list, max_tokens: int,
                     temperature: float) -> str:
        client = _get_http_client(cfg.api_url)
        resp = client.post(
            "/chat/completions",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json={"model": cfg.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_anthropic(self, cfg: LLMConfig, messages: list, max_tokens: int,
                        temperature: float) -> str:
        system = ""
        api_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                api_messages.append({"role": m["role"], "content": m["content"]})
        client = _get_http_client(cfg.api_url)
        resp = client.post(
            "/messages",
            headers={"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01"},
            json={"model": cfg.model, "messages": api_messages, "system": system,
                  "max_tokens": max_tokens, "temperature": temperature},
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    def _call_google(self, cfg: LLMConfig, messages: list, max_tokens: int,
                     temperature: float) -> str:
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "user" if m["role"] in ("user", "tool") else "model"
            content = m.get("content", "")
            if content:
                contents.append({"role": role, "parts": [{"text": str(content)[:10000]}]})
        
        if not contents:
            return "Nenhuma mensagem válida para processar."
        
        client = _get_http_client(cfg.api_url)
        for attempt in range(3):
            try:
                resp = client.post(
                    f"/models/{cfg.model}:generateContent?key={cfg.api_key}",
                    json={"contents": contents, "generationConfig": {
                        "maxOutputTokens": max_tokens, "temperature": temperature}},
                )
                if resp.status_code == 429:
                    self._set_cooldown("google")
                    if attempt < 2:
                        time.sleep(min(2 ** attempt * 3, 15))
                        continue
                    return "API Google com limite de taxa. Use Groq ou modelo local."
                if resp.status_code == 400:
                    logger.warning("Google 400: %s", resp.text[:200])
                    return "Erro de formato na API Google. Tente Groq."
                resp.raise_for_status()
                self._clear_cooldown("google")
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                logger.warning("Google API error: %s", e)
                if attempt < 2:
                    time.sleep(2)
                    continue
                return f"Erro na API Google: {str(e)[:100]}"

    def _call_deepseek(self, cfg: LLMConfig, messages: list, max_tokens: int,
                       temperature: float) -> str:
        return self._call_openai_compat(cfg, messages, max_tokens, temperature)

    def _call_groq(self, cfg: LLMConfig, messages: list, max_tokens: int,
                   temperature: float) -> str:
        return self._call_openai_compat(cfg, messages, max_tokens, temperature)

    def _call_openai_compat(self, cfg: LLMConfig, messages: list, max_tokens: int,
                            temperature: float) -> str:
        result = self._call_api_with_tools(cfg, messages, None, max_tokens, temperature)
        return result.get("content", "")

    def _call_api_with_tools(self, cfg: LLMConfig, messages: list, tools: list = None,
                             max_tokens: int = None, temperature: float = None) -> dict:
        """Call OpenAI-compatible API with optional tools support.
        Returns dict with 'content' (str) and/or 'tool_calls' (list).
        Uses persistent httpx connection pool for 20% faster requests.
        Retries on rate limit (429) with backoff."""
        client = _get_http_client(cfg.api_url)
        data = {
            "model": cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        
        # Only add tools if supported by the backend (not Google/Gemini)
        models_with_tools_support = ["groq", "openai", "deepseek"]
        backend_name = cfg.backend if hasattr(cfg, 'backend') else ""
        if tools and backend_name in models_with_tools_support:
            data["tools"] = [
                {"type": "function", "function": t}
                if t.get("name") and "type" not in t
                else t
                for t in tools
            ]
            data["tool_choice"] = "auto"

        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {cfg.api_key}"},
                    json=data,
                )
                if resp.status_code == 429:
                    self._set_cooldown(cfg.backend)
                    wait = min(2 ** attempt * 3, 15)
                    if attempt < max_retries - 1:
                        time.sleep(wait)
                        continue
                    return {"content": "⚠️ Limite de taxa da API excedido. Usando modelo local. Aguarde alguns segundos e tente novamente."}
                if resp.status_code == 400:
                    logger.warning("400 Bad Request from %s: %s", cfg.backend, resp.text[:200])
                    if tools and attempt == 0:
                        data.pop("tools", None)
                        data.pop("tool_choice", None)
                        continue
                    return {"content": f"Erro 400: Formato invalido para {cfg.backend}"}
                resp.raise_for_status()
                self._clear_cooldown(cfg.backend)
                msg = resp.json()["choices"][0]["message"]
                result = {}
                if msg.get("content"):
                    result["content"] = msg["content"]
                if msg.get("tool_calls"):
                    result["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            }
                        }
                        for tc in msg["tool_calls"]
                    ]
                return result
            except httpx.TimeoutException:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return {"content": "⚠️ A API não respondeu a tempo. Tente novamente."}
            except httpx.ConnectError:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                return {"content": "⚠️ Sem conexão com a API. Verifique sua internet."}
        return {"content": "⚠️ Erro ao contactar a API."}

    def _chat_local(self, messages: list, max_tokens: int = None,
                    temperature: float = None) -> str:
        # Use engine's loaded model if available
        if hasattr(self, '_engine_llm') and self._engine_llm and self._engine_llm.loaded:
            try:
                return self._engine_llm.chat(messages, max_tokens, temperature)
            except Exception:
                logger.warning("Engine LLM chat failed", exc_info=True)
        if self.local_llm and self.local_llm.loaded:
            try:
                return self.local_llm.chat(messages, max_tokens, temperature)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return "Nenhum modelo local carregado. Use --model ou configure uma API key."

    def set_engine_llm(self, llm_engine):
        """Link to the main engine's LLM for local inference."""
        self._engine_llm = llm_engine

    def load_local_model(self, model_path: str) -> bool:
        try:
            from llama_cpp import Llama
            self.local_llm = Llama(
                model_path=model_path,
                n_ctx=config.MODEL_CONTEXT_SIZE,
                n_threads=config.MODEL_THREADS,
                n_gpu_layers=config.MODEL_GPU_LAYERS,
                verbose=False,
                use_mmap=True,
            )
            self.local_loaded = True
            return True
        except Exception as e:
            return False

    def get_available_backends_report(self) -> list:
        report = []
        for name, info in BACKENDS.items():
            if name == "local":
                report.append({
                    "backend": "local",
                    "available": self.local_loaded or True,
                    "model": config.DEFAULT_MODEL_FILE if hasattr(config, 'DEFAULT_MODEL_FILE') else "GGUF",
                    "cost": 0,
                    "priority": 1,
                    "key_configured": True,
                })
                continue

            # Local services (vLLM, SGLang) - disabled by default
            if name in ("vllm", "sglang"):
                report.append({
                    "backend": name,
                    "available": False,
                    "models": info["models"],
                    "default": info["default_model"],
                    "cost": info["cost_per_token"],
                    "priority": 0,
                    "key_configured": False,
                    "local_service": True,
                    "context_size": info.get("context_size", 4096),
                })
                continue

            key = os.environ.get(info["env_key"], "")
            report.append({
                "backend": name,
                "available": bool(key),
                "models": info["models"],
                "default": info["default_model"],
                "cost": info["cost_per_token"],
                "priority": self._get_priority(name),
                "key_configured": bool(key),
            })
        return report
    
    def get_cost_statistics(self) -> dict:
        """Retorna estatísticas de custo e uso."""
        return self.cost_tracker.get_usage_stats()
    
    def set_budget(self, daily_limit: float = None, monthly_limit: float = None,
                  per_request_limit: float = None, enabled: bool = None):
        """Configura limites de orçamento."""
        self.cost_tracker.set_budget(daily_limit, monthly_limit, per_request_limit, enabled)
    
    def get_backend_cost_estimate(self, backend: str, tokens: int) -> float:
        """Estima o custo para um backend específico."""
        if backend not in self.backends:
            return 0.0
        
        cfg = self.backends[backend]
        return tokens * cfg.cost_per_token
    
    def get_speculative_statistics(self) -> dict:
        """Retorna estatísticas de decodificação especulativa."""
        if not SPECULATIVE_AVAILABLE:
            return {"available": False}
        
        stats = speculative_manager.get_all_statistics()
        return {
            "available": True,
            "decoders": stats,
            "enabled_backends": list(self.speculative_decoders.keys()),
        }
    
    def enable_speculative_decoding(self, backend: str, enabled: bool = True):
        """Habilita/desabilita decodificação especulativa para um backend."""
        if not SPECULATIVE_AVAILABLE:
            logger.warning("Speculative decoding não disponível")
            return
        
        if enabled and backend in self.speculative_decoders:
            decoder = self.speculative_decoders[backend]
            decoder.config.enabled = True
            logger.info("Decodificação especulativa habilitada para %s", backend)
        elif enabled and backend in self.available_backends:
            config = speculative_manager.optimize_for_backend(backend)
            decoder = speculative_manager.get_decoder(backend, config)
            decoder.config.enabled = True
            self.speculative_decoders[backend] = decoder
            logger.info("Decodificação especulativa criada e habilitada para %s", backend)
        elif not enabled and backend in self.speculative_decoders:
            decoder = self.speculative_decoders[backend]
            decoder.config.enabled = False
            logger.info("Decodificação especulativa desabilitada para %s", backend)


router = LLMRouter()
