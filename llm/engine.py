"""
╔══════════════════════════════════════════════════════════════╗
║               AI ENGINE - Local LLM Inference                ║
╚══════════════════════════════════════════════════════════════╝

Core engine that manages LLM inference, conversation history,
tool calling, and autonomous task execution.
"""

import json
import re
import time
import os
import threading
from typing import Optional, Callable, Dict, List, Any
from dataclasses import dataclass, field

from core import config
from tools.tools import call_tool, get_tools_schema, TOOLS
from core.learning import learning
from core.message_bus import agent_bus
from memory.memory_vector import memory_store
from core.self_modifier import self_modifier
from core.plugin_loader import plugin_loader
from core.online_manager import online
from core.cache_manager import cache
from core.security import security
from core.rag_pipeline import rag_pipeline
from core.llm_intelligence import llm_intelligence, detect_task_type
from core.function_calling import function_calling
from core.prompt_cache import prompt_cache
from core.episodic_memory import episodic_memory
from core.tool_cache import tool_cache, ToolType
from core.adaptive_context import adaptive_context
from core.self_verification import self_verification
from core.sandbox_manager import sandbox_manager
from core.cognition import cognition
from core.tool_discovery import tool_discovery
from core.adaptive_reasoning import adaptive_reasoning
from core.project_rules import project_rules
from core.adversarial_agent import adversarial_agent
from core.personal_profile import profile
from core.evaluations import EvalCase, eval_framework
from core.collaborative_pipeline import collaborative_pipeline
from llm.llm_router import router as llm_router
from llm.model_router import router as model_router

# ─── Lazy-loaded systems (imported inside __init__ to speed startup) ──
# core.moe_mla, core.long_context, core.constitutional_ai, core.rlaif_pipeline,
# core.memory_llm, core.agentic_rag, core.inference_optimizer, core.speculative_decoding,
# core.test_time_scaling, core.coding_agent_intelligence, core.coding_agent_evolution,
# core.coding_agent_master, core.knowledge_loader, core.framework_integrator,
# core.crewai_agents, core.dspy_signatures, core.smolagents_integration,
# core.proactive_intelligence, core.kairos_dreaming, core.autogenesis_evolution,
# core.stateful_session, llm.llm_router, llm.mcp_server, llm.dynamic_router

# Lazy agent imports - avoid 1.6s startup penalty
# Agents are imported inside _init_agents() only when needed
_agent_classes = None


def _get_agent_classes():
    """Lazy-load all agent classes to reduce import time from 1.6s to ~0.2s."""
    global _agent_classes
    if _agent_classes is None:
        from agents import (
            OrchestratorAgent,
            CoderAgent,
            CreatorAgent,
            ClonerAgent,
            LearnerAgent,
            WebScraperAgent,
            PlannerAgent,
            AnalyzerAgent,
            EvolverAgent,
            MediaAgent,
            ProjectManagerAgent,
        )
        _agent_classes = {
            "OrchestratorAgent": OrchestratorAgent,
            "CoderAgent": CoderAgent,
            "CreatorAgent": CreatorAgent,
            "ClonerAgent": ClonerAgent,
            "LearnerAgent": LearnerAgent,
            "WebScraperAgent": WebScraperAgent,
            "PlannerAgent": PlannerAgent,
            "AnalyzerAgent": AnalyzerAgent,
            "EvolverAgent": EvolverAgent,
            "MediaAgent": MediaAgent,
            "ProjectManagerAgent": ProjectManagerAgent,
        }
    return _agent_classes

# ─── LLM Wrapper ──────────────────────────────────────────────

import gc
import logging
_logger = logging.getLogger(__name__)


class LLMEngine:
    """Wrapper around llama-cpp-python for local LLM inference with speculative decoding.
    
    Improved with:
    - Robust retry logic for transient errors
    - Structured error reporting
    - Graceful degradation on failures
    """

    def __init__(self):
        self.model = None
        self.model_path = None
        self.loaded = False
        self._warm = False

    def load_draft_model(self, draft_path: str) -> bool:
        """Carrega modelo draft (menor) para speculative decoding."""
        if not hasattr(self, 'model') or self.model is None:
            return False
        try:
            from llama_cpp import Llama
            draft = Llama(
                model_path=draft_path,
                n_ctx=512,
                n_threads=config.MODEL_THREADS,
                verbose=False,
            )
            self.model.draft_model = draft
            self.model.speculative_decoding = True
            _logger.info("Draft model carregado: %s", os.path.basename(draft_path))
            return True
        except Exception as e:
            _logger.warning("Falha ao carregar draft model: %s", e)
            return False

    def load_model(self, model_path: str, progress_callback: Callable = None) -> bool:
        """Load a GGUF model with GPU acceleration and warm-up."""
        if not os.path.exists(model_path):
            _logger.error("Modelo nao encontrado: %s", model_path)
            return False

        try:
            from llama_cpp import Llama

            if progress_callback:
                progress_callback("Carregando modelo na memória...")

            # Try auto GPU layers if configured
            gpu_layers = config.MODEL_GPU_LAYERS
            if config.GPU_LAYERS_AUTO and gpu_layers == -1:
                try:
                    import torch
                    if torch.cuda.is_available():
                        gpu_layers = -1
                    else:
                        gpu_layers = 0
                except ImportError:
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        gpu_layers = -1
                    except Exception:
                        gpu_layers = 0

            self.model = Llama(
                model_path=model_path,
                n_ctx=config.MODEL_CONTEXT_SIZE,
                n_threads=config.MODEL_THREADS,
                n_threads_batch=config.MODEL_THREADS_BATCH,
                n_gpu_layers=gpu_layers,
                verbose=False,
                use_mmap=config.GPU_MMAP,
                use_mlock=config.GPU_MLOCK,
                flash_attn=config.MODEL_FLASH_ATTN,
                cache_type_k=config.MODEL_CACHE_TYPE_K,
                cache_type_v=config.MODEL_CACHE_TYPE_V,
            )

            # ═══ WARM-UP: Elimina cold start penalty ═══
            if not self._warm:
                if progress_callback:
                    progress_callback("Aquecendo modelo (warm-up)...")
                try:
                    self.model.create_completion("warmup", max_tokens=1, temperature=0.0)
                except Exception:
                    _logger.warning("Model warm-up failed (non-critical), continuing", exc_info=True)
                self._warm = True

            self.model_path = model_path
            self.loaded = True
            _logger.info("Modelo carregado: %s (GPU: %s layers)", os.path.basename(model_path), gpu_layers)
            
            # Atualiza prompt LIGHT/FULL baseado no modelo carregado
            try:
                config.update_light_prompt_for_model(model_path)
            except Exception:
                pass
            
            return True

        except ImportError:
            _logger.error("llama-cpp-python nao instalado. Instale com: pip install llama-cpp-python")
            return False
        except Exception as e:
            _logger.error("Falha ao carregar modelo: %s", e, exc_info=True)
            return False

    def unload_model(self):
        """Libera o modelo da memoria."""
        try:
            if hasattr(self, 'model') and self.model:
                if hasattr(self.model, 'draft_model') and self.model.draft_model:
                    self.model.draft_model = None
                self.model.speculative_decoding = False
                del self.model
                self.model = None
            self.loaded = False
            import gc; gc.collect()
            _logger.info("Modelo descarregado da memoria")
        except Exception as e:
            _logger.warning("Erro ao descarregar modelo: %s", e)

    def generate(self, prompt: str, max_tokens: int = None, temperature: float = None,
                 stop: list = None, timeout: float = 120.0, max_retries: int = 2) -> str:
        """Generate text completion with timeout, retry logic, and speculative decoding support.
        
        Improved with:
        - Retry on transient errors (CUDA OOM, timeout)
        - Graceful degradation (retry with fewer tokens)
        - Structured logging
        """
        if not self.loaded:
            return "❌ Modelo não carregado."

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE

        # Use speculative decoding if draft model is loaded and request is long enough
        use_draft = hasattr(self.model, 'draft_model') and self.model.draft_model is not None and max_tokens > 64

        for attempt in range(max_retries + 1):
            try:
                if use_draft:
                    draft_tokens = self.model.draft_model.create_completion(
                        prompt,
                        max_tokens=min(max_tokens, 32),
                        temperature=temperature,
                        stop=stop or [],
                        echo=False
                    )
                    draft_text = draft_tokens["choices"][0]["text"].strip()
                    if not draft_text:
                        use_draft = False

                response = self.model(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=config.MODEL_TOP_P,
                    top_k=config.MODEL_TOP_K,
                    repeat_penalty=config.MODEL_REPEAT_PENALTY,
                    stop=stop or [],
                    echo=False,
                )
                return response["choices"][0]["text"].strip()

            except Exception as e:
                err_str = str(e).lower()
                # Retry on transient errors with degraded params
                if attempt < max_retries:
                    if "out of memory" in err_str or "oom" in err_str:
                        # OOM: retry with fewer tokens
                        max_tokens = max(128, max_tokens // 2)
                        _logger.warning("OOM na geracao, retry com %s tokens (tentativa %d/%d)", max_tokens, attempt+1, max_retries)
                        gc.collect()
                    elif "timeout" in err_str or "time" in err_str:
                        _logger.warning("Timeout na geracao, retry (tentativa %d/%d)", attempt+1, max_retries)
                    else:
                        _logger.warning("Erro na geracao: %s, retry (tentativa %d/%d)", e, attempt+1, max_retries)
                    continue
                _logger.error("Falha na geracao apos %d tentativas: %s", max_retries, e)
                return f"❌ Erro na geração: {str(e)}"

    @staticmethod
    def _strip_think(text: str, on_think_cb=None) -> str:
        import re
        # Handle nested <think> by repeatedly stripping innermost first
        prev = None
        while prev != text:
            prev = text
            parts = re.findall(r'<think>(?:(?!<think>).)*?</think>', text, flags=re.DOTALL)
            if parts and on_think_cb:
                for part in parts:
                    content = re.sub(r'</?think>', '', part).strip()
                    if content:
                        on_think_cb(content)
            text = re.sub(r'<think>(?:(?!<think>).)*?</think>', '', text, flags=re.DOTALL)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    @staticmethod
    def _ensure_portuguese(text: str) -> str:
        """Se detectar ingles no inicio da resposta, forcja portugues."""
        if not text:
            return text
        first_words = text.strip().split()[:5]
        first_line = ' '.join(first_words).lower()
        # Palavras tipicamente inglesas que nao deveriam abrir uma resposta PT-BR
        eng_openers = (
            'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'sure', 'okay',
            'yes', 'no', 'well', 'so', 'the', 'this', 'that', 'here', 'there',
            'i think', 'i believe', 'in order', 'as a', 'to be', 'it is', 'it\'s',
            'please note', 'based on', 'according to', 'regarding', 'furthermore',
            'however', 'therefore', 'nevertheless', 'consequently',
            'of course', 'let me', 'i can', 'i will', 'i would', 'i have',
            'thank you', 'thanks', 'you can', 'you are', 'you\'re welcome',
            'welcome', 'greetings', 'how can', 'what can',
        )
        if any(first_line.startswith(e) for e in eng_openers):
            # Se tem conteudo em portugues, tenta extrair
            pt_words = ['de', 'da', 'do', 'em', 'para', 'com', 'por', 'uma', 'um',
                        'voce', 'você', 'nao', 'não', 'mais', 'mas', 'como',
                        'aqui', 'esse', 'esta', 'isso', 'isto', 'tudo', 'bem',
                        'oi', 'ola', 'olá', 'obrigado', 'obrigada']
            words = text.lower().split()
            pt_count = sum(1 for w in words if w in pt_words)
            if pt_count < 3:
                return "❌ Desculpe, preciso responder em português. " + text
        return text

    @staticmethod
    def _ensure_alternating_roles(messages: list) -> list:
        """Ensure roles strictly alternate user/assistant for llama-cpp-python.
        Preserves tool_calls and tool_call_id fields."""
        result = []
        pending_system = None
        for m in messages:
            if m.get("role") == "system":
                pending_system = (pending_system or "") + m.get("content", "")
            else:
                if pending_system:
                    msg = dict(m)
                    content = m.get("content") or ""
                    msg["content"] = f"[System]: {pending_system}\n{content}"
                    pending_system = None
                    result.append(msg)
                else:
                    result.append(dict(m))
        if pending_system and result:
            existing = result[-1].get("content") or ""
            result[-1]["content"] = existing + f"\n[System]: {pending_system}"

        merged = []
        for m in result:
            if merged and merged[-1]["role"] == m["role"] and merged[-1].get("content") is not None and m.get("content") is not None:
                merged[-1]["content"] += "\n" + m["content"]
            elif m["role"] == "tool" and not m.get("content"):
                continue
            else:
                merged.append(dict(m))

        if merged and merged[0]["role"] not in ("user", "system"):
            merged.insert(0, {"role": "user", "content": "."})

        return merged

    def chat(self, messages: list, max_tokens: int = None,
             temperature: float = None, backend: str = None, task_type: str = "general",
             tools: list = None, force_json: bool = False, timeout: float = 120.0,
             schema: dict = None) -> str:
        """Chat completion with smart backend routing, timeout, and structured output.

        Args:
            messages: Lista de mensagens no formato OpenAI
            tools: Lista de tools no formato OpenAI-compatível (opcional)
            force_json: Se True, usa response_format json_object
            timeout: Timeout em segundos para o modelo local
        """
        if backend and backend != "local":
            return llm_router.chat(messages, backend=backend, task_type=task_type,
                                    max_tokens=max_tokens, temperature=temperature)

        # Use ModelRouter only if a local model is actually loaded
        if config.MODEL_ROUTER_ENABLED and not tools and not force_json and self.loaded:
            return model_router.chat(messages, max_tokens, temperature)

        max_tokens = max_tokens or config.MODEL_MAX_TOKENS
        temperature = temperature or config.MODEL_TEMPERATURE

        # ═══ Structured Output: grammar-constrained JSON generation ═══
        if schema and config.STRUCTURED_OUTPUT_ENABLED:
            result = structured_output.generate(
                llm_chat_func=lambda msgs, **kw: self.chat(
                    msgs, backend=backend, task_type=task_type,
                    tools=tools, timeout=timeout, **kw
                ),
                messages=messages,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if result.success:
                return json.dumps(result.content, ensure_ascii=False)
            return json.dumps({"error": result.error, "fallback": True})

        try:
            if self.loaded:
                safe = self._ensure_alternating_roles(messages)
                kwargs = dict(
                    messages=safe,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=config.MODEL_TOP_P,
                    top_k=config.MODEL_TOP_K,
                    repeat_penalty=config.MODEL_REPEAT_PENALTY,
                )

                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                if force_json:
                    kwargs["response_format"] = {"type": "json_object"}

                # ═══ Timeout via threading ═══
                import threading as _thr
                result_container = []
                error_container = []

                def _inference():
                    try:
                        resp = self.model.create_chat_completion(**kwargs)
                        result_container.append(resp)
                    except Exception as e:
                        error_container.append(e)

                t = _thr.Thread(target=_inference, daemon=True)
                t.start()
                t.join(timeout=timeout)

                if t.is_alive():
                    # Force unload if stuck
                    self.unload()
                    return "❌ Modelo travou (timeout). Recarregue o modelo."

                if error_container:
                    raise error_container[0]

                response = result_container[0]
                result = response["choices"][0]["message"]

                tool_calls = result.get("tool_calls")
                if tool_calls:
                    return json.dumps({
                        "content": result.get("content", ""),
                        "tool_calls": [
                            {
                                "id": tc.get("id", ""),
                                "type": tc.get("type", "function"),
                                "function": {
                                    "name": tc.get("function", {}).get("name", ""),
                                    "arguments": tc.get("function", {}).get("arguments", "{}"),
                                },
                            }
                            for tc in tool_calls
                        ],
                    }, ensure_ascii=False)

                text = result.get("content", "")
                return self._ensure_portuguese(self._strip_think(text))

            # No local model - use LLM router (Groq, Google, etc) with parallel fallback
            backends_to_try = []
            best = llm_router.get_best_backend(task_type)
            if best and best != "local":
                backends_to_try.append(best)
            # Always try groq as fallback
            if "groq" not in backends_to_try:
                backends_to_try.append("groq")

            for b in backends_to_try:
                router_response = llm_router.chat(messages, backend=b, task_type=task_type,
                                                   max_tokens=max_tokens, temperature=temperature)
                if router_response and "Nenhum modelo" not in router_response and "Erro no backend" not in router_response:
                    return router_response

            return "❌ Nenhum backend de IA disponível. Configure uma API key (ex: GROQ_API_KEY) para usar LLM online."
        except Exception as e:
            return f"❌ Erro na geração: {str(e)}"

    def chat_stream(self, messages: list, max_tokens: int = None,
                    temperature: float = None, tools: list = None):
        """Stream chat completion token by token with timeout.

        Args:
            tools: Lista de tools no formato OpenAI-compatível (opcional)
        """
        if config.MODEL_ROUTER_ENABLED and not tools:
            yield from model_router.chat_stream(messages, max_tokens, temperature)
            return

        if not self.loaded:
            yield "❌ Modelo não carregado."
            return
        max_tokens = max_tokens or min(config.MODEL_MAX_TOKENS, 1024)
        temperature = temperature or config.MODEL_TEMPERATURE
        try:
            safe = self._ensure_alternating_roles(messages)
            kwargs = dict(
                messages=safe,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.MODEL_TOP_P,
                top_k=config.MODEL_TOP_K,
                repeat_penalty=config.MODEL_REPEAT_PENALTY,
                stream=True
            )
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            stream = self.model.create_chat_completion(**kwargs)
            full = ""
            in_think = False
            tool_calls_buffer = []
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")

                # Check for tool call deltas in stream
                tc_delta = delta.get("tool_calls")
                if tc_delta:
                    for tc in tc_delta:
                        idx = tc.get("index", 0)
                        while len(tool_calls_buffer) <= idx:
                            tool_calls_buffer.append({"id": "", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            tool_calls_buffer[idx]["id"] += tc["id"]
                        if tc.get("function", {}).get("name"):
                            tool_calls_buffer[idx]["function"]["name"] += tc["function"]["name"]
                        if tc.get("function", {}).get("arguments"):
                            tool_calls_buffer[idx]["function"]["arguments"] += tc["function"]["arguments"]

                if not content:
                    continue
                full += content
                if "<think>" in full and not in_think:
                    in_think = True
                    idx = full.index("<think>")
                    before = full[:idx]
                    if before.strip():
                        yield before
                    full = full[idx + 7:]
                if "</think>" in full and in_think:
                    in_think = False
                    idx = full.index("</think>")
                    full = full[idx + 8:]
                if not in_think and full:
                    yield full
                    full = ""

            # If we got tool calls in stream, yield them as JSON
            if tool_calls_buffer and not full.strip():
                for tc in tool_calls_buffer:
                    yield json.dumps({
                        "type": "tool_call",
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    }) + "\n"

            if not in_think and full:
                yield full
        except Exception as e:
            yield f"❌ Erro: {str(e)}"

    def unload(self):
        """Unload the model to free memory."""
        self.model = None
        self.loaded = False
        self.model_path = None
        import gc
        gc.collect()


# ─── Conversation Manager ─────────────────────────────────────

@dataclass
class Message:
    role: str  # "user", "assistant", "system", "tool"
    content: str
    tool_name: str = ""
    tool_result: str = ""
    timestamp: float = field(default_factory=time.time)


class ConversationManager:
    """Manages conversation history and context with Episodic Memory (Fable 5-style).

    Integrates with EpisodicMemory for long context management:
    - Working memory: últimos ~50 turnos no contexto ativo
    - Episodic memory: turnos antigos são sumarizados e armazenados
    - Context assembly: working + episodic relevante são injetados no system prompt
    """

    def __init__(self, max_history: int = 50, use_episodic_memory: bool = True):
        self._lock = threading.RLock()  # RLock para evitar deadlock
        self.messages: list[Message] = []
        self.max_history = max_history
        # Escolhe prompt base conforme tamanho do modelo
        if config.USE_LIGHT_PROMPT:
            self._base_system_prompt = config.SYSTEM_PROMPT_LIGHT
            _logger.info("System prompt: LIGHT (%d chars, modelo pequeno < %.1fB params)", len(config.SYSTEM_PROMPT_LIGHT), config.SMALL_MODEL_THRESHOLD)
        else:
            self._base_system_prompt = config.SYSTEM_PROMPT
            _logger.info("System prompt: FULL (%d chars)", len(config.SYSTEM_PROMPT))
        self._tokenizer = None
        self.use_episodic = use_episodic_memory
        self._episodic_memory = None
        # Cache for system prompt parts that rarely change
        self._cached_episodic_ctx = ""
        self._cached_personal_ctx = ""
        self._cached_learned_ctx = ""
        self._cache_time = 0
        self._cache_ttl = 5  # rebuild every 5 messages
        self._cached_system_prompt = ""
        self._system_prompt_counter = 0

    def _get_episodic_memory(self):
        if self._episodic_memory is None and self.use_episodic:
            try:
                from core.episodic_memory import episodic_memory
                self._episodic_memory = episodic_memory
            except ImportError:
                self._episodic_memory = False
        return self._episodic_memory if self._episodic_memory is not False else None

    def _get_stateful_session(self):
        if not hasattr(self, '_stateful_session') or self._stateful_session is None:
            try:
                from core.stateful_session import stateful_session
                self._stateful_session = stateful_session
            except ImportError:
                self._stateful_session = None
        return self._stateful_session

    def _get_kairos(self):
        if not hasattr(self, '_kairos') or self._kairos is None:
            try:
                from core.kairos_dreaming import kairos
                self._kairos = kairos
            except ImportError:
                self._kairos = None
        return self._kairos

    def _get_proactive_engine(self):
        if not hasattr(self, '_proactive_engine') or self._proactive_engine is None:
            try:
                from core.proactive_intelligence import proactive_engine
                self._proactive_engine = proactive_engine
            except ImportError:
                self._proactive_engine = None
        return self._proactive_engine

    @property
    def system_prompt(self) -> str:
        self._system_prompt_counter += 1
        if self._cached_system_prompt and self._system_prompt_counter % self._cache_ttl != 1:
            return self._cached_system_prompt

        parts = [self._base_system_prompt]

        # ═══ Project Rules (AGENTS.md) - inject coding standards, test commands, etc. ═══
        try:
            ruleset = project_rules.load_rules()
            if ruleset.rules:
                rules_block = []
                coding = ruleset.get_coding_standards()
                if coding:
                    rules_block.append(coding)
                test_cmds = ruleset.get_test_commands()
                if test_cmds:
                    rules_block.append(f"Test commands: {', '.join(test_cmds)}")
                val_cmds = ruleset.get_validation_commands()
                if val_cmds:
                    rules_block.append(f"Validation: {', '.join(val_cmds)}")
                if rules_block:
                    parts.append(f"## Project Rules (AGENTS.md):\n{chr(10).join('- ' + l for l in rules_block)}")
        except Exception:
            _logger.warning("project_rules.load_rules() failed, skipping rules injection", exc_info=True)

        # Use cache for expensive calls, refresh periodically
        if len(self.messages) % self._cache_ttl == 1 or not self._cached_episodic_ctx:
            em = self._get_episodic_memory()
            if em and self.messages:
                last_input = self.messages[-1].content if self.messages else ""
                episodic_ctx = em.get_relevant_context(last_input, n_episodic=1, include_working=False)
                self._cached_episodic_ctx = f"## Contexto de Sessoes Anteriores\n{episodic_ctx[:800]}" if episodic_ctx and "[Nenhum" not in episodic_ctx else ""
            # Personal context (cached)
            self._cached_personal_ctx = profile.build_personal_context() or ""
            # Learned context (cached)
            learned_ctx = learning.build_learned_context() or ""
            self._cached_learned_ctx = f"## Conhecimento Aprendido:\n{learned_ctx}" if learned_ctx else ""

        if self._cached_episodic_ctx:
            parts.append(self._cached_episodic_ctx)
        if self._cached_personal_ctx:
            parts.append(self._cached_personal_ctx)
        if self._cached_learned_ctx:
            parts.append(self._cached_learned_ctx)

        # Online/offline is cheap - always check
        is_online = online.update_status()
        parts.append(f"\n## Modo Atual: {'🟢 ONLINE' if is_online else '🔴 OFFLINE (usando cache local)'}")

        # Para modelos pequenos, pula injections opcionais para reduzir ruido
        if not config.USE_LIGHT_PROMPT:
            # Personalidade do assistente com templates dinâmicos
            try:
                from core.personality import personality as ai_personality
                from core.prompt_templates import build_prompt_suffix
                personality_dict = ai_personality.to_dict()
                task_type = getattr(self, '_current_task_type', 'general')
                prompt_suffix = build_prompt_suffix(personality_dict, task_type)
                parts.append(f"\n## Personalidade:\n{ai_personality.get_system_prompt_suffix()}")
                parts.append(f"\n## Tom e Estilo:\n{prompt_suffix}")
            except Exception:
                _logger.warning("personality/prompt_templates injection failed, skipping", exc_info=True)

            # Reflexão de interações anteriores (lições aprendidas)
            try:
                from core.reflection_loop import reflection_loop as ref_loop
                ref_ctx = ref_loop.get_reflection_context()
                if ref_ctx:
                    parts.append(f"\n{ref_ctx}")
            except Exception:
                _logger.warning("reflection_loop.get_reflection_context() failed, skipping", exc_info=True)

        # Adaptive Context: histórico comprimido de segmentos antigos
        if config.ADAPTIVE_CONTEXT_ENABLED:
            try:
                last_input = self.messages[-1].content if self.messages else ""
                relevant = adaptive_context.get_relevant_history(last_input, max_segments=3)
                if relevant:
                    parts.append("## Histórico Relevante Comprimido:\n" + "\n".join(relevant[:500] for relevant in relevant))
            except Exception:
                _logger.warning("adaptive_context.get_relevant_history() failed, skipping", exc_info=True)

        # Para modelos pequenos, pula contextos opcionais para reduzir ruido
        if not config.USE_LIGHT_PROMPT:
            # ═══ NOVO: Contexto Stateful (projetos, preferências, decisões) ═══
            try:
                stateful_ctx = self._get_stateful_session().get_canonical_context_block()
                if stateful_ctx:
                    parts.append(stateful_ctx)
            except Exception:
                _logger.warning("stateful_session.get_canonical_context_block() failed, skipping", exc_info=True)

            # ═══ NOVO: Insights do Kairos (sonho noturno) ═══
            try:
                kairos_ctx = self._get_kairos().get_insights_context()
                if kairos_ctx:
                    parts.append(kairos_ctx)
            except Exception:
                _logger.warning("kairos.get_insights_context() failed, skipping", exc_info=True)

        # ═══ NOVO: Adaptação proativa aos padrões do usuário ═══
        # Para modelos pequenos (< 3B), pula adaptacao proativa para reduzir ruido
        if not config.USE_LIGHT_PROMPT:
            try:
                proactive_ctx = self._get_proactive_engine().get_user_context_adaptation()
                if proactive_ctx:
                    parts.append(proactive_ctx)
            except Exception:
                _logger.warning("proactive_engine.get_user_context_adaptation() failed, skipping", exc_info=True)

        result = "\n\n".join(parts)
        self._cached_system_prompt = result
        return result

    def add_user_message(self, content: str):
        with self._lock:
            self.messages.append(Message(role="user", content=content))
            self._trim()
        # Fable 5: Add to episodic memory (outside lock to avoid nested locking)
        self._add_to_episodic(content, agent="user", task_type="user_input")
        if config.ADAPTIVE_CONTEXT_ENABLED:
            try:
                adaptive_context.add_segment(content, segment_type="conversation", relevance=1.0)
            except Exception:
                _logger.warning("adaptive_context.add_segment() failed in add_user_message", exc_info=True)
        # ═══ Stateful + Kairos tracking (handled by AIAgent) ═══
        pass

    def add_assistant_message(self, content: str):
        with self._lock:
            self.messages.append(Message(role="assistant", content=content))
            self._trim()
        # Fable 5: Add to episodic memory (outside lock to avoid nested locking)
        self._add_to_episodic(content, agent="assistant", task_type="assistant_response")
        if config.ADAPTIVE_CONTEXT_ENABLED:
            try:
                adaptive_context.add_segment(content, segment_type="conversation", relevance=1.0)
            except Exception:
                _logger.warning("adaptive_context.add_segment() failed in add_assistant_message", exc_info=True)
        # ═══ Stateful tracking (handled by AIAgent) ═══
        pass

    def add_tool_result(self, tool_name: str, result: str):
        with self._lock:
            self.messages.append(Message(
                role="tool", content=result,
                tool_name=tool_name, tool_result=result
            ))
            self._trim()

    def _add_to_episodic(self, content: str, agent: str = "", task_type: str = ""):
        """Add content to episodic memory working tier (Fable 5-style)."""
        em = self._get_episodic_memory()
        if em and content:
            try:
                em.add_to_working(content, agent=agent, task_type=task_type)
            except Exception:
                _logger.warning("episodic_memory.add_to_working() failed", exc_info=True)

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (~4 chars per token for Portuguese). Fast, no external deps."""
        return max(1, len(text) // 4)

    def get_chat_messages(self) -> list:
        system_prompt = self.system_prompt
        _prompt_type = "LIGHT" if config.USE_LIGHT_PROMPT else "FULL"
        _logger.info("Request (get_chat_messages) - System prompt: %s (%d chars, source: ConversationManager)", _prompt_type, len(system_prompt))
        msgs = [{"role": "system", "content": system_prompt}]

        if config.PROMPT_CACHE_ENABLED:
            prompt_cache.check_system_prompt(system_prompt)

        system_tokens = self._estimate_tokens(system_prompt)
        max_ctx = getattr(config, 'MODEL_CONTEXT_SIZE', 2048)
        reserve = 512
        available = max_ctx - system_tokens - reserve

        recent = []
        older = []
        cutoff = time.time() - 3600
        for m in self.messages:
            if m.timestamp > cutoff:
                recent.append(m)
            else:
                older.append(m)

        temp = []
        used = 0
        for m in reversed(recent):
            if m.role in ("user", "assistant"):
                role, content = m.role, m.content
            elif m.role == "tool":
                role, content = "system", f"[Ferramenta '{m.tool_name}']:\n{m.content[:1500]}"
            else:
                continue
            tokens = self._estimate_tokens(content) + 10
            if used + tokens > available and temp:
                break
            used += tokens
            temp.append((role, content))

        # Auto-trigger summarization when context hits 70% threshold
        context_usage_ratio = used / max(1, available)
        if context_usage_ratio >= 0.7 and older:
            # Compress older messages using ContextSummarizer
            try:
                from core.context_summarizer import context_summarizer
                # Target: fit older context into remaining 30% of available space
                older_budget = int(available * 0.3)
                result = context_summarizer.summarize_messages(
                    messages=older[-30:],
                    target_tokens=older_budget,
                    estimate_fn=self._estimate_tokens,
                )
                if result.summary_text and result.compressed_tokens < older_budget:
                    temp.append(("system", result.summary_text))
                    used += result.compressed_tokens
            except ImportError:
                # Fallback: include older messages truncated
                remaining = available - used
                for m in reversed(older[-20:]):
                    if m.role in ("user", "assistant"):
                        role, content = m.role, m.content[:500]
                    elif m.role == "tool":
                        role, content = "system", f"[Ferramenta '{m.tool_name}']:\n{m.content[:300]}"
                    else:
                        continue
                    tokens = self._estimate_tokens(content) + 10
                    if used + tokens > remaining:
                        break
                    used += tokens
                    temp.append((role, content))

        for role, content in reversed(temp):
            msgs.append({"role": role, "content": content})

        if config.PROMPT_CACHE_ENABLED:
            prompt_cache.check_messages(msgs)

        return msgs

    def clear(self):
        self.messages.clear()
        if config.PROMPT_CACHE_ENABLED:
            prompt_cache.reset()
        # Fable 5: Clear working memory but keep episodic + archival
        em = self._get_episodic_memory()
        if em:
            try:
                em.clear_working()
            except Exception:
                _logger.warning("episodic_memory.clear_working() failed", exc_info=True)

    def _trim(self):
        if len(self.messages) > self.max_history:
            overflow = self.messages[:len(self.messages) - self.max_history]
            self._compact_and_summarize(overflow)
            self.messages = self.messages[-self.max_history:]

    def _compact_and_summarize(self, old_messages: list):
        """Compact old messages into an intelligent summary.
        
        Uses ContextSummarizer (Fable 5-style) for multi-tier compression:
        1. Extractive: key sentences, decisions, facts
        2. Adaptive: compress verbose sections
        3. Preserve: code blocks, tool results, decisions
        """
        if not old_messages:
            return
        try:
            from core.context_summarizer import context_summarizer
            # Allocate more budget for code-heavy conversations
            code_msgs = sum(1 for m in old_messages if '```' in m.content)
            budget = 400 + (code_msgs * 150)
            result = context_summarizer.summarize_messages(
                messages=old_messages,
                target_tokens=min(budget, 1200),
                estimate_fn=self._estimate_tokens,
            )
            summary = result.summary_text
            if not summary:
                summary = "[Histórico compactado]"
        except ImportError:
            # Fallback: simple topic extraction
            user_msgs = [m for m in old_messages if m.role == "user"]
            asst_msgs = [m for m in old_messages if m.role == "assistant"]
            if not user_msgs:
                return
            topics = [m.content[:100].strip() for m in user_msgs[:5] if m.content[:100].strip()]
            summary = f"[Histórico compactado]: {', '.join(topics)}"
            if asst_msgs:
                summary += f" | Última resposta: {asst_msgs[-1].content[:200]}"
        with self._lock:
            self.messages.insert(0, Message(role="system", content=summary))

    def save(self, path: str):
        """Save conversation to file."""
        data = [{
            "role": m.role,
            "content": m.content,
            "tool_name": m.tool_name,
            "timestamp": m.timestamp
        } for m in self.messages]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """Load conversation from file."""
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.messages = [Message(**d) for d in data]


# ─── Tool Parser ──────────────────────────────────────────────

def parse_tool_calls(text: str) -> list:
    """Parse tool calls from AI output.
    
    Supports formats:
    - ```tool_name\n{json params}\n```
    - <tool name="x">{"param": "val"}</tool>
    - <tool_call>{"name":"x","arguments":{...}}</tool_call>
    - [TOOL: tool_name] {"param": "val"}
    """
    calls = []

    # Format 1: ```tool_name\n{json}\n```
    pattern1 = r'```(\w+)\s*\n(.*?)\n```'
    for match in re.finditer(pattern1, text, re.DOTALL):
        tool_name = match.group(1)
        raw = match.group(2).strip()
        if not raw:
            _logger.warning("Tool '%s' format 1: empty JSON params, skipping", tool_name)
            continue
        try:
            params = json.loads(raw)
            if tool_name in TOOLS:
                calls.append({"tool": tool_name, "params": params})
        except json.JSONDecodeError:
            _logger.warning("Tool '%s' format 1: invalid JSON (%.150s)", tool_name, raw)

    # Format 2: <tool name="x">{json}</tool>
    pattern2 = r'<tool\s+name="(\w+)">(.*?)</tool>'
    for match in re.finditer(pattern2, text, re.DOTALL):
        tool_name = match.group(1)
        raw = match.group(2).strip()
        if not raw:
            _logger.warning("Tool '%s' format 2: empty JSON params, skipping", tool_name)
            continue
        try:
            params = json.loads(raw)
            if tool_name in TOOLS:
                calls.append({"tool": tool_name, "params": params})
        except json.JSONDecodeError:
            _logger.warning("Tool '%s' format 2: invalid JSON (%.150s)", tool_name, raw)

    # Format 3: <tool_call>{"name":"x","arguments":{...}}</tool_call>
    pattern3 = r'<tool_call>(.*?)</tool_call>'
    for match in re.finditer(pattern3, text, re.DOTALL):
        raw = match.group(1).strip()
        if not raw:
            _logger.warning("Tool format 3: empty content, skipping")
            continue
        try:
            data = json.loads(raw)
            tool_name = data.get("name", "")
            arguments = data.get("arguments", {})
            if isinstance(arguments, str):
                arg_raw = arguments.strip()
                if not arg_raw:
                    _logger.warning("Tool '%s' format 3: empty arguments string, using empty dict", tool_name)
                    arguments = {}
                else:
                    arguments = json.loads(arg_raw)
            if tool_name in TOOLS:
                calls.append({"tool": tool_name, "params": arguments})
        except (json.JSONDecodeError, TypeError):
            _logger.warning("Tool format 3: invalid JSON (%.150s)", raw)

    # Format 4: [TOOL: tool_name] {json}
    pattern4 = r'\[TOOL:\s*(\w+)\]\s*(\{.*?\})'
    for match in re.finditer(pattern4, text, re.DOTALL):
        tool_name = match.group(1)
        raw = match.group(2).strip()
        if not raw:
            _logger.warning("Tool '%s' format 4: empty JSON params, skipping", tool_name)
            continue
        try:
            params = json.loads(raw)
            if tool_name in TOOLS:
                calls.append({"tool": tool_name, "params": params})
        except json.JSONDecodeError:
            _logger.warning("Tool '%s' format 4: invalid JSON (%.150s)", tool_name, raw)

    return calls


# ─── Main AI Agent ────────────────────────────────────────────

class AIAgent:
    """Main AI agent that orchestrates LLM, tools, conversation, and multi-agent system."""

    def __init__(self) -> None:
        self.llm = LLMEngine()
        self.conversation = ConversationManager()
        self.max_tool_rounds = config.FUNCTION_CALLING_MAX_ROUNDS
        self.tools_mode = False
        self.on_thinking: Optional[Callable] = None
        self.on_thinking_content: Optional[Callable] = None
        self.on_tool_call: Optional[Callable] = None
        self.on_tool_result: Optional[Callable] = None
        self.on_response: Optional[Callable] = None
        self.on_status: Optional[Callable] = None
        self.on_token: Optional[Callable] = None
        self.on_agent_stream: Optional[Callable] = None
        self.on_human_checkpoint: Optional[Callable] = None
        self._human_checkpoint_pending = None
        self._human_checkpoint_response = None
        self._human_checkpoint_event = threading.Event()
        self._conversation_count = 0
        self._sleep_threshold = getattr(config, 'MEMORY_SLEEP_INTERVAL', 20)
        self._escalating = False
        self._cancel_requested = False

        # ─── Multi-Agent System ───────────────────────────────
        self.multi_agent_mode = True
        self.orchestrator = None
        self._agents_initialized = False
        self.agents = {}
        self.llm_router = None  # lazy init
        self.memory_store = memory_store
        self.self_modifier = self_modifier
        self.plugin_loader = plugin_loader
        # ─── Fable 5 Systems ────────────────────────────────────
        self.episodic_memory = episodic_memory
        self.tool_cache = tool_cache
        self.mcp_server = None  # lazy init
        self.dynamic_router = None  # lazy init

        # ─── Lazy-init all heavy systems (imported on demand) ──
        if not os.environ.get("MYTHOS_QUICK_INIT"):
            self._init_lazy_systems()

        # ─── Conecta Function Calling Engine ao LLM ─────────────
        function_calling.set_llm(self.llm)

        # ─── Conecta LLM Router ao engine LLM para local inference ──
        llm_router.set_engine_llm(self.llm)

        # ─── Modelo rapido 0.6B para saudações (lazy-load) ─────
        self._fast_llm = None

        # ─── Auto-load local model (deferred) ────────────────
        # Skip local model loading if in cloud mode (uses Groq/Gemini instead)
        inference_backend = getattr(config, 'INFERENCE_BACKEND', 'auto')
        myt_mode = os.environ.get('MYTHOS_MODE', 'auto')
        
        if inference_backend == "cloud" or myt_mode == "cloud":
            _logger.info("Modo CLOUD ativo - pulando carregamento de modelo local")
            _logger.info("Usando Groq/Gemini para inferência (muito mais rápido!)")
        else:
            local_path = getattr(config, 'LOCAL_MODEL_PATH', '')
            if local_path and os.path.exists(local_path):
                def _deferred_load():
                    try:
                        _logger.info("Carregando modelo local: %s", os.path.basename(local_path))
                        self.llm.load_model(local_path)
                        if self.llm.loaded:
                            _logger.info("Modelo local pronto! %s", os.path.basename(local_path))
                            cognition.update_model_status(True)
                            draft_path = getattr(config, 'FAST_MODEL_PATH', '')
                            if draft_path and os.path.exists(draft_path):
                                self.llm.load_draft_model(draft_path)
                                cognition.update_model_status(True, is_fast=True)
                            # Connect agent bridge for better tool calling
                            try:
                                from core.agent_bridge import agent_bridge
                                agent_bridge.set_model(self.llm.model)
                                _logger.info("Agent Bridge conectado ao modelo local")
                            except Exception:
                                pass
                    except Exception as e:
                        _logger.error("Erro ao carregar modelo local: %s", e)
                        cognition.handle_crash(e, "model_load")
                threading.Thread(target=_deferred_load, daemon=True, name="model-loader").start()

        # ═══ Register crash handler no cognition ═══
        cognition.register_crash_handler(self._on_system_crash)
        import atexit
        atexit.register(cognition.shutdown)

        # ═══ NOVO: Iniciar loops automáticos (Kairos + Autogenesis) ═══
        try:
            self._get_kairos().start_auto_dream_loop()
            _logger.info("Kairos Dreaming System loop automatico iniciado")
        except Exception:
            _logger.warning("kairos.start_auto_dream_loop() failed", exc_info=True)
        try:
            self._get_autogenesis().start_auto_evolution_loop()
            _logger.info("Autogenesis Evolution loop automatico iniciado")
        except Exception:
            _logger.warning("autogenesis.start_auto_evolution_loop() failed", exc_info=True)

    # ─── Lazy system initializers (imported on demand, never at module level) ──

    def _get_llm_router(self):
        if self.llm_router is None:
            from llm.llm_router import router as llm_router
            self.llm_router = llm_router
        return self.llm_router

    def _get_mcp_server(self):
        if self.mcp_server is None:
            from llm.mcp_server import mcp_server
            self.mcp_server = mcp_server
        return self.mcp_server

    def _get_dynamic_router(self):
        if self.dynamic_router is None:
            from llm.dynamic_router import dynamic_router
            self.dynamic_router = dynamic_router
        return self.dynamic_router

    def _get_kairos(self):
        if not hasattr(self, '_kairos') or self._kairos is None:
            from core.kairos_dreaming import kairos
            self._kairos = kairos
        return self._kairos

    def _get_autogenesis(self):
        if not hasattr(self, '_autogenesis') or self._autogenesis is None:
            from core.autogenesis_evolution import autogenesis
            self._autogenesis = autogenesis
        return self._autogenesis

    def _get_proactive_engine(self):
        if not hasattr(self, '_proactive_engine') or self._proactive_engine is None:
            from core.proactive_intelligence import proactive_engine
            self._proactive_engine = proactive_engine
        return self._proactive_engine

    def _get_stateful_session(self):
        if not hasattr(self, '_stateful_session') or self._stateful_session is None:
            from core.stateful_session import stateful_session
            self._stateful_session = stateful_session
        return self._stateful_session

    def _init_lazy_systems(self):
        """Initialize all heavy AI systems with lazy imports to avoid startup bottleneck."""
        from llm.llm_router import router as llm_router
        self.llm_router = llm_router
        from llm.mcp_server import mcp_server
        self.mcp_server = mcp_server
        from llm.dynamic_router import dynamic_router
        self.dynamic_router = dynamic_router

        from core.moe_mla import moe_mla_engine
        self.moe_mla = moe_mla_engine
        if config.MOE_ENABLED:
            _logger.info("MoE enabled: %d experts, top-%d", config.MOE_NUM_EXPERTS, config.MOE_TOP_K_EXPERTS)
        if config.MLA_ENABLED:
            _logger.info("MLA enabled: kv_lora_rank=%d", config.MLA_KV_LORA_RANK)

        from core.long_context import long_context_engine
        self.long_context = long_context_engine
        _logger.info("LongContext: method=%s, max=%d tokens",
                     self.long_context.config.method.value,
                     self.long_context.config.max_context_length)

        from core.constitutional_ai import constitution
        from core.rlaif_pipeline import rlaif_pipeline
        self.constitutional_ai = constitution
        self.rlaif = rlaif_pipeline
        _logger.info("Constitutional AI + RLAIF initialized")

        from core.memory_llm import hippo_rag, memory_llm, zep_engine
        self.hippo_rag = hippo_rag
        self.memory_llm = memory_llm
        self.zep = zep_engine
        _logger.info("HippoRAG 2 + MemoryLLM + Zep initialized")

        from core.agentic_rag import agentic_rag
        self.agentic_rag = agentic_rag
        _logger.info("Agentic RAG initialized")

        from core.inference_optimizer import inference_optimizer
        self.inference_optimizer = inference_optimizer
        _logger.info("Inference Optimizer initialized")

        from core.speculative_decoding import speculative_decoder
        self.speculative_decoder = speculative_decoder
        _logger.info("Multi-Token Prediction (MTP) initialized")

        from core.test_time_scaling import test_time_scaling
        self.test_time_scaling = test_time_scaling
        _logger.info("Test-Time Scaling + DeepSeek-R1 RL Reasoning initialized")

        from core.coding_agent_intelligence import (
            IntegratedCodingAgent, agent_swarm, parallel_executor,
            safety_classifier_2stage, react_loop, lint_test_reflection,
        )
        self.coding_agent = IntegratedCodingAgent(root_path=".")
        self.agent_swarm = agent_swarm
        self.parallel_executor = parallel_executor
        self.safety_classifier_2stage = safety_classifier_2stage
        self.react_loop = react_loop
        self.lint_test_reflection = lint_test_reflection
        _logger.info("Coding Agent Intelligence initialized")

        from core.coding_agent_evolution import (
            CodingAgentEvolution, three_tier_hierarchy, event_communication,
            virtual_editor, six_tier_compactor, context_budget, yolo_hooks,
            phase_model_switching, conversation_hygiene,
        )
        self.coding_evolution = CodingAgentEvolution(root_path=".")
        self.three_tier_hierarchy = three_tier_hierarchy
        self.event_communication = event_communication
        self.virtual_editor = virtual_editor
        self.six_tier_compactor = six_tier_compactor
        self.context_budget = context_budget
        self.yolo_hooks = yolo_hooks
        self.phase_model_switching = phase_model_switching
        self.conversation_hygiene = conversation_hygiene
        self.scratchpad = self.coding_evolution.scratchpad
        _logger.info("Coding Agent Evolution initialized")

        from core.coding_agent_master import master_orchestrator
        self.master_orchestrator = master_orchestrator
        _logger.info("Coding Agent Master initialized")

        from core.knowledge_loader import knowledge_base
        self.knowledge_base = knowledge_base
        self.knowledge_base.load_all()
        kb_stats = self.knowledge_base.get_stats()
        _logger.info("Knowledge Base loaded: %d code patterns, %d problems, %d Q&A, %d commands",
                     kb_stats.get("code_patterns", 0), kb_stats.get("problems", 0),
                     kb_stats.get("qa", 0), kb_stats.get("commands", 0))

        from core.framework_integrator import framework_integrator
        self.framework_integrator = framework_integrator
        fw_stats = self.framework_integrator.get_stats()
        _logger.info("Framework Integrator: %d/%d frameworks available",
                     fw_stats.get("available", 0), fw_stats.get("total_frameworks", 7))

        from core.crewai_agents import crewai_agents
        self.crewai_agents = crewai_agents
        _logger.info("CrewAI Agents: %s", self.crewai_agents.get_stats())

        from core.dspy_signatures import dspy_modules
        self.dspy_modules = dspy_modules
        _logger.info("DSPy Modules: %s", self.dspy_modules.get_stats())

        from core.smolagents_integration import smolagents_manager
        self.smolagents = smolagents_manager
        _logger.info("SmolAgents: %s", self.smolagents.get_stats())

    def _ensure_agents(self):
        """Lazy-init agents only when first needed (not at import time)."""
        if self._agents_initialized:
            return
        self._agents_initialized = True

        classes = _get_agent_classes()
        OrchestratorAgent = classes["OrchestratorAgent"]

        self.orchestrator = OrchestratorAgent()
        agent_bus.register("Orquestrador", self.orchestrator)

        agent_classes = [
            classes["CoderAgent"],
            classes["CreatorAgent"],
            classes["ClonerAgent"],
            classes["LearnerAgent"],
            classes["WebScraperAgent"],
            classes["PlannerAgent"],
            classes["AnalyzerAgent"],
            classes["EvolverAgent"],
            classes["MediaAgent"],
            classes["ProjectManagerAgent"],
        ]

        agents_list = [cls() for cls in agent_classes]
        for agent in agents_list:
            self.agents[agent.name] = agent
            self.orchestrator.register_agent(agent)

        self._init_advanced_systems()
        self._init_intelligence_layer()

        # ─── Register agents in MCP Server ─────────────────────
        self._init_mcp_server(agents_list)

        # ─── Fable 5: Register Adversarial Agent ────────────────
        self._register_adversarial_agent()

        if self.on_status:
            self.on_status(f"Sistema multi-agente ativo: {len(agents_list)} agentes especializados")

    def _init_mcp_server(self, agents_list):
        """Register all agents as MCP tools for standardized protocol (Fable 5-style)."""
        try:
            from llm.mcp_server import mcp_server
            mcp_server.register_agent(self.orchestrator.name, self.orchestrator)
            for agent in agents_list:
                mcp_server.register_agent(agent.name, agent)
            if self.on_status:
                self.on_status(
                    f"MCP Server ativo: {len(agents_list) + 1} agentes "
                    f"registrados como ferramentas padronizadas"
                )
        except Exception as e:
            if self.on_status:
                self.on_status(f"⚠️ MCP Server: {e}")

    def _register_adversarial_agent(self):
        """Register the AdversarialAgent in MCP and orchestrator (Fable 5-style)."""
        try:
            # Register in MCP Server for standardized access
            self.mcp_server.register_agent(
                adversarial_agent.name,
                adversarial_agent,
            )
            # Wire into orchestrator's self-verification loop
            if hasattr(self.orchestrator, 'self_verification'):
                self.orchestrator.self_verification = self_verification
            if self.on_status:
                self.on_status(
                    f"Adversarial Agent registrado - "
                    f"verificação automática de resultados ativa"
                )
        except Exception as e:
            if self.on_status:
                self.on_status(f"⚠️ Adversarial Agent: {e}")

    def _init_intelligence_layer(self):
        """Wire up the LLM intelligence layer and collaborative pipeline."""
        collaborative_pipeline.set_orchestrator(self.orchestrator)
        try:
            stats = llm_intelligence.get_stats()
            available = [b["backend"] for b in self.llm_router.get_available_backends_report()
                         if b.get("available") and b.get("key_configured") and b["backend"] != "local"]
            if available:
                msg = f"Cérebro IA ativo: {len(available)} LLMs conectados ({', '.join(available)})"
                self.memory_store.add(msg, entry_type="system", tags=["llm", "intelligence"])
                if self.on_status:
                    self.on_status(msg)
        except Exception:
            _logger.warning("llm_intelligence layer initialization failed", exc_info=True)

    def _init_advanced_systems(self):
        self.memory_store.add(
            "Mythos AI iniciado com sistema multi-agente",
            entry_type="system",
            tags=["mythos", "init", "multi-agent"],
            importance=0.9,
        )
        try:
            available_backends = llm_router.get_available_backends_report()
            online_backends = [b["backend"] for b in available_backends if b["available"] and b["backend"] != "local"]
            if online_backends:
                msg = f"Backends IA disponiveis: {', '.join(online_backends)}"
                self.memory_store.add(msg, entry_type="system", tags=["llm", "backends"])
                if self.on_status:
                    self.on_status(msg)
        except Exception:
            _logger.warning("llm_router backends report failed in advanced systems init", exc_info=True)

    def _should_use_agents(self, user_input: str) -> bool:
        if not self.multi_agent_mode:
            return False
        if not self.llm.loaded and not self._has_online_backend():
            return False
        lower = user_input.lower().strip()
        if len(lower) < 5:
            return False

        # Skip agents for simple conversation / greetings / questions
        simple_patterns = [
            'ola', 'oi', 'hey', 'bom dia', 'boa tarde', 'boa noite',
            'qual', 'quem', 'como', 'onde', 'quando', 'por que',
            'diga', 'fale', 'conte', 'responda',
            'obrigado', 'valeu', 'brigado',
            'tudo bem', 'como vai', 'blz',
        ]
        if any(lower.startswith(p) or lower == p for p in simple_patterns):
            return False

        # Multi-word task keywords - use agents only for complex multi-domain tasks
        simple_keywords = [
            'clone', 'clonar', 'clona',
            'baixar', 'baixe', 'download',
            'git clone', 'github', 'gitlab',
        ]
        for kw in simple_keywords:
            if kw in lower:
                return False

        complex_keywords = [
            'criar', 'crie', 'gere', 'gerar', 'construa', 'desenvolva',
            'codigo', 'programa', 'script', 'automacao',
            'pesquise', 'pesquisar', 'buscar', 'procure',
            'execute', 'executar', 'rode', 'instale', 'instalar',
            'site', 'pagina web', 'website', 'app',
            'analise', 'analise isto', 'revise',
            'imagem', 'foto', 'video',
            'traduza', 'traduzir',
            'plano', 'planeje', 'planejar', 'aula',
            'configure', 'configurar', 'setup',
        ]
        if not any(kw in lower for kw in complex_keywords):
            task_type = detect_task_type(user_input)
            if task_type == "general":
                return False

        return True

    def _has_online_backend(self) -> bool:
        """Check if any online LLM backend is available."""
        try:
            backends = llm_router.get_available_backends_report()
            return any(b.get("available") and b["backend"] != "local" and b.get("key_configured") for b in backends)
        except Exception:
            return False

    def _on_system_crash(self, error: Exception, context: str = ""):
        """Callback registered with cognition for crash recovery."""
        _logger.info("Crash handler called: %s", type(error).__name__)
        # Se o modelo crashou, tenta liberar e recarregar
        if "model" in str(error).lower() or "llama" in str(error).lower():
            try:
                self.llm.unload_model()
            except Exception:
                _logger.warning("Model unload after crash failed", exc_info=True)

    def _process_with_agents(self, user_input: str, rag_context: str = "") -> str:
        self._ensure_agents()

        if self.on_status:
            self.on_status("Orquestrador analisando com LLM...")

        if self.on_thinking:
            self.on_thinking("Delegando para agentes especializados via LLM...")

        # Inject RAG context into task description for agents
        enriched_input = user_input
        if rag_context:
            enriched_input = f"{user_input}\n\n[Contexto relevante]:\n{rag_context[:2000]}"

        # Use interleaved thinking (think→tool→read→think loop) as default
        # entry point for complex queries. Falls back to auto_delegate
        # internally when thinking is disabled.
        result = self.orchestrator.think_and_act(enriched_input)

        system_status = self.orchestrator.get_system_status()

        response_parts = []

        # Check for LLM-synthesized response first
        synthesized = result.get("synthesized_response")
        if synthesized:
            self.conversation.add_assistant_message(synthesized)
            return synthesized

        # Check for interleaved thinking answer
        thinking_answer = result.get("final_answer")
        if thinking_answer:
            self.conversation.add_assistant_message(thinking_answer)
            return thinking_answer

        # Check for collaborative pipeline result
        if result.get("result") and not result.get("steps"):
            # Pipeline result
            response_parts.append(f"  Missão concluída via pipeline colaborativo!\n")
            response_parts.append(f"\n{result['result']}")
            response_parts.append(f"\n---")
            backend_info = llm_intelligence.get_stats()
            by_backend = backend_info.get("by_backend", {})
            if by_backend:
                response_parts.append(f"⚡ LLMs utilizados: {', '.join(f'{k}({v})' for k, v in by_backend.items())}")
            response_parts.append(f"⏱️ Tempo: {result.get('elapsed', 0):.1f}s")
            return "\n".join(response_parts)

        if result.get("success"):
            response_parts.append(f"  Missão concluída por {len(system_status['agents'])} agentes interconectados!\n")

            agents_status = system_status.get("agents", {})
            for agent_name, status in agents_status.items():
                if status.get("total_tasks", 0) > 0:
                    response_parts.append(f"  • {agent_name}: {status['total_tasks']} tarefas, {status['success_rate']} sucesso, confiança {status['confidence']}")

            if "analysis" in result:
                analysis = result["analysis"]
                llm_tag = " [LLM]" if analysis.get("llm_powered") else " [keyword]"
                response_parts.append(f"\n  Análise: {analysis.get('type', 'general')}{llm_tag}")

            results_list = result.get("results", [result]) if isinstance(result.get("results"), list) else [result]
            for r in results_list:
                if isinstance(r, dict):
                    if r.get("result"):
                        inner = r["result"]
                        if isinstance(inner, dict):
                            for key in ["message", "output", "summary", "content", "visual_url", "project_path", "filepath"]:
                                if key in inner:
                                    response_parts.append(f"\n{inner[key]}")
                                    break
                    if r.get("message"):
                        response_parts.append(f"\n{r['message']}")
                    if r.get("project_path"):
                        response_parts.append(f"  Projeto: {r['project_path']}")
                    if r.get("filepath"):
                        response_parts.append(f"  Arquivo: {r['filepath']}")
                    if r.get("visual_url"):
                        response_parts.append(f"  Visual: {r['visual_url']}")
                    if r.get("execution"):
                        exec_r = r["execution"]
                        if exec_r.get("output"):
                            response_parts.append(f"\nOutput:\n{exec_r['output'][:1000]}")
                        if exec_r.get("error"):
                            response_parts.append(f"\nErro: {exec_r['error'][:500]}")
                    if r.get("analysis"):
                        analysis = r["analysis"]
                        if isinstance(analysis, dict):
                            for key, val in analysis.items():
                                if isinstance(val, str) and len(val) < 500:
                                    response_parts.append(f"\n{key}: {val}")

            try:
                analysis_type = "general"
                if "analysis" in result:
                    _a = result["analysis"]
                    if isinstance(_a, dict):
                        analysis_type = _a.get("type", "general")
                memory_store.add(
                    f"Missao multi-agente concluida: {user_input[:100]}",
                    entry_type="mission",
                    tags=["multi-agent", analysis_type],
                    importance=0.7,
                )
            except Exception:
                _logger.warning("Failed to log multi-agent mission to memory_store", exc_info=True)

            response_parts.append(f"\n\n---")
            llm_info = llm_router.get_available_backends_report()
            online = [b["backend"] for b in llm_info if b["available"] and b.get("key_configured") and b["backend"] != "local"]
            backend_str = f"⚡ Backends: {', '.join(online)}" if online else " Local"
            response_parts.append(f"{backend_str} | Confiança: {self._get_system_confidence(system_status)}")

        else:
            error_msg = result.get("error", "Erro desconhecido")
            response_parts.append(f"Não foi possível completar: {error_msg}")
            analysis = result.get("analysis", {})
            if analysis:
                response_parts.append(f"Análise: {analysis.get('type', 'unknown')}")
                response_parts.append(f"Agentes disponíveis: {', '.join(analysis.get('required_agents', ['Nenhum']))}")

        return "\n".join(response_parts) if any(len(p) > 0 for p in response_parts) else str(result)


    def _execute_text_tool_calls(self, text: str, tool_calls_log: list = None,
                                  tool_results_log: list = None) -> str:
        """Parse e executa tool calls do texto de resposta do LLM.
        O LLM pode gerar texto contendo chamadas de ferramentas em formatos como:
        - [TOOL: create_directory] {"path": "teste"}
        - ```write_file\n{"path": "teste.txt", "content": "ola"}\n```
        
        Este metodo extrai e EXECUTA essas chamadas, retornando o texto
        enriquecido com os resultados reais.
        """
        if not text:
            return text
        
        parsed = parse_tool_calls(text)
        if not parsed:
            return text
        
        if tool_calls_log is None:
            tool_calls_log = []
        if tool_results_log is None:
            tool_results_log = []
        
        results_lines = ["\n\n** Ferramentas executadas:**"]
        for call in parsed:
            tool_name = call["tool"]
            params = call["params"]
            try:
                result = call_tool(tool_name, params)
                result_str = json.dumps(result, ensure_ascii=False, indent=2)[:500]
                results_lines.append("  - %s: Success" % tool_name)
                tool_calls_log.append({"tool": tool_name, "params": params})
                tool_results_log.append(result_str)
                _logger.info("Tool executada do texto: %s com params=%s -> %s",
                             tool_name, params, result[:50] if isinstance(result, str) else result)
            except Exception as e:
                err = str(e)[:200]
                results_lines.append("  - %s: FAILED - %s" % (tool_name, err))
                _logger.warning("Falha ao executar tool '%s' do texto: %s", tool_name, e)
        
        if len(results_lines) > 1:
            enriched = text + "\n".join(results_lines)
            # Update conversation history with enriched text
            try:
                if self.conversation and self.conversation.messages:
                    for i in range(len(self.conversation.messages) - 1, -1, -1):
                        if self.conversation.messages[i].role == "assistant" and self.conversation.messages[i].content == text:
                            self.conversation.messages[i].content = enriched
                            break
            except Exception:
                pass
            return enriched
        return text

    def _get_system_confidence(self, status: dict) -> str:
        agents = status.get("agents", {})
        confidences = []
        for a in agents.values():
            c = a.get("confidence", "0%")
            try:
                confidences.append(float(c.replace("%", "")) / 100)
            except (ValueError, AttributeError):
                _logger.warning("Invalid confidence value in agent status, skipping", exc_info=True)
        if confidences:
            avg = sum(confidences) / len(confidences)
            return f"{avg:.0%}"
        return "50%"

    def load_model(self, model_path: str) -> bool:
        """Load a model into the engine."""
        if self.on_status:
            self.on_status("Carregando modelo...")
        success = self.llm.load_model(
            model_path,
            progress_callback=self.on_status
        )
        if success and self.on_status:
            self.on_status("Modelo pronto!")
        return success

    def _classify_user_input_safety(self, user_input: str) -> Dict:
        try:
            from core.safety_classifier import safety_classifier
            result = safety_classifier.classify(user_input, language="text")
            return result if isinstance(result, dict) else {"blocked": False, "label": "benign"}
        except Exception:
            return {"blocked": False, "label": "benign"}

    def _check_constitution(self, action_type: str, details: str = "",
                              context: Dict = None) -> Dict:
        try:
            from core.constitutional_ai import constitution
            return constitution.check_action(action_type, details, context)
        except Exception:
            return {"allowed": True}

    def _emit_thinking_extracted(self, text: str):
        if self.on_thinking_content:
            self.on_thinking_content({"text": text})
        if self.on_token:
            self.on_token(f"\n\n💭 *{text}*\n\n")

    def _emit_agent_progress(self, agent_name: str, status: str, detail: str = ""):
        if self.on_agent_stream:
            self.on_agent_stream({"agent": agent_name, "status": status, "detail": detail})
        if self.on_status:
            self.on_status(f"  {agent_name}: {detail or status}")

    def _human_checkpoint(self, question: str, context: Dict = None) -> str:
        if not self.on_human_checkpoint:
            return "proceed"
        self._human_checkpoint_event.clear()
        self._human_checkpoint_pending = {"question": question, "context": context or {}}
        self._human_checkpoint_response = None
        self.on_human_checkpoint({"question": question, "context": context or {}})
        self._human_checkpoint_event.wait(timeout=120)
        response = self._human_checkpoint_response or "proceed"
        self._human_checkpoint_pending = None
        return response

    def resolve_human_checkpoint(self, response: str):
        self._human_checkpoint_response = response
        self._human_checkpoint_event.set()

    def _self_healing_wrapper(self, func, *args, **kwargs):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                err_str = str(e).lower()
                if attempt < max_retries - 1 and ("timeout" in err_str or "memory" in err_str or "oom" in err_str):
                    if self.on_status:
                        self.on_status(f" Auto-recuperação: tentativa {attempt + 2}/{max_retries}")
                    import gc
                    gc.collect()
                    import time
                    time.sleep(2 ** attempt)
                    continue
                if self.on_status:
                    self.on_status(f"  Falha após {attempt + 1} tentativas: {e}")
                return {"success": False, "error": str(e)}
        return {"success": False, "error": "Max retries exceeded"}

    def _memory_sleep_cycle(self):
        self._conversation_count += 1
        if self._conversation_count < self._sleep_threshold:
            return
        self._conversation_count = 0
        try:
            if self.on_status:
                self.on_status(" Agente dormindo - consolidando memórias...")
            em = self.conversation._get_episodic_memory()
            if em and hasattr(em, 'consolidate'):
                em.consolidate()
            from core.learning import learning
            if hasattr(learning, 'consolidate'):
                learning.consolidate()
            if self.on_status:
                self.on_status(" Memórias consolidadas!")
        except Exception as e:
            _logger.warning("Memory consolidation sleep cycle failed: %s", e, exc_info=True)

    def _route_by_safety(self, user_input: str) -> Optional[str]:
        safety = self._classify_user_input_safety(user_input)
        if safety.get("blocked"):
            return (
                "⚠️ **Conteúdo bloqueado pelo Safety Classifier.**\n\n"
                f"Motivo: {safety.get('reason', 'Conteúdo não permitido')}\n"
                f"Severidade: {safety.get('severity', 'unknown')}\n\n"
                "Esta ação não pode ser executada por questões de segurança."
            )
        if safety.get("label") in ("suspicious", "malicious"):
            self.conversation.add_user_message(user_input)
            response = (
                "⚠️ **Alerta de segurança:** Sua solicitação foi classificada como "
                f"'{safety['label']}' e será processada com restrições adicionais.\n\n"
                f"Motivo: {safety.get('reason', 'Comportamento suspeito')}\n"
                "Usarei um modelo mais conservador para garantir segurança."
            )
            self.conversation.add_assistant_message(response)
            return response
        return None

    def _code_as_action(self, user_input: str) -> Optional[str]:
        lower = user_input.lower().strip()
        code_triggers = [
            "execute:", "executar:", "run:", "python:", "codigo:", "code:",
            "execute python", "executar python", "rode esse codigo",
            "execute este código", "executar esse código",
        ]
        has_trigger = any(t in lower for t in code_triggers)
        has_code_block = "```python" in user_input or "```py" in user_input
        if not has_trigger and not has_code_block:
            return None
        code = ""
        if has_code_block:
            import re
            match = re.search(r"```(?:python|py)\s*\n(.*?)```", user_input, re.DOTALL)
            if match:
                code = match.group(1).strip()
        if not code:
            for prefix in ["execute:", "executar:", "run:", "python:", "codigo:", "code:"]:
                if prefix in lower:
                    idx = lower.index(prefix) + len(prefix)
                    code = user_input[idx:].strip()
                    break
        if not code:
            return None
        from core.sandbox_manager import sandbox_manager
        from core.safety_classifier import safety_classifier
        safety = safety_classifier.classify(code, language="python")
        if safety.get("blocked"):
            return (
                f"⚠️ **Código bloqueado pelo Safety Classifier.**\n"
                f"Motivo: {safety.get('reason', 'Código perigoso')}\n"
                f"Regras acionadas: {', '.join(safety.get('matched_rules', []))}\n\n"
                "Execute apenas códigos seguros e permitidos."
            )
        self.conversation.add_user_message(user_input)
        result = sandbox_manager.execute(code)
        output = result.get("output", "")
        error = result.get("error", "")
        lines = ["💻 **Código executado via Code-as-Action (Fable 5):**\n"]
        lines.append(f"```python\n{code[:2000]}\n```")
        if output:
            lines.append(f"\n**Output:**\n```\n{output[:3000]}\n```")
        if error:
            lines.append(f"\n**Erro:**\n```\n{error[:1000]}\n```")
        if not output and not error:
            lines.append("\n(Sem saída)")
        from core.vision_self_check import vision_self_check
        vcheck = vision_self_check.check_code_output(
            code=code,
            expected_description=user_input[:500],
        )
        if vcheck.issues:
            lines.append(f"\n**Auto-verificação:** {len(vcheck.issues)} sugestões encontradas")
            for issue in vcheck.issues[:3]:
                lines.append(f"- {issue[:200]}")
        response = "\n".join(lines)
        self.conversation.add_assistant_message(response)
        return response

    def request_cancel(self) -> None:
        """Ask the current generation to stop after the next streamed token."""
        self._cancel_requested = True

    def clear_cancel(self) -> None:
        """Clear a pending cancellation before starting new work."""
        self._cancel_requested = False

    def process_message(self, user_input: str) -> str:
        """Process a user message with all Fable 5 systems.

        Extended with:
        - Constitutional check before processing
        - Extended thinking extraction from <think> tags
        - Agent streaming progress events
        - Human-in-the-loop checkpoints
        - Self-healing auto-recovery
        - Memory sleep cycle
        """

        self._cancel_requested = False

        # ═══ NOVO: Reset session counter proativo ═══
        try:
            self._get_proactive_engine().new_session()
        except Exception:
            _logger.warning("proactive_engine.new_session() failed", exc_info=True)

        # ═══ 0. Constitutional check ═══
        constitution_check = self._check_constitution("user_input", user_input)
        if not constitution_check.get("allowed"):
            if constitution_check.get("needs_confirmation"):
                resp = self._human_checkpoint(
                    constitution_check.get("message", "Confirme esta ação:"),
                    {"action": "user_input", "details": user_input},
                )
                if resp == "cancel":
                    return "Ação cancelada por confirmação do usuário."
            else:
                return constitution_check.get("message", "Ação bloqueada pela Constituição.")

        # ═══ 0.2 Two-Stage Safety Check (Claude Code Analysis) ═══
        if getattr(config, 'CODING_AGENT_SAFETY_2STAGE_ENABLED', True):
            try:
                safety_decision = self.safety_classifier_2stage.check(user_input)
                if safety_decision.level.value == "deny":
                    return f"Bloqueado pelo Safety Classifier: {safety_decision.reason}"
            except Exception:
                _logger.warning("safety_classifier_2stage check failed", exc_info=True)

        # ═══ 0.3 Conversation Hygiene Check (Cursor Guide) ═══
        if getattr(config, 'CODING_EVOLUTION_HYGIENE_ENABLED', True):
            try:
                hygiene_check = self.conversation_hygiene.check_drift(
                    task_type=getattr(self, '_current_task_type', 'general')
                )
                if hygiene_check.get("should_reset"):
                    self.scratchpad.clear()
                    self.context_budget.clear()
            except Exception:
                _logger.warning("conversation_hygiene.check_drift() failed", exc_info=True)

        # ═══ 0.5 Memory sleep cycle ═══
        self._memory_sleep_cycle()

        # ═══ 1. Prefix Cache (Fable 5) ═══
        prefix_cached = prompt_cache.check_prefix(user_input)
        if prefix_cached:
            self.conversation.add_user_message(user_input)
            self.conversation.add_assistant_message(prefix_cached)
            return prefix_cached

        # ═══ 2. Safety Routing (Fable 5) ═══
        safety_block = self._route_by_safety(user_input)
        if safety_block:
            return safety_block

        # ═══ 3. Code-as-Action (Fable 5) ═══
        code_result = self._code_as_action(user_input)
        if code_result:
            return code_result

        # ═══ 4. Semantic Cache: instant return ═══
        cached = prompt_cache.get_semantic(user_input)
        if cached:
            self.conversation.add_user_message(user_input)
            self.conversation.add_assistant_message(cached)
            return cached

        self.conversation.add_user_message(user_input)

        # ═══ 2. Classify query type (fast, no LLM) ═══
        lower_in = user_input.lower().strip()
        _greetings = (
            'oi', 'ola', 'olá', 'hey', 'hello', 'hi', 'bom dia', 'boa tarde',
            'boa noite', 'tudo bem', 'como vai', 'blz', 'beleza', 'e ai', 'e aí',
        )
        is_greeting = any(lower_in.startswith(s) or lower_in == s for s in _greetings)
        _question_starters = (
            'descreva', 'descreve', 'explique', 'explica', 'o que e', 'o que é',
            'qual', 'quais', 'como funciona', 'como faço', 'como fazer',
            'me diga', 'me fale', 'me conte', 'oque é', 'oque e',
            'melhor projeto', 'melhor erp', 'top 5', 'top 10',
            'liste', 'lista', 'enumere', 'quais sao', 'quais são',
            'onde encontro', 'como encontrar', 'sugira', 'sugestão',
            'comparação', 'compare', 'diferenca', 'diferença',
            'para que serve', 'o que significa',
        )
        _action_keywords = (
            'clone', 'clonar', 'baixe', 'baixar', 'crie', 'criar', 'gere', 'gerar',
            'execute', 'executar', 'instale', 'instalar', 'delete', 'remova',
            'edite', 'editar', 'escreva', 'escrever',
        )
        is_question = any(lower_in.startswith(s) or lower_in.startswith(s + ' ') for s in _question_starters)
        is_action = any(kw in lower_in.split() for kw in _action_keywords)
        # Also check substring for verbs in any position (e.g. 'pode criar uma pasta')
        if not is_action:
            is_action = any(kw in lower_in for kw in _action_keywords)
        is_simple_query = (is_greeting or is_question) and not is_action

        # ═══ 3. Task type detection (fast, uses keyword matcher) ═══
        try:
            self._current_task_type = detect_task_type(user_input)
        except Exception:
            self._current_task_type = "general"

        # ═══ 4. EARLY-EXIT: Greetings skip ALL heavy operations ═══
        if is_greeting:
            if self.on_status:
                self.on_status("MYTHOS AI...")
            # For greetings: minimal prompt, no RAG, no tools, direct LLM
            _logger.info("Request (greeting) - System prompt: LIGHT")
            if getattr(config, 'HYBRID_MODE_ENABLED', False):
                # Hybrid mode: use fast model (0.6B) + SYSTEM_PROMPT_LIGHT
                _fast = self._get_fast_llm()
                if _fast:
                    _h_messages = [
                        {"role": "system", "content": config.SYSTEM_PROMPT_LIGHT},
                        {"role": "user", "content": user_input},
                    ]
                    try:
                        _h_resp = _fast.create_chat_completion(
                            messages=_h_messages, max_tokens=config.MODEL_QUICK_MAX_TOKENS,
                            temperature=config.MODEL_TEMPERATURE, stop=[],
                        )
                        final_response = _h_resp["choices"][0]["message"]["content"]
                        if final_response:
                            final_response = self.llm._strip_think(final_response)
                            self.conversation.add_assistant_message(final_response)
                            final_response = self._execute_text_tool_calls(final_response, [], [])
                            if self.on_response:
                                self.on_response(final_response)
                            return final_response
                    except Exception:
                        _logger.warning("Hybrid greeting: fast model failed, falling back", exc_info=True)
            # Fallback: existing fast_llm_response
            messages = [
                {"role": "system", "content": config.SYSTEM_PROMPT_LIGHT if config.USE_LIGHT_PROMPT else config.SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ]
            final_response = self._fast_llm_response(messages)
            if final_response:
                self.conversation.add_assistant_message(final_response)
                # Minimal post-processing for greetings (no learning/eval)
                # === Parse and execute tool calls from text response ===
                final_response = self._execute_text_tool_calls(
                    final_response, [], []
                )
                if self.on_response:
                    self.on_response(final_response)
                return final_response
            # If LLM fails for greeting, fall through to default
            final_response = self._handle_without_llm(user_input)
            if final_response:
                self.conversation.add_assistant_message(final_response)
            if self.on_response:
                self.on_response(final_response or "")
            return final_response or ""

        # ═══ 5. Parallel: RAG + adaptive_context + online_status ═══
        if self.on_status:
            self.on_status("MYTHOS AI processando...")

        rag_context = ""
        _rag_done = threading.Event()
        _ctx_done = threading.Event()
        _online_done = threading.Event()

        def _run_rag():
            nonlocal rag_context
            if config.RAG_ENABLED:
                try:
                    rag_response = rag_pipeline.retrieve(
                        user_input, max_context_tokens=config.RAG_MAX_CONTEXT_TOKENS, use_cache=True,
                    )
                    if rag_response.context and not rag_response.cache_hit:
                        rag_context = rag_response.context
                except Exception:
                    _logger.warning("RAG pipeline retrieval failed", exc_info=True)
            _rag_done.set()

        def _run_ctx():
            if config.ADAPTIVE_CONTEXT_ENABLED:
                try:
                    adaptive_context.add_segment(text=user_input, segment_type="conversation", relevance=1.0)
                except Exception:
                    _logger.warning("adaptive_context.add_segment() failed in process_message", exc_info=True)
            _ctx_done.set()

        def _run_online():
            try:
                online.update_status()
            except Exception:
                _logger.warning("online.update_status() failed", exc_info=True)
            _online_done.set()

        _threads = []
        for fn in (_run_rag, _run_ctx, _run_online):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            _threads.append(t)
        # Wait for RAG (most important) with timeout, others are fire-and-forget
        _rag_done.wait(timeout=3.0)

        # ═══ 6. Build messages (skip heavy system prompt for simple queries) ═══
        if is_simple_query:
            # Light system prompt for questions — avoid full personality/episodic rebuild
            # Usa prompt reduzido se modelo for pequeno
            _logger.info("Request (simple_query) - System prompt: LIGHT")
            if getattr(config, 'HYBRID_MODE_ENABLED', False):
                # Hybrid mode: use fast model (0.6B) + SYSTEM_PROMPT_LIGHT
                _fast = self._get_fast_llm()
                if _fast and not tools:
                    _h_messages = [{"role": "system", "content": config.SYSTEM_PROMPT_LIGHT}]
                    recent = [m for m in self.conversation.messages if m.role in ('user', 'assistant')][-2:]
                    for m in recent:
                        _h_messages.append({"role": m.role, "content": m.content[:500]})
                    try:
                        _h_resp = _fast.create_chat_completion(
                            messages=_h_messages, max_tokens=config.MODEL_QUICK_MAX_TOKENS,
                            temperature=config.MODEL_TEMPERATURE, stop=[],
                        )
                        _h_text = _h_resp["choices"][0]["message"]["content"]
                        if _h_text:
                            _h_text = self.llm._strip_think(_h_text)
                            self.conversation.add_assistant_message(_h_text)
                            _h_text = self._execute_text_tool_calls(_h_text, [], [])
                            if self.on_response:
                                self.on_response(_h_text)
                            return _h_text
                    except Exception:
                        _logger.warning("Hybrid simple query: fast model failed, falling back", exc_info=True)
            # Fallback: use main model
            messages = [{"role": "system", "content": config.SYSTEM_PROMPT_LIGHT if config.USE_LIGHT_PROMPT else config.SYSTEM_PROMPT}]
            # Keep only last few messages for context
            recent = [m for m in self.conversation.messages if m.role in ('user', 'assistant')][-4:]
            for m in recent:
                messages.append({"role": m.role, "content": m.content[:1000]})
        else:
            messages = self.conversation.get_chat_messages()

        # Wait for remaining parallel tasks (non-blocking for the important ones)
        for t in _threads:
            t.join(timeout=1.0)

        # ═══ 7. Inject RAG context into messages ═══
        if rag_context:
            rag_msg = {"role": "system", "content": f"## Contexto Relevante (RAG):\n{rag_context}"}
            messages.insert(1, rag_msg)

        # ═══ 7.5 Inject Three-Tier Guidance (Cursor Guide) ═══
        if getattr(config, 'CODING_EVOLUTION_THREE_TIER_ENABLED', True):
            try:
                guidance_ctx = self.three_tier_hierarchy.get_context(user_input)
                if guidance_ctx:
                    guidance_msg = {"role": "system", "content": f"## Guidance (Rules/Skills/Instructions):\n{guidance_ctx}"}
                    messages.insert(1, guidance_msg)
            except Exception:
                _logger.warning("three_tier_hierarchy.get_context() failed", exc_info=True)

        # ═══ 7.6 Inject SCRATCHPAD Context (Devon) ═══
        if getattr(config, 'CODING_EVOLUTION_SCRATCHPAD_ENABLED', True):
            try:
                scratchpad_ctx = self.scratchpad.get_context()
                if scratchpad_ctx:
                    scratchpad_msg = {"role": "system", "content": scratchpad_ctx}
                    messages.insert(1, scratchpad_msg)
            except Exception:
                _logger.warning("scratchpad.get_context() failed", exc_info=True)

        # ═══ 7.7 Inject Knowledge Base Context (Pré-treinado) ═══
        try:
            kb_ctx = self.knowledge_base.get_context_for_query(user_input)
            if kb_ctx:
                kb_msg = {"role": "system", "content": kb_ctx}
                messages.insert(1, kb_msg)
        except Exception:
            _logger.warning("knowledge_base.get_context_for_query() failed", exc_info=True)

        # ═══ 7.8 Inject Smart Memory Context (unified intelligence) ═══
        try:
            from core.smart_memory import smart_memory
            smart_ctx = smart_memory.get_intelligent_context(user_input, max_tokens=2000)
            if smart_ctx:
                smart_msg = {"role": "system", "content": smart_ctx}
                messages.insert(1, smart_msg)
        except Exception:
            _logger.warning("smart_memory.get_intelligent_context() failed", exc_info=True)

        # ═══ 8. Adaptive Reasoning: adjust compute based on task complexity ═══
        reasoning_profile = adaptive_reasoning.get_profile(
            user_input,
            task_type=getattr(self, '_current_task_type', 'general'),
        )

        # ═══ 9. Tools: load relevant tools via discovery (saves tokens) ═══
        if is_simple_query:
            tools = []
        else:
            tools = tool_discovery.discover_tools(
                user_input,
                task_type=getattr(self, '_current_task_type', 'general'),
                max_tools=reasoning_profile.max_tools,
            )
            # Always include delegation tools for complex tasks
            from tools.tools import get_tools_schema
            all_schemas = get_tools_schema()
            delegation_names = {"delegar_tarefa", "delegar_multiplas"}
            existing_names = {t.get("name", "") for t in tools}
            for schema in all_schemas:
                if schema.get("name") in delegation_names and schema.get("name") not in existing_names:
                    tools.append(schema)

        max_tokens_override = (
            config.MODEL_QUICK_MAX_TOKENS if is_simple_query
            else reasoning_profile.max_tokens
        )

        # ═══ 9. STREAMING FAST-PATH for simple queries ═══
        final_response = ""
        tool_calls_log = []
        tool_results_log = []
        # Increase max_rounds for complex/project tasks
        _complex_keywords = ["projeto", "criar", "desenvolver", "construir", "sistema", "aplicacao", "modulo", "fullstack", "delegar"]
        is_complex = any(kw in user_input.lower() for kw in _complex_keywords)
        if is_complex:
            max_rounds = 10  # More rounds for complex tasks with delegation
        else:
            max_rounds = (
                1 if is_simple_query
                else min(reasoning_profile.max_tool_rounds, config.FUNCTION_CALLING_MAX_ROUNDS)
            )

        if is_simple_query and self.on_token:
            final_response = self._stream_simple_query(messages)

        # ═══ 10. Tool Calling Round (only if streaming didn't produce response) ═══
        for round_num in range(max_rounds):
            if final_response:
                break
            if self.on_thinking:
                self.on_thinking(f"Processando..." if round_num == 0 else "Processando resultados...")

            try:
                # Try local model first via engine.llm directly (llm_router.local_llm is separate)
                backend_result = None
                if self.llm.loaded:
                    backend_result = llm_router.chat_with_tools(
                        messages=messages,
                        tools=tools if round_num < max_rounds - 1 else None,
                        backend="local",
                        max_tokens=max_tokens_override or config.MODEL_MAX_TOKENS,
                        temperature=config.MODEL_TEMPERATURE,
                    )

                # Fallback to online if local failed or unavailable
                if not backend_result or "Nenhum modelo" in str(backend_result):
                    backend_result = llm_router.chat_with_tools(
                        messages=messages,
                        tools=tools if round_num < max_rounds - 1 else None,
                        backend=llm_router.get_best_backend(self._current_task_type),
                        max_tokens=max_tokens_override or config.MODEL_MAX_TOKENS,
                        temperature=config.MODEL_TEMPERATURE,
                    )

                if not backend_result:
                    if round_num == 0:
                        final_response = "Nenhum modelo disponível. Aguarde o modelo local carregar."
                        self.conversation.add_assistant_message(final_response)
                    continue

                content = backend_result.get("content", "")
                backend_calls = backend_result.get("tool_calls")
                bc_text = str(backend_result)

                if "Limite de taxa" in bc_text or "429" in bc_text:
                    # API com rate limit - espera e tenta de novo
                    if round_num < max_rounds - 1:
                        import time as _time
                        _time.sleep(min(2 ** round_num * 3, 15))
                        continue
                    else:
                        final_response = "API com limite de taxa. Tente novamente em alguns segundos."
                        self.conversation.add_assistant_message(final_response)
                        continue
                if "Erro" in bc_text or "Nenhum modelo" in bc_text:
                    continue

                if content:
                    content = self.llm._strip_think(content, on_think_cb=lambda t: self._emit_thinking_extracted(t))

                if content and not backend_calls:
                    final_response = content
                    self.conversation.add_assistant_message(final_response)
                    break

                # ═══ Parallel Tool Calling ═══
                if backend_calls:
                    import concurrent.futures as _cf
                    parallel_results = {}

                    def _execute_tool(tc):
                        tool_name = tc["function"]["name"]
                        try:
                            args = json.loads(tc["function"]["arguments"])
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                        cache_key = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
                        cached = self.tool_cache.get("tool_execution", cache_key)
                        if cached is not None:
                            return tool_name, tc, args, cached
                        tool_result = call_tool(tool_name, args)
                        if tool_result.get("success"):
                            self.tool_cache.put("tool_execution", cache_key, tool_result, ttl=300)
                        return tool_name, tc, args, tool_result

                    with _cf.ThreadPoolExecutor(max_workers=len(backend_calls)) as _exec:
                        _futures = [_exec.submit(_execute_tool, tc) for tc in backend_calls]
                        for _f in _cf.as_completed(_futures, timeout=30):
                            try:
                                tool_name, tc, args, tool_result = _f.result()
                                result_str = json.dumps(tool_result, ensure_ascii=False, indent=2)
                                parallel_results[tc.get("id", tool_name)] = {
                                    "tc": tc, "result_str": result_str,
                                    "tool_name": tool_name, "args": args
                                }
                                if self.on_tool_call:
                                    self.on_tool_call(tool_name, args)
                                if self.on_tool_result:
                                    self.on_tool_result(tool_name, result_str)
                            except Exception as _e:
                                _logger.warning("Parallel tool execution failed: %s", _e, exc_info=True)

                    # Add all results to messages in order
                    for tc in backend_calls:
                        tid = tc.get("id", tc["function"]["name"])
                        pr = parallel_results.get(tid, {})
                        _rs = pr.get("result_str", "{}")
                        _tn = pr.get("tool_name", tc["function"]["name"])
                        _ar = pr.get("args", {})

                        messages.append({
                            "role": "assistant", "content": None, "tool_calls": [tc],
                        })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{_tn}"),
                            "content": _rs,
                        })
                        tool_calls_log.append({"tool": _tn, "params": _ar})
                        tool_results_log.append(_rs)
                    continue

                if content:
                    final_response = content
                    self.conversation.add_assistant_message(final_response)
                    break
            except Exception:
                continue

        # Fall back to local model with grammar-constrained function calling
        if not final_response and self.llm.loaded:
            if self.on_status:
                self.on_status("Usando modelo local com function calling...")
            try:
                local_response = function_calling.process_with_tools(
                    messages=messages,
                    max_tokens=config.MODEL_MAX_TOKENS,
                    temperature=config.MODEL_TEMPERATURE,
                    max_tool_rounds=max_rounds,
                    on_tool_call=self.on_tool_call,
                    on_tool_result=self.on_tool_result,
                )
                if local_response and "❌" not in local_response:
                    final_response = local_response
                    self.conversation.add_assistant_message(final_response)
                else:
                    final_response = ""
            except Exception as e:
                _logger.error("Erro no function_calling: %s", e)

        if not final_response:
            if self.llm.loaded:
                # Try agent bridge first (better tool calling for small models)
                try:
                    from core.agent_bridge import agent_bridge
                    if agent_bridge.model is None:
                        agent_bridge.set_model(self.llm.model)
                    if agent_bridge.model:
                        _logger.info("Using Agent Bridge for tool calling")
                        final_response = agent_bridge.chat(
                            user_input,
                            history=[{"role": m.role, "content": m.content} for m in self.conversation.messages[-6:]],
                            on_tool_call=lambda name, args: self.on_tool_call(name, args) if self.on_tool_call else None,
                        )
                except Exception as e:
                    _logger.debug("Agent bridge failed, falling back: %s", e)

                # Fallback to simple chat
                if not final_response:
                    final_response = self.llm.chat(messages)
            elif self._has_online_backend():
                result = llm_router.chat_with_tools(messages, None, backend="groq")
                final_response = result.get("content", "") if isinstance(result, dict) else str(result)
            if not final_response:
                final_response = self._handle_without_llm(user_input)
            if final_response:
                final_response = self.llm._ensure_portuguese(
                    self.llm._strip_think(final_response, on_think_cb=lambda t: self._emit_thinking_extracted(t))
                )
                self.conversation.add_assistant_message(final_response)

        # ═══ 10.5 Auto Model Escalation ═══
        if final_response and not self._escalating and self.llm.loaded:
            from core.model_escalator import detect_failure
            is_fail, reason = detect_failure(final_response, user_input, has_tools=bool(tools))
            if is_fail and self.on_status:
                self.on_status(f"Modelo atual insuficiente ({reason}). Escalando...")
                if self.on_thinking:
                    self.on_thinking(f"Escalando para modelo superior... ({reason})")
                self._escalating = True
                try:
                    from core.model_escalator import model_escalator
                    ctx = {"status_callback": self.on_status}
                    escalated = model_escalator.escalate(self, user_input, ctx)
                    if escalated:
                        final_response = escalated
                        if self.on_status:
                            self.on_status("Modelo superior resolveu a tarefa!")
                    else:
                        if self.on_status:
                            self.on_status("Todos os modelos falharam. Usando resposta original.")
                except Exception as e:
                    _logger.error("Escalation error: %s", e)
                finally:
                    if self.on_thinking:
                        self.on_thinking("")
                    self._escalating = False

        # ═══ 11. Post-processing: skip heavy ops for simple queries ═══
        if final_response:
            if not is_simple_query:
                # Full post-processing for complex queries
                try:
                    learning.learn_from_interaction(
                        user_message=user_input, assistant_response=final_response,
                        tool_calls=tool_calls_log, tool_results=tool_results_log
                    )
                    profile.log_interaction(user_input, final_response,
                                            [tc.get("tool", "") for tc in tool_calls_log])
                    rag_pipeline.add_to_knowledge(
                        f"Pergunta: {user_input[:200]}\nResposta: {final_response[:500]}",
                        source="conversation",
                        metadata={"tags": ["conversation", "qa"]},
                    )
                    # Smart Memory: learn from every interaction
                    try:
                        from core.smart_memory import smart_memory
                        smart_memory.learn_from_interaction(user_input, final_response, success=True)
                    except Exception:
                        pass
                except Exception as e:
                    _logger.error("Erro ao registrar aprendizado: %s", e)
            if not tool_calls_log:
                prompt_cache.put_semantic(user_input, final_response)
                prompt_cache.learn_prefix(user_input, final_response)

            # ═══ Auto-evaluation (only for complex queries) ═══
            if config.EVAL_AUTO_SCORE and not is_simple_query:
                try:
                    eval_case = EvalCase(
                        case_id=f"auto_{int(time.time())}",
                        input_text=user_input, expected_output="",
                        actual_output=final_response, category=self._current_task_type,
                    )
                    report = eval_framework.run_evaluation([eval_case])
                    if self.on_status:
                        self.on_status(f"Qualidade: {report.overall_score:.2f}")
                except Exception:
                    _logger.warning("Auto-evaluation failed", exc_info=True)

        # ═══ NOVO: Análise proativa pós-resposta ═══
        if final_response and not is_simple_query:
            try:
                context = {
                    "task_type": getattr(self, '_current_task_type', 'general'),
                    "tools_used": [t.get("tool", "") for t in tool_calls_log],
                    "response_length": len(final_response),
                }
                self._get_proactive_engine().analyze_conversation(user_input, final_response, context)
            except Exception:
                _logger.warning("Proactive conversation analysis failed", exc_info=True)
            try:
                self._get_stateful_session().learn_preference(user_input)
            except Exception:
                _logger.warning("Stateful session preference learning failed", exc_info=True)

        # ═══ Update Scratchpad (Devon pattern) ═══
        if getattr(config, 'CODING_EVOLUTION_SCRATCHPAD_ENABLED', True):
            try:
                self.scratchpad.add_note(f"Task: {user_input[:80]}...")
                if tool_calls_log:
                    self.scratchpad.add_finding(f"Used tools: {', '.join(t.get('tool', '') for t in tool_calls_log[:3])}")
            except Exception:
                _logger.warning("Scratchpad note addition failed", exc_info=True)

        # ═══ Framework Integration: Mem0 long-term memory ═══
        if getattr(config, 'FRAMEWORK_MEM0_ENABLED', True) and final_response and not is_simple_query:
            try:
                self.framework_integrator.memory_add(
                    text=f"User: {user_input[:200]}\nAssistant: {final_response[:300]}",
                    user_id=getattr(config, 'MEM0_USER_ID', 'mythos_default'),
                )
            except Exception:
                _logger.warning("Mem0 long-term memory add failed", exc_info=True)

        # ═══ Increment Conversation Hygiene Counter ═══
        if getattr(config, 'CODING_EVOLUTION_HYGIENE_ENABLED', True):
            try:
                self.conversation_hygiene.increment_exchange()
            except Exception:
                _logger.warning("Conversation hygiene counter increment failed", exc_info=True)

        # === Parse and execute tool calls from text response ===
        final_response = self._execute_text_tool_calls(
            final_response, tool_calls_log, tool_results_log
        )
        if self.on_response:
            self.on_response(final_response)
        return final_response

    def _fast_llm_response(self, messages: list) -> str:
        """Fast LLM response for simple queries (greetings).
        Tries online backend first (streaming), falls back to local.
        Skips tools, structured output, and complex routing.
        """
        # Try streaming from best online backend
        if self.on_token:
            stream_backend = llm_router.get_best_backend(self._current_task_type)
            if stream_backend and stream_backend != "local":
                try:
                    collected = ""
                    for token in llm_router.chat_stream(
                        messages, backend=stream_backend,
                        task_type=self._current_task_type,
                        max_tokens=config.MODEL_QUICK_MAX_TOKENS,
                        temperature=config.MODEL_TEMPERATURE,
                    ):
                        if self._cancel_requested:
                            break
                        collected += token
                        self.on_token(token)
                    if collected:
                        return self.llm._ensure_portuguese(self.llm._strip_think(collected))
                except Exception:
                    _logger.warning("Quick response streaming failed (router backend)", exc_info=True)
            # Try local model streaming
            if self.llm.loaded:
                try:
                    collected = ""
                    for token in self.llm.chat_stream(
                        messages, max_tokens=config.MODEL_QUICK_MAX_TOKENS,
                        temperature=config.MODEL_TEMPERATURE,
                    ):
                        if self._cancel_requested:
                            break
                        collected += token
                        self.on_token(token)
                    if collected:
                        return self.llm._ensure_portuguese(self.llm._strip_think(collected))
                except Exception:
                    _logger.warning("Quick response streaming failed (local model)", exc_info=True)
        # Non-streaming fallback
        best = llm_router.get_best_backend(self._current_task_type)
        if best and best != "local":
            try:
                result = llm_router.chat(messages, backend=best,
                    task_type=self._current_task_type,
                    max_tokens=config.MODEL_QUICK_MAX_TOKENS)
                if result and "Nenhum modelo" not in result:
                    return result
            except Exception:
                _logger.warning("Quick response router chat failed", exc_info=True)
        if self.llm.loaded:
            try:
                return self.llm.chat(messages, max_tokens=config.MODEL_QUICK_MAX_TOKENS)
            except Exception:
                _logger.warning("Quick response local model chat failed", exc_info=True)
        return ""

    def _get_fast_llm(self):
        """Lazy-load 0.6B model for quick responses."""
        # Skip local model loading if in cloud mode
        inference_backend = getattr(config, 'INFERENCE_BACKEND', 'auto')
        myt_mode = os.environ.get('MYTHOS_MODE', 'auto')
        if inference_backend == "cloud" or myt_mode == "cloud":
            return None
            
        if self._fast_llm is not None:
            return self._fast_llm
        try:
            from llama_cpp import Llama
            path = getattr(config, 'FAST_MODEL_PATH', '')
            if path and os.path.exists(path):
                _logger.info("Carregando modelo rapido: %s", os.path.basename(path))
                self._fast_llm = Llama(
                    model_path=path, n_ctx=2048, n_threads=config.MODEL_THREADS,
                    verbose=False, use_mmap=config.GPU_MMAP,
                )
                return self._fast_llm
        except Exception as e:
            _logger.error("Erro ao carregar modelo rapido: %s", e)
        self._fast_llm = False  # Marca como falha
        return None

    def _stream_simple_query(self, messages: list) -> str:
        """Stream response for simple queries (questions without tools).
        Tenta modelo 0.6B primeiro (mais rapido), depois main model.
        """
        max_tok = config.MODEL_QUICK_MAX_TOKENS

        # In cloud mode, skip local models entirely - go straight to cloud
        inference_backend = getattr(config, 'INFERENCE_BACKEND', 'auto')
        myt_mode = os.environ.get('MYTHOS_MODE', 'auto')
        
        if inference_backend != "cloud" and myt_mode != "cloud":
            # Try 0.6B fast model first (only in local mode)
            fast = self._get_fast_llm()
            if fast:
                if self.on_status:
                    self.on_status("Gerando resposta rapida...")
                try:
                    collected = ""
                    for token in fast(
                        messages, max_tokens=max_tok, temperature=config.MODEL_TEMPERATURE,
                        stream=True,
                    ):
                        if self._cancel_requested:
                            break
                        chunk = token["choices"][0]["text"] if isinstance(token, dict) else str(token)
                        collected += chunk
                        self.on_token(chunk)
                    if collected:
                        response = self.llm._ensure_portuguese(self.llm._strip_think(collected))
                        self.conversation.add_assistant_message(response)
                        return response
                except Exception as e:
                    _logger.warning("Fast model fallback: %s", e)

        stream_backend = llm_router.get_best_backend(self._current_task_type)
        if stream_backend and stream_backend != "local":
            if self.on_status:
                self.on_status("Gerando resposta...")
            try:
                collected = ""
                for token in llm_router.chat_stream(
                    messages, backend=stream_backend,
                    task_type=self._current_task_type,
                    max_tokens=max_tok, temperature=config.MODEL_TEMPERATURE,
                ):
                    if self._cancel_requested:
                        break
                    collected += token
                    self.on_token(token)
                if collected:
                    response = self.llm._ensure_portuguese(self.llm._strip_think(collected))
                    self.conversation.add_assistant_message(response)
                    return response
            except Exception as e:
                _logger.warning("Streaming fallback: %s", e)
        elif self.llm.loaded:
            if self.on_status:
                self.on_status("Gerando resposta local...")
            try:
                collected = ""
                for token in self.llm.chat_stream(
                    messages, max_tokens=max_tok, temperature=config.MODEL_TEMPERATURE,
                ):
                    if self._cancel_requested:
                        break
                    collected += token
                    self.on_token(token)
                if collected:
                    response = self.llm._ensure_portuguese(self.llm._strip_think(collected))
                    self.conversation.add_assistant_message(response)
                    return response
            except Exception as e:
                _logger.warning("Streaming local fallback: %s", e)
        return ""

    def _handle_without_llm(self, user_input: str) -> str:
        """Handle user input when no LLM is available - use tools directly."""
        lower = user_input.lower().strip()

        # Greetings
        if any(w in lower for w in ['oi', 'olá', 'ola', 'hello', 'hi', 'hey', 'bom dia', 'boa tarde', 'boa noite']):
            return (
                "👋 Olá! Sou o **Mythos AI** - Sistema Multi-Agente Evolutivo.\n\n"
                "⚠️ No momento, nenhum modelo de IA (LLM) está carregado ou configurado. "
                "Para obter respostas inteligentes, configure uma das opções:\n\n"
                "**Opções para ativar o LLM:**\n"
                "1. 🌐 **Groq (grátis)** - Obtenha chave em console.groq.com\n"
                "   → Defina a variável de ambiente: `set GROQ_API_KEY=sua_chave`\n\n"
                "2. 🌐 **Google Gemini (grátis)** - Obtenha chave em aistudio.google.com\n"
                "   → Defina: `set GOOGLE_API_KEY=sua_chave`\n\n"
                "3. 🌐 **DeepSeek (barato)** - Obtenha chave em platform.deepseek.com\n"
                "   → Defina: `set DEEPSEEK_API_KEY=sua_chave`\n\n"
                "4. 💻 **Modelo local** - Instale llama-cpp-python:\n"
                "   → `pip install llama-cpp-python`\n"
                "   → Baixe um modelo GGUF (já temos 3 modelos no diretório models/)\n\n"
                "Enquanto isso, posso executar ferramentas diretamente. Experimente:\n"
                "• `Liste os arquivos` → vejo seus arquivos\n"
                "• `Execute: print('hello')` → executo código Python\n"
                "• `Informações do sistema` → vejo CPU, RAM, disco\n"
                "• `Pesquisar sobre Python` → busco na web"
            )

        # System info
        if any(w in lower for w in ['sistema', 'system', 'info', 'status', 'cpu', 'ram', 'memória']):
            result = call_tool("get_system_info")
            if result.get("success"):
                lines = ["🖥️ **Informações do Sistema:**\n"]
                for k, v in result.items():
                    if k != "success":
                        lines.append(f"• **{k}**: {v}")
                return "\n".join(lines)
            return "❌ Não foi possível obter informações do sistema."

        # List files
        if any(w in lower for w in ['arquivo', 'file', 'listar', 'list', 'diretório', 'pasta']):
            path = "."
            for word in lower.split():
                if os.path.exists(word):
                    path = word
                    break
            result = call_tool("list_directory", path=path)
            if result.get("success"):
                items = result.get("items", [])
                lines = [f"📁 **Conteúdo de {path}:**\n"]
                for item in items[:30]:
                    icon = item.get("type", "📄")
                    name = item.get("name", "")
                    size = item.get("size", 0)
                    size_str = f" ({size // 1024}KB)" if size > 1024 else ""
                    lines.append(f"{icon} {name}{size_str}")
                return "\n".join(lines)
            return "❌ Diretório não encontrado."

        # Execute code
        if any(w in lower for w in ['executar', 'execute', 'run', 'python', 'codigo', 'code']):
            # Try to extract code from the message
            code = ""
            if 'print(' in lower or 'print (' in lower:
                # Extract the print content
                import re
                match = re.search(r"print\s*\((.+?)\)", user_input, re.IGNORECASE)
                if match:
                    code = f"print({match.group(1)})"
            if not code:
                # Try to find code after common prefixes
                for prefix in ['execute:', 'executar:', 'run:', 'code:', 'python:', 'codigo:']:
                    if prefix in lower:
                        code = user_input[user_input.lower().index(prefix) + len(prefix):].strip()
                        break
            if code:
                result = call_tool("execute_python", code=code)
                output = result.get("output", "")
                error = result.get("error", "")
                lines = ["💻 **Resultado da execução:**\n"]
                if output:
                    lines.append(f"```\n{output}\n```")
                if error:
                    lines.append(f"⚠️ Erro:\n```\n{error}\n```")
                if not output and not error:
                    lines.append("(sem saída)")
                return "\n".join(lines)
            return "💻 Para executar código, escreva: `Execute: print('hello')` ou `Executar: [código python]`"

        # Web search
        if any(w in lower for w in ['pesquisar', 'search', 'buscar', 'google', 'internet', 'web']):
            query = user_input
            for prefix in ['pesquisar', 'search', 'buscar', 'google', 'sobre', 'about']:
                query = query.lower().replace(prefix, "").strip()
            if query:
                result = call_tool("web_search", query=query)
                if result.get("success"):
                    results = result.get("results", [])
                    lines = [f"🔍 **Resultados para '{query}':**\n"]
                    for r in results[:5]:
                        title = r.get("title", "")
                        snippet = r.get("snippet", "")
                        url = r.get("url", "")
                        lines.append(f"**{title}**\n{snippet[:200]}\n🔗 {url}\n")
                    return "\n".join(lines)
                return f"🔍 Busca realizada para '{query}'. Resultados: {json.dumps(result, ensure_ascii=False)[:500]}"
            return "🔍 Para pesquisar, escreva: `Pesquisar sobre [assunto]`"

        # Default response
        return (
            f"🤖 **Mythos AI** (modo ferramentas)\n\n"
            f"Recebi sua mensagem: _\"{user_input[:200]}\"_\n\n"
            f"⚠️ **Nenhum modelo de IA disponível** para gerar respostas inteligentes.\n\n"
            f"**O que posso fazer agora:**\n"
            f"• 📁 `Liste os arquivos` - ver arquivos\n"
            f"• 💻 `Execute: print('hello')` - executar código\n"
            f"• 🖥️ `Informações do sistema` - ver hardware\n"
            f"• 🔍 `Pesquisar sobre [assunto]` - buscar na web\n\n"
            f"💡 **Para ativar respostas IA**, configure uma API key:\n"
            f"`set GROQ_API_KEY=sua_chave` (grátis em console.groq.com)"
        )

    def clear_conversation(self):
        """Clear the conversation history."""
        self.conversation.clear()

    def get_status(self) -> dict:
        """Get the current status of the agent and multi-agent system."""
        self._ensure_agents()
        learn_stats = learning.get_stats_summary()
        is_online = online.update_status()

        # Log status request
        log_manager.debug("engine", "Status solicitado")

        base = {
            "model_loaded": self.llm.loaded,
            "tools_mode": self.tools_mode,
            "model_path": self.llm.model_path,
            "model_name": os.path.basename(self.llm.model_path) if self.llm.model_path else None,
            "conversation_length": len(self.conversation.messages),
            "tools_count": len(TOOLS),
            "learning": learn_stats,
            "multi_agent": self.multi_agent_mode,
            "is_online": is_online,
            "online_cache": online.get_cache_stats(),
            "local_cache": cache.get_full_stats(),
            "profile": profile.get_profile_summary(),
            "llm_backends": llm_router.get_available_backends_report(),
            "llm_intelligence": llm_intelligence.get_stats(),
            "pipeline_stats": collaborative_pipeline.get_stats(),
            "memory_stats": memory_store.get_stats(),
            "self_modification": self_modifier.get_stats(),
            "plugins": plugin_loader.get_stats(),
            "model_router": model_router.get_status() if config.MODEL_ROUTER_ENABLED else None,
            "agent_bus": {
                "agents": list(agent_bus.agents.keys()),
                "messages_logged": len(agent_bus.message_log),
            },
            # ─── Fable 5 Features ─────────────────────────────
            "fable5": {
                "function_calling_native": config.FUNCTION_CALLING_NATIVE,
                "function_calling_stats": function_calling.get_stats(),
                "prompt_cache": prompt_cache.get_stats(),
                "async_pipeline": async_pipeline.get_stats(),
                "mcp_servers": mcp_client.get_stats(),
                "mcp_server": self.mcp_server.get_stats(),
                "episodic_memory": self.episodic_memory.get_stats(),
                "tool_cache": self.tool_cache.get_stats(),
                "dynamic_router": self.dynamic_router.get_stats(),
                "self_verification": self_verification.get_stats(),
                "adversarial_agent": adversarial_agent.get_status(),
                "sandbox": sandbox_manager.get_stats(),
                "safety_classifier": self._get_safety_classifier_stats(),
                "checkpointing": self._get_checkpointing_stats(),
                "vision_self_check": self._get_vision_check_stats(),
                "context_summarizer": self._get_context_summarizer_stats(),
            },
            # ─── MoE + MLA Engine ──────────────────────────────
            "moe_mla": {
                "enabled": config.MOE_ENABLED or config.MLA_ENABLED,
                "moe_enabled": config.MOE_ENABLED,
                "mla_enabled": config.MLA_ENABLED,
                "stats": self.moe_mla.get_statistics() if config.MOE_ENABLED or config.MLA_ENABLED else None,
            },
            # ─── Long Context (Ring Attention + YaRN) ──────────
            "long_context": {
                "method": self.long_context.config.method.value,
                "max_context": self.long_context.config.max_context_length,
                "stats": self.long_context.get_statistics(),
            },
            # ─── Constitutional AI + RLAIF ────────────────────
            "constitutional_ai": {
                "enabled": True,
                "stats": self.constitutional_ai.get_stats(),
            },
            "rlaif": {
                "enabled": True,
                "stats": self.rlaif.get_stats(),
            },
            # ─── HippoRAG 2 + MemGraphRAG ────────────────────
            "hippo_rag": {
                "enabled": True,
                "stats": self.hippo_rag.get_statistics(),
            },
            # ─── MemoryLLM + Zep (Long-term Memory) ──────────
            "memory_llm": {
                "enabled": True,
                "stats": self.memory_llm.get_statistics(),
            },
            "zep": {
                "enabled": True,
                "stats": self.zep.get_statistics(),
            },
            # ─── Agentic RAG (ReAct + Planning) ──────────────
            "agentic_rag": {
                "enabled": True,
                "stats": self.agentic_rag.get_stats(),
            },
            # ─── Inference Optimizer ─────────────────────────
            "inference_optimizer": {
                "enabled": True,
                "stats": self.inference_optimizer.get_statistics(),
            },
            # ─── Multi-Token Prediction (MTP) ────────────────
            "multi_token_prediction": {
                "enabled": True,
                "stats": self.speculative_decoder.get_statistics(),
            },
            # ─── Test-Time Scaling + DeepSeek-R1 ─────────────
            "test_time_scaling": {
                "enabled": True,
                "stats": self.test_time_scaling.get_statistics(),
            },
            # ─── Coding Agent Intelligence (Claude Code + Codex + Gemini CLI + Aider) ──
            "coding_agent_intelligence": {
                "enabled": True,
                "swarm": self.agent_swarm.get_status(),
                "parallel_executor": self.parallel_executor.get_stats(),
                "safety_2stage": self.safety_classifier_2stage.get_stats(),
                "react_loop": self.react_loop.get_stats(),
                "lint_test_reflection": self.lint_test_reflection.get_stats(),
                "repo_map": self.coding_agent.repo_map.get_stats(),
            },
            # ─── Coding Agent Evolution (Continue + Devon + Claude Code Analysis + Cursor Guide) ──
            "coding_agent_evolution": {
                "enabled": True,
                "status": self.coding_evolution.get_status(),
            },
            # ─── Coding Agent Master (All 30 Repos Combined) ──
            "coding_agent_master": {
                "enabled": True,
                "status": self.master_orchestrator.get_status(),
            },
            # ─── Knowledge Base (Pré-treinado) ──
            "knowledge_base": {
                "enabled": True,
                "stats": self.knowledge_base.get_stats(),
            },
            # ─── Framework Integration (7 frameworks instalados) ──
            "framework_integrator": {
                "enabled": True,
                "stats": self.framework_integrator.get_stats(),
            },
            # ─── CrewAI Pre-configured Agents ──
            "crewai_agents": {
                "enabled": True,
                "stats": self.crewai_agents.get_stats(),
            },
            # ─── DSPy Signatures & Modules ──
            "dspy_modules": {
                "enabled": True,
                "stats": self.dspy_modules.get_stats(),
            },
            # ─── SmolAgents Code Generation ──
            "smolagents": {
                "enabled": True,
                "stats": self.smolagents.get_stats(),
            },
        }

        try:
            if hasattr(self, 'orchestrator') and self.orchestrator:
                base["orchestrator"] = self.orchestrator.get_system_status()
        except Exception:
            _logger.warning("System status orchestrator call failed", exc_info=True)

        return base

    def _get_checkpointing_stats(self) -> dict:
        try:
            from core.checkpointing import checkpoint_manager
            return checkpoint_manager.get_stats()
        except Exception:
            return {"total_checkpoints": 0, "active_missions": 0}

    def _get_context_summarizer_stats(self) -> dict:
        try:
            from core.context_summarizer import context_summarizer
            return context_summarizer.get_stats()
        except Exception:
            return {"total_summarizations": 0, "total_tokens_saved": 0}

    def _get_vision_check_stats(self) -> dict:
        try:
            from core.vision_self_check import vision_self_check
            return vision_self_check.get_stats()
        except Exception:
            return {"total_checks": 0, "passed": 0, "failed": 0}

    def _get_safety_classifier_stats(self) -> dict:
        """Get safety classifier stats with graceful fallback."""
        try:
            from core.safety_classifier import safety_classifier
            stats = safety_classifier.get_stats()
            rules = safety_classifier.get_rules_summary()
            return {
                **stats,
                "total_rules": len(rules),
                "rules": [
                    {"name": r["name"], "severity": r["severity"],
                     "label": r["label"], "description": r["description"]}
                    for r in rules
                ],
            }
        except Exception:
            return {
                "total_classified": 0, "blocked": 0,
                "by_label": {}, "total_rules": 15, "rules": [],
            }