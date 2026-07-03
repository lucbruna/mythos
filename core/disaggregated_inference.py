"""
Disaggregated Prefill/Decode for Multi-GPU Inference
Implementa separação das fases de prefill e decode em GPUs diferentes.
Baseado nas técnicas do DeepSeek-V3 e sistemas de inferência modernos.
"""
import time
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json

logger = logging.getLogger(__name__)


class InferencePhase(Enum):
    """Fases de inferência."""
    PREFILL = "prefill"  # Processamento dos tokens de entrada
    DECODE = "decode"  # Geração dos tokens de saída


@dataclass
class GPUConfig:
    """Configuração de uma GPU."""
    device_id: int
    name: str = ""
    memory_total: float = 0.0  # GB
    memory_used: float = 0.0  # GB
    memory_free: float = 0.0  # GB
    utilization: float = 0.0  # 0-100%
    temperature: float = 0.0  # Celsius
    power_usage: float = 0.0  # Watts
    supports_fp8: bool = False
    supports_flash_attention: bool = False


@dataclass
class InferenceConfig:
    """Configuração de inferência disagregada."""
    enabled: bool = False
    prefill_devices: List[int] = field(default_factory=list)  # GPUs para prefill
    decode_devices: List[int] = field(default_factory=list)  # GPUs para decode
    max_batch_size: int = 32
    max_sequence_length: int = 8192
    use_tensor_parallelism: bool = True
    use_pipeline_parallelism: bool = False
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    enable_overlap: bool = True  # Sobrepor prefill e decode
    chunked_prefill: bool = True  # Prefill em chunks para memória
    prefix_caching: bool = True  # Cache de prefixos


@dataclass
class InferenceRequest:
    """Requisição de inferência."""
    request_id: str
    prompt: str
    max_tokens: int = 1024
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceResult:
    """Resultado de inferência."""
    request_id: str
    tokens: List[str]
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prefill_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    total_time_ms: float = 0.0
    tokens_per_second: float = 0.0
    gpu_usage: Dict[int, Dict[str, float]] = field(default_factory=dict)
    phase_timings: Dict[str, float] = field(default_factory=dict)


class GPUManager:
    """Gerenciador de GPUs."""
    
    def __init__(self):
        self.gpus: Dict[int, GPUConfig] = {}
        self._lock = threading.RLock()
        
        self._detect_gpus()
    
    def _detect_gpus(self):
        """Detecta GPUs disponíveis."""
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpu = GPUConfig(
                        device_id=i,
                        name=props.name,
                        memory_total=props.total_mem / (1024**3),  # Converter para GB
                        memory_free=props.total_mem / (1024**3),
                        supports_fp8=props.major >= 9,  # Ampere ou superior
                        supports_flash_attention=props.major >= 8,  # Ampere ou superior
                    )
                    self.gpus[i] = gpu
                logger.info("Detectadas %d GPUs", len(self.gpus))
            else:
                logger.info("CUDA não disponível, usando CPU")
        except ImportError:
            logger.debug("PyTorch não disponível")
        except Exception as e:
            logger.warning("Erro ao detectar GPUs: %s", str(e))
    
    def get_gpu(self, device_id: int) -> Optional[GPUConfig]:
        """Obtém configuração de uma GPU."""
        return self.gpus.get(device_id)
    
    def get_available_gpus(self) -> List[GPUConfig]:
        """Retorna GPUs disponíveis."""
        return list(self.gpus.values())
    
    def get_best_gpu_for_phase(self, phase: InferencePhase) -> Optional[GPUConfig]:
        """Retorna a melhor GPU para uma fase específica."""
        if not self.gpus:
            return None
        
        if phase == InferencePhase.PREFILL:
            # Prefill é mais intensivo em compute, prefere GPUs maiores
            return max(self.gpus.values(), key=lambda g: g.memory_total)
        else:
            # Decode é mais intensivo em memória, prefere GPUs com mais memória livre
            return max(self.gpus.values(), key=lambda g: g.memory_free)
    
    def update_gpu_stats(self):
        """Atualiza estatísticas das GPUs."""
        try:
            import torch
            for device_id, gpu in self.gpus.items():
                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(device_id)
                    mem_info = torch.cuda.mem_get_info(device_id)
                    
                    gpu.memory_free = mem_info[0] / (1024**3)
                    gpu.memory_used = (mem_info[1] - mem_info[0]) / (1024**3)
                    gpu.memory_total = mem_info[1] / (1024**3)
        except Exception as e:
            logger.debug("Erro ao atualizar stats das GPUs: %s", str(e))


class PrefillEngine:
    """Engine para fase de prefill."""
    
    def __init__(self, config: InferenceConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._lock = threading.RLock()
        
        self._models: Dict[int, Any] = {}  # device_id -> model
        self._tokenizers: Dict[int, Any] = {}  # device_id -> tokenizer
        
        logger.info("Prefill Engine inicializado")
    
    def load_model(self, model_path: str, device_ids: List[int] = None):
        """Carrega modelo para GPUs de prefill."""
        if device_ids is None:
            device_ids = self.config.prefill_devices or [0]
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            for device_id in device_ids:
                device = torch.device(f"cuda:{device_id}")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map=device,
                    attn_implementation="flash_attention_2" if self.config.enable_overlap else "eager",
                )
                
                self._models[device_id] = model
                self._tokenizers[device_id] = tokenizer
                
                logger.info("Modelo carregado na GPU %d para prefill", device_id)
                
        except Exception as e:
            logger.error("Erro ao carregar modelo para prefill: %s", str(e))
    
    def prefill(self, request: InferenceRequest, device_id: int = None) -> Tuple[Any, float]:
        """Executa prefill de uma requisição."""
        if device_id is None:
            device_id = self.config.prefill_devices[0] if self.config.prefill_devices else 0
        
        model = self._models.get(device_id)
        tokenizer = self._tokenizers.get(device_id)
        
        if not model or not tokenizer:
            raise RuntimeError(f"Modelo não carregado na GPU {device_id}")
        
        start_time = time.time()
        
        try:
            import torch
            
            inputs = tokenizer(request.prompt, return_tensors="pt")
            inputs = {k: v.to(f"cuda:{device_id}") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs, use_cache=True)
            
            prefill_time = (time.time() - start_time) * 1000
            
            return outputs.past_key_values, prefill_time
            
        except Exception as e:
            logger.error("Erro no prefill: %s", str(e))
            raise


class DecodeEngine:
    """Engine para fase de decode."""
    
    def __init__(self, config: InferenceConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._lock = threading.RLock()
        
        self._models: Dict[int, Any] = {}
        self._tokenizers: Dict[int, Any] = {}
        
        logger.info("Decode Engine inicializado")
    
    def load_model(self, model_path: str, device_ids: List[int] = None):
        """Carrega modelo para GPUs de decode."""
        if device_ids is None:
            device_ids = self.config.decode_devices or [0]
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            for device_id in device_ids:
                device = torch.device(f"cuda:{device_id}")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map=device,
                    attn_implementation="flash_attention_2" if self.config.enable_overlap else "eager",
                )
                
                self._models[device_id] = model
                self._tokenizers[device_id] = tokenizer
                
                logger.info("Modelo carregado na GPU %d para decode", device_id)
                
        except Exception as e:
            logger.error("Erro ao carregar modelo para decode: %s", str(e))
    
    def decode(self, request: InferenceRequest, past_key_values: Any,
              device_id: int = None) -> Tuple[List[str], float]:
        """Executa decode de uma requisição."""
        if device_id is None:
            device_id = self.config.decode_devices[0] if self.config.decode_devices else 0
        
        model = self._models.get(device_id)
        tokenizer = self._tokenizers.get(device_id)
        
        if not model or not tokenizer:
            raise RuntimeError(f"Modelo não carregado na GPU {device_id}")
        
        start_time = time.time()
        
        try:
            import torch
            
            generated_tokens = []
            current_input = torch.tensor([[tokenizer.bos_token_id]]).to(f"cuda:{device_id}")
            
            for _ in range(request.max_tokens):
                with torch.no_grad():
                    outputs = model(
                        input_ids=current_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                
                next_token_logits = outputs.logits[:, -1, :] / request.temperature
                
                if request.top_k > 0:
                    top_k_logits, _ = torch.topk(next_token_logits, request.top_k)
                    next_token_logits[next_token_logits < top_k_logits[:, -1:]] = float('-inf')
                
                if request.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > request.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                generated_tokens.append(next_token.item())
                
                if next_token.item() == tokenizer.eos_token_id:
                    break
                
                current_input = next_token.unsqueeze(0)
                past_key_values = outputs.past_key_values
            
            decode_time = (time.time() - start_time) * 1000
            
            decoded_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            return [decoded_text], decode_time
            
        except Exception as e:
            logger.error("Erro no decode: %s", str(e))
            raise


class DisaggregatedInferenceEngine:
    """Engine principal de inferência disagregada."""
    
    def __init__(self, config: InferenceConfig = None) -> None:
        self.config = config or InferenceConfig()
        self.gpu_manager = GPUManager()
        self.prefill_engine = PrefillEngine(self.config, self.gpu_manager)
        self.decode_engine = DecodeEngine(self.config, self.gpu_manager)
        
        self._lock = threading.RLock()
        self._request_queue: List[InferenceRequest] = []
        self._active_requests: Dict[str, InferenceRequest] = {}
        
        logger.info(
            "Disaggregated Inference Engine inicializado (prefill devices: %s, decode devices: %s)",
            self.config.prefill_devices,
            self.config.decode_devices
        )
    
    def load_model(self, model_path: str):
        """Carrega modelo em todas as GPUs configuradas."""
        self.prefill_engine.load_model(model_path, self.config.prefill_devices)
        self.decode_engine.load_model(model_path, self.config.decode_devices)
    
    def infer(self, request: InferenceRequest) -> InferenceResult:
        """Executa inferência completa (prefill + decode)."""
        start_time = time.time()
        
        result = InferenceResult(
            request_id=request.request_id,
            tokens=[],
            text="",
        )
        
        try:
            prefill_device = self.gpu_manager.get_best_gpu_for_phase(InferencePhase.PREFILL)
            prefill_device_id = prefill_device.device_id if prefill_device else 0
            
            past_key_values, prefill_time = self.prefill_engine.prefill(
                request, prefill_device_id
            )
            result.prefill_time_ms = prefill_time
            
            decode_device = self.gpu_manager.get_best_gpu_for_phase(InferencePhase.DECODE)
            decode_device_id = decode_device.device_id if decode_device else 0
            
            tokens, decode_time = self.decode_engine.decode(
                request, past_key_values, decode_device_id
            )
            result.decode_time_ms = decode_time
            result.tokens = tokens
            result.text = tokens[0] if tokens else ""
            
            result.prompt_tokens = len(request.prompt.split())
            result.completion_tokens = len(result.text.split())
            result.total_tokens = result.prompt_tokens + result.completion_tokens
            
            result.total_time_ms = (time.time() - start_time) * 1000
            
            if result.total_time_ms > 0:
                result.tokens_per_second = (result.completion_tokens / result.total_time_ms) * 1000
            
            if prefill_device:
                result.gpu_usage[prefill_device_id] = {
                    "memory_used": prefill_device.memory_used,
                    "memory_total": prefill_device.memory_total,
                }
            if decode_device:
                result.gpu_usage[decode_device_id] = {
                    "memory_used": decode_device.memory_used,
                    "memory_total": decode_device.memory_total,
                }
            
            result.phase_timings = {
                "prefill_ms": result.prefill_time_ms,
                "decode_ms": result.decode_time_ms,
                "total_ms": result.total_time_ms,
            }
            
            logger.debug(
                "Inferência concluída: %d tokens em %.2fms (%.2f tok/s)",
                result.completion_tokens,
                result.total_time_ms,
                result.tokens_per_second
            )
            
            return result
            
        except Exception as e:
            logger.error("Erro na inferência: %s", str(e))
            result.total_time_ms = (time.time() - start_time) * 1000
            result.text = f"Erro: {str(e)}"
            return result
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status do engine."""
        self.gpu_manager.update_gpu_stats()
        
        return {
            "enabled": self.config.enabled,
            "prefill_devices": self.config.prefill_devices,
            "decode_devices": self.config.decode_devices,
            "gpu_count": len(self.gpu_manager.gpus),
            "gpus": {
                gpu.device_id: {
                    "name": gpu.name,
                    "memory_total": gpu.memory_total,
                    "memory_used": gpu.memory_used,
                    "memory_free": gpu.memory_free,
                }
                for gpu in self.gpu_manager.gpus.values()
            },
            "active_requests": len(self._active_requests),
        }
    
    def optimize_for_model(self, model_size: str):
        """Otimiza configuração para um tamanho de modelo específico."""
        model_configs = {
            "7B": InferenceConfig(
                enabled=True,
                prefill_devices=[0],
                decode_devices=[0],
                max_batch_size=32,
                max_sequence_length=4096,
                tensor_parallel_size=1,
            ),
            "13B": InferenceConfig(
                enabled=True,
                prefill_devices=[0],
                decode_devices=[0],
                max_batch_size=16,
                max_sequence_length=4096,
                tensor_parallel_size=2,
            ),
            "70B": InferenceConfig(
                enabled=True,
                prefill_devices=[0, 1],
                decode_devices=[2, 3],
                max_batch_size=8,
                max_sequence_length=8192,
                tensor_parallel_size=4,
            ),
            "405B": InferenceConfig(
                enabled=True,
                prefill_devices=[0, 1, 2, 3],
                decode_devices=[4, 5, 6, 7],
                max_batch_size=4,
                max_sequence_length=8192,
                tensor_parallel_size=8,
            ),
        }
        
        optimized_config = model_configs.get(model_size)
        if optimized_config:
            self.config = optimized_config
            self.prefill_engine.config = optimized_config
            self.decode_engine.config = optimized_config
            
            logger.info("Configuração otimizada para modelo %s", model_size)


disaggregated_engine = DisaggregatedInferenceEngine()