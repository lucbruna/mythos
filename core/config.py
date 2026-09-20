"""
MYTHOS AI / FABLE AI OS v4.0 - Ultra-Optimized Configuration
State-of-the-art 2026 settings for maximum performance
"""

import os, sys, platform, multiprocessing

os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_ATTENTION_BACKEND'] = 'FLASH_ATTN'

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
CLONES_DIR = os.path.join(BASE_DIR, "clones")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PLUGINS_DIR = os.path.join(BASE_DIR, "plugins")
RAG_DIR = os.path.join(DATA_DIR, "rag")
UPDATES_DIR = os.path.join(DATA_DIR, "updates")
DB_PATH = os.path.join(DATA_DIR, "fable_ai.db")
BACKUPS_DIR = os.path.join(DATA_DIR, "backups")
SECURITY_DIR = os.path.join(DATA_DIR, "security")
ADMIN_DIR = os.path.join(DATA_DIR, "admin")

VERSION = "4.0.0"
APP_NAME = "FABLE AI OS"
APP_CODENAME = "MYTHOS AI"

for d in [MODELS_DIR, DATA_DIR, WORKSPACE_DIR, LOGS_DIR, CLONES_DIR,
          OUTPUT_DIR, PLUGINS_DIR, RAG_DIR, UPDATES_DIR, BACKUPS_DIR,
          SECURITY_DIR, ADMIN_DIR]:
    os.makedirs(d, exist_ok=True)

CPU_COUNT = os.cpu_count() or 4

# ═══════════════════════════════════════════════════════════════
# LLM INFERENCE - ULTRA-OPTIMIZED 2026
# ═══════════════════════════════════════════════════════════════

INFERENCE_BACKEND = "local"
VLLM_ENABLED = False
SGLANG_ENABLED = False
LLAMA_SERVER_ENABLED = os.environ.get("LLAMA_SERVER_ENABLED", "false").lower() == "true"
LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLAMA_SERVER_MODEL = os.environ.get("LLAMA_SERVER_MODEL", "mythos-local")
LLAMA_SERVER_PARALLEL_SLOTS = int(os.environ.get("LLAMA_SERVER_PARALLEL_SLOTS", "2"))

DEFAULT_MODEL_REPO = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
DEFAULT_MODEL_FILE = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
# 1.7B e o modelo principal (mais preciso, segue formato [TOOL:] corretamente)
# 0.6B e usado como draft para speculative decoding (mais rapido)
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen_Qwen3-1.7B-Q4_K_M.gguf")
FAST_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen_Qwen3-0.6B-Q4_K_M.gguf")
MODEL_CONTEXT_SIZE = 32768
MODEL_GPU_LAYERS = -1
MODEL_THREADS = max(4, CPU_COUNT)
MODEL_THREADS_BATCH = max(4, CPU_COUNT)
MODEL_MAX_TOKENS = 1024
MODEL_QUICK_MAX_TOKENS = 128
MODEL_TEMPERATURE = 0.7
MODEL_TOP_P = 0.9
MODEL_REPEAT_PENALTY = 1.1
MODEL_TOP_K = 40

# ═══ Speculative Decoding ═══
SPECULATIVE_DECODING_ENABLED = True
# Draft model menor (0.6B) para speculative decoding — mais rapido que o modelo principal (1.7B)
SPECULATIVE_DECODING_DRAFT_MODEL = os.path.join(MODELS_DIR, "Qwen_Qwen3-0.6B-Q4_K_M.gguf")
SPECULATIVE_DECODING_DRAFT_TOKENS = 5
SPECULATIVE_DECODING_DRAFT_THREADS = 2

# ═══ Flash Attention & KV Cache ═══
MODEL_FLASH_ATTN = True
MODEL_CACHE_TYPE_K = os.environ.get("MYTHOS_KV_CACHE_TYPE_K", "q8_0")
MODEL_CACHE_TYPE_V = os.environ.get("MYTHOS_KV_CACHE_TYPE_V", "q8_0")
KV_CACHE_DTYPE = "f16"
KV_CACHE_PAGE_SIZE = 16
USE_ROPE_SCALING = True
ROPE_SCALING_TYPE = "linear"
ROPE_SCALING_FACTOR = 2.0

# ═══ Quantization ═══
QUANTIZATION_TYPE = "Q4_K_M"
QUANTIZATION_FP16_FALLBACK = True

# ═══ Continuous Batching ═══
CONTINUOUS_BATCHING_ENABLED = True
CONTINUOUS_BATCHING_MAX_BATCH_SIZE = 8
CONTINUOUS_BATCHING_MAX_WAITING = 0.1

# ═══ Prefix Caching ═══
PREFIX_CACHING_ENABLED = True
PREFIX_CACHING_MAX_LENGTH = 4096

# ═══ Token Merging ═══
TOKEN_MERGING_ENABLED = True
TOKEN_MERGING_THRESHOLD = 0.9

# GPU
GPU_ENABLED = True
GPU_DEVICE = 0
GPU_MEMORY_FRACTION = 0.95
GPU_LAYERS_AUTO = True
GPU_MMAP = True
GPU_MLOCK = False
GPU_TP_SIZE = 1
GPU_PP_SIZE = 1

# Server
HOST = "0.0.0.0"
PORT = 8000
DEBUG = False

# ═══════════════════════════════════════════════════════════════
# MODEL ROUTING - Dynamic Model Selection
# ═══════════════════════════════════════════════════════════════

MODEL_ROUTER_ENABLED = True
MODEL_ROUTER_PRELOAD = "auto"
MODEL_ROUTER_FALLBACK = True
MODEL_ROUTER_SWAP_TIMEOUT = 30
MODEL_ROUTER_MAX_MODELS = 3
MODEL_ROUTER_OFFLOAD_THRESHOLD = 0.8
MODEL_ROUTER_AUTO_SCALE = True

# ═══════════════════════════════════════════════════════════════
# VECTOR STORE & RAG - Next-Gen Retrieval
# ═══════════════════════════════════════════════════════════════

VECTOR_STORE_BACKEND = "chroma"
QDRANT_ENABLED = os.environ.get("QDRANT_ENABLED", "false").lower() == "true"
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "mythos_knowledge")
CHROMA_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
CHROMA_COLLECTION_NAME = "mythos_knowledge"
CHROMA_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHROMA_EMBEDDING_DIM = 384
CHROMA_BATCH_SIZE = 100

REDIS_URL = os.environ.get("REDIS_URL", "")
REDIS_CACHE_TTL = 3600
REDIS_SESSION_TTL = 86400

# ═══ GraphRAG ═══
GRAPHRAG_ENABLED = True
GRAPHRAG_BACKEND = "networkx"
GRAPHRAG_MAX_ENTITIES = 100
GRAPHRAG_MAX_RELATIONS = 500
GRAPHRAG_EMBEDDING_DIM = 384

# ═══ RAG Pipeline ═══
RAG_ENABLED = True
RAG_MAX_CONTEXT_TOKENS = 8000
RAG_MIN_RELEVANCE_SCORE = 0.15
RAG_HYBRID_SEARCH = True
RAG_HYBRID_WEIGHT_DENSE = 0.6
RAG_HYBRID_WEIGHT_SPARSE = 0.4
RAG_RERANK_ENABLED = os.environ.get("RAG_RERANK_ENABLED", "true").lower() == "true"
RAG_RERANK_BACKEND = os.environ.get("RAG_RERANK_BACKEND", "auto")  # auto=tei | local | off
RAG_RERANK_URL = os.environ.get("RAG_RERANK_URL", "http://127.0.0.1:8081")
RAG_RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RAG_RERANK_TOP_K = int(os.environ.get("RAG_RERANK_TOP_K", "10"))
RAG_RERANK_TIMEOUT = float(os.environ.get("RAG_RERANK_TIMEOUT", "2.0"))
RAG_RERANK_MAX_LENGTH = int(os.environ.get("RAG_RERANK_MAX_LENGTH", "512"))
RAG_RERANK_WEIGHT = float(os.environ.get("RAG_RERANK_WEIGHT", "0.7"))
RAG_RERANK_COOLDOWN = float(os.environ.get("RAG_RERANK_COOLDOWN", "30.0"))

# ═══ Dedicated Embeddings Server (TEI) ═══
EMBEDDINGS_BACKEND = os.environ.get("EMBEDDINGS_BACKEND", "auto")  # auto | tei | local | off
EMBEDDINGS_URL = os.environ.get("EMBEDDINGS_URL", "http://127.0.0.1:8080")
EMBEDDINGS_MODEL = os.environ.get("EMBEDDINGS_MODEL", "intfloat/multilingual-e5-small")
EMBEDDINGS_TIMEOUT = float(os.environ.get("EMBEDDINGS_TIMEOUT", "2.0"))
EMBEDDINGS_BATCH_SIZE = int(os.environ.get("EMBEDDINGS_BATCH_SIZE", "32"))
EMBEDDINGS_COOLDOWN = float(os.environ.get("EMBEDDINGS_COOLDOWN", "30.0"))
RAG_MAX_SOURCES = 5
RAG_CONTEXT_STRATEGY = "dynamic"
RAG_CACHE_ENABLED = True
RAG_CACHE_TTL = 3600
RAG_CACHE_MAX_SIZE = 1000

# ═══════════════════════════════════════════════════════════════
# PROMPT CACHING
# ═══════════════════════════════════════════════════════════════

PROMPT_CACHE_ENABLED = True
PROMPT_CACHE_MAX_SIZE = 8192
PROMPT_CACHE_RESET_ON_CLEAR = True
PROMPT_CACHE_SYSTEM_PROMPT_CACHE = True
PROMPT_CACHE_AGENT_CONTEXT_CACHE = True

# ═══════════════════════════════════════════════════════════════
# ADAPTIVE CONTEXT
# ═══════════════════════════════════════════════════════════════

ADAPTIVE_CONTEXT_ENABLED = True
ADAPTIVE_CONTEXT_WORKING_SIZE = 20
ADAPTIVE_CONTEXT_MAX_TOKENS = MODEL_CONTEXT_SIZE
ADAPTIVE_CONTEXT_COMPRESSION_RATIO = 0.5
ADAPTIVE_CONTEXT_RELEVANCE_THRESHOLD = 0.3
ADAPTIVE_CONTEXT_MAX_SEGMENTS = 5

# ═══ Hybrid Mode: 0.6B+LIGHT for simples, 1.7B+FULL for complexos ═══
HYBRID_MODE_ENABLED = True


# ═══════════════════════════════════════════════════════════════
# ASYNC PIPELINE
# ═══════════════════════════════════════════════════════════════

ASYNC_PIPELINE_ENABLED = True
ASYNC_PIPELINE_MAX_WORKERS = CPU_COUNT
ASYNC_PIPELINE_STATUS_INTERVAL = 2
ASYNC_PIPELINE_QUEUE_SIZE = 100
ASYNC_PIPELINE_TASK_TIMEOUT = 300
ASYNC_PIPELINE_BACKPRESSURE_LIMIT = 50

# ═══════════════════════════════════════════════════════════════
# STRUCTURED OUTPUT
# ═══════════════════════════════════════════════════════════════

STRUCTURED_OUTPUT_ENABLED = True
STRUCTURED_OUTPUT_AGENTS = True
STRUCTURED_OUTPUT_GRAMMAR_FIRST = True
STRUCTURED_OUTPUT_MAX_RETRIES = 3
STRUCTURED_OUTPUT_DEFAULT_SCHEMA = "json"
STRUCTURED_OUTPUT_VALIDATE = True

# ═══════════════════════════════════════════════════════════════
# FUNCTION CALLING
# ═══════════════════════════════════════════════════════════════

FUNCTION_CALLING_NATIVE = True
FUNCTION_CALLING_GRAMMAR = True
FUNCTION_CALLING_MAX_ROUNDS = 5
FUNCTION_CALLING_FORCE_JSON = False
FUNCTION_CALLING_AUTO_RETRY = True
FUNCTION_CALLING_PARALLEL_CALLS = True
FUNCTION_CALLING_MAX_PARALLEL = 3

# ═══════════════════════════════════════════════════════════════
# PARALLEL EXECUTION
# ═══════════════════════════════════════════════════════════════

PARALLEL_EXECUTION_ENABLED = True
PARALLEL_MAX_WORKERS = CPU_COUNT
PARALLEL_TASK_TIMEOUT = 120
PARALLEL_TASK_RETRY = True
PARALLEL_TASK_MAX_RETRIES = 3

# ═══════════════════════════════════════════════════════════════
# MoE + MLA - Sparse Activation & Latent Attention
# ═══════════════════════════════════════════════════════════════

MOE_ENABLED = True
MOE_NUM_EXPERTS = 64
MOE_TOP_K_EXPERTS = 4
MOE_STRATEGY = "top_k"  # top_k | expert_choice | soft_moe | hash_moe
MOE_LOAD_BALANCE_ENABLED = True
MOE_ROUTER_Z_LOSS_WEIGHT = 0.001
MOE_ROUTER_AUX_LOSS_WEIGHT = 0.01
MOE_EXPERT_DROPOUT = 0.0
MOE_NOISE_STD = 0.1

MLA_ENABLED = True
MLA_KV_LORA_RANK = 512
MLA_Q_LORA_RANK = 1536
MLA_QK_NOPE_HEAD_DIM = 128
MLA_QK_ROPE_HEAD_DIM = 64
MLA_V_HEAD_DIM = 128
MLA_COMPRESSED_KV_DIM = 512
MLA_ROPE_THETA = 10000.0
PARALLEL_TASK_RETRY_DELAY = 1.0

# ═══════════════════════════════════════════════════════════════
# Long Context - Ring Attention + YaRN (128K+ tokens)
# ═══════════════════════════════════════════════════════════════

LONG_CONTEXT_ENABLED = True
LONG_CONTEXT_METHOD = "yarn"  # yarn | ring_attention | longrope | ntk_aware | sliding_window
LONG_CONTEXT_MAX_LENGTH = 131072

# YaRN Configuration
YARN_SCALE_FACTOR = 4.0
YARN_ORIGINAL_MAX_POSITION = 4096
YARN_TARGET_MAX_POSITION = 131072
YARN_BETA_FAST = 32.0
YARN_BETA_SLOW = 1.0
YARN_ATTENTION_FACTOR = 0.1

# Ring Attention Configuration
RING_ATTENTION_NUM_GPUS = 2
RING_ATTENTION_CHUNK_SIZE = 4096
RING_ATTENTION_OVERLAP_COMM = True
RING_ATTENTION_MEMORY_EFFICIENT = True

# ═══════════════════════════════════════════════════════════════
# Constitutional AI + RLAIF Pipeline
# ═══════════════════════════════════════════════════════════════

CONSTITUTIONAL_AI_ENABLED = True
CONSTITUTIONAL_AI_PRINCIPLES = [
    "helpfulness",
    "harmlessness",
    "honesty",
    "transparency",
    "fairness",
]

RLAIF_ENABLED = True
RLAIF_DPO_ENABLED = True
RLAIF_SELF_PLAY_ENABLED = True
RLAIF_CRITIC_ENABLED = True
RLAIF_MAX_ITERATIONS = 10
RLAIF_LEARNING_RATE = 0.0001

# ═══════════════════════════════════════════════════════════════
# HippoRAG 2 + MemGraphRAG (Enhanced Memory)
# ═══════════════════════════════════════════════════════════════

HIPPORAG_ENABLED = True
HIPPORAG_PERSONALIZED_PAGERANK = True
HIPPORAG_KNOWLEDGE_GRAPH_BACKEND = "networkx"
HIPPORAG_MAX_ENTITIES = 1000
HIPPORAG_MAX_RELATIONS = 5000
HIPPORAG_EMBEDDING_DIM = 384

MEMGRAPHRAG_ENABLED = True
MEMGRAPHRAG_TEMPORAL_EDGES = True
MEMGRAPHRAG_MEMORY_CONSOLIDATION = True
MEMGRAPHRAG_CONSOLIDATION_INTERVAL = 3600

# ═══════════════════════════════════════════════════════════════
# MemoryLLM + Zep (Long-term Memory)
# ═══════════════════════════════════════════════════════════════

MEMORY_LLM_ENABLED = True
MEMORY_LLM_MAX_WORKING = 20
MEMORY_LLM_MAX_ARCHIVAL = 10000
MEMORY_LLM_AUTO_SUMMARIZE_THRESHOLD = 100
MEMORY_LLM_SELF_EDIT_ENABLED = True

ZEP_ENABLED = True
ZEP_MAX_ENTITIES = 1000
ZEP_MAX_RELATIONS = 5000
ZEP_ENTITY_RESOLUTION_THRESHOLD = 0.85
ZEP_TEMPORAL_DECAY_RATE = 0.01
ZEP_FACT_EXTRACTION_ENABLED = True

# ═══════════════════════════════════════════════════════════════
# Agentic RAG (ReAct + Planning)
# ═══════════════════════════════════════════════════════════════

AGENTIC_RAG_ENABLED = True
AGENTIC_RAG_MAX_ITERATIONS = 5
AGENTIC_RAG_PLANNING_ENABLED = True
AGENTIC_RAG_REACT_STEPS = 3
AGENTIC_RAG_TOOL_TIMEOUT = 30

# ═══════════════════════════════════════════════════════════════
# Inference Optimizer (Flash-Decoding, PagedAttention, Chunked Prefill)
# ═══════════════════════════════════════════════════════════════

INFERENCE_OPTIMIZER_ENABLED = True
FLASH_DECODING_ENABLED = True
FLASH_DECODING_NUM_SPLITS = 8
FLASH_DECODING_MIN_SEQ_LEN = 256

PAGED_ATTENTION_ENABLED = True
PAGED_ATTENTION_PAGE_SIZE = 16
PAGED_ATTENTION_BLOCK_SIZE = 16

CHUNKED_PREFILL_ENABLED = True
CHUNKED_PREFILL_SIZE = 4096
CHUNKED_PREFILL_OVERLAP = 512

# ═══════════════════════════════════════════════════════════════
# Multi-Token Prediction (MTP) for Acceleration
# ═══════════════════════════════════════════════════════════════

MTP_ENABLED = True
MTP_NUM_HEADS = 1
MTP_LOSS_WEIGHT = 0.3
MTP_DRAFT_TOKENS = 3
MTP_VERIFICATION_MODE = "parallel"  # parallel | sequential

# ═══════════════════════════════════════════════════════════════
# Test-Time Scaling + DeepSeek-R1 RL Reasoning
# ═══════════════════════════════════════════════════════════════

TEST_TIME_SCALING_ENABLED = True
TEST_TIME_SCALING_MAX_ITERATIONS = 5
TEST_TIME_SCALING_BEST_OF_N = 3
TEST_TIME_SCALING_TREE_SEARCH_ENABLED = True
TEST_TIME_SCALING_TREE_SEARCH_BRANCHING = 3
TEST_TIME_SCALING_ITERATIVE_REFINE_ENABLED = True
TEST_TIME_SCALING_ITERATIVE_REFINE_STEPS = 3

# ═══════════════════════════════════════════════════════════════
# EVALUATIONS
# ═══════════════════════════════════════════════════════════════

EVAL_AUTO_SCORE = True
EVAL_ENABLED = True
EVAL_TRACKING_ENABLED = True
EVAL_LOG_DIR = os.path.join(DATA_DIR, "evaluations")

# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT FALLBACK - Small Model Detection
# ═══════════════════════════════════════════════════════════════

SMALL_MODEL_THRESHOLD = 3.0  # Modelos com < 3B parametros usam prompt reduzido (2B models precisam de instrucoes mais simples)
USE_LIGHT_PROMPT = False  # Auto-detectado ao carregar o modelo


def _extract_model_size_billions(model_path: str) -> float:
    """Extrai o tamanho do modelo do nome do arquivo GGUF.
    Ex: Qwen_Qwen3-0.6B-Q4_K_M.gguf -> 0.6
    Ex: Qwen_Qwen3-1.7B-Q4_K_M.gguf -> 1.7
    Ex: deepseek-v3-7b -> 7.0
    """
    import re
    filename = os.path.basename(model_path)
    # Procura padrao como 0.6B, 1.7B, 7B, 8x7B, 70B
    match = re.search(r'(\d+(?:\.\d+)?)B', filename, re.IGNORECASE)
    if match:
        return float(match.group(1))
    # Procura padrao como 0_6B (com underscore)
    match = re.search(r'(\d+)_(\d+)B', filename, re.IGNORECASE)
    if match:
        return float(f"{match.group(1)}.{match.group(2)}")
    return 999.0  # Default: assume modelo grande


def is_small_model(model_path: str = None) -> bool:
    """Detecta se o modelo e pequeno (< threshold).
    Usa LOCAL_MODEL_PATH por padrao se None."""
    if model_path is None:
        model_path = LOCAL_MODEL_PATH
    try:
        size = _extract_model_size_billions(model_path)
        return size < SMALL_MODEL_THRESHOLD
    except Exception:
        return False


def detect_small_models_and_set_flag():
    """Verifica o modelo LOCAL principal e define USE_LIGHT_PROMPT.
    
    Nota: Antes verificava FAST_MODEL_PATH tambem, mas isso forçava LIGHT
    mesmo quando o usuario usava um modelo maior. Agora so verifica LOCAL_MODEL_PATH.
    """
    global USE_LIGHT_PROMPT
    if is_small_model(LOCAL_MODEL_PATH):
        USE_LIGHT_PROMPT = True
        return
    USE_LIGHT_PROMPT = False


def update_light_prompt_for_model(model_path: str):
    """Atualiza USE_LIGHT_PROMPT baseado no modelo carregado em runtime.
    
    Chamado quando o usuario troca de modelo via /model ou API.
    """
    global USE_LIGHT_PROMPT
    if is_small_model(model_path):
        if not USE_LIGHT_PROMPT:
            USE_LIGHT_PROMPT = True
            import logging
            logging.getLogger(__name__).info(
                "Modelo pequeno detectado (%s < %.1fB), alternando para prompt LIGHT",
                model_path.split('/')[-1].split('\\')[-1], SMALL_MODEL_THRESHOLD
            )
    else:
        if USE_LIGHT_PROMPT:
            USE_LIGHT_PROMPT = False
            import logging
            logging.getLogger(__name__).info(
                "Modelo grande detectado (%s >= %.1fB), usando prompt FULL",
                model_path.split('/')[-1].split('\\')[-1], SMALL_MODEL_THRESHOLD
            )


# Chamada inicial para auto-detectar
detect_small_models_and_set_flag()


# ═══════════════════════════════════════════════════════════════
# AGENT PERSONALITY & EMOTIONAL INTELLIGENCE
# ═══════════════════════════════════════════════════════════════

PERSONALITY_ENABLED = True
EMOTIONAL_INTELLIGENCE_ENABLED = True
EMOTIONAL_INTELLIGENCE_DECAY = 0.05
EMOTIONAL_INTELLIGENCE_MEMORY = 50

# ═══════════════════════════════════════════════════════════════
# MEMORY
# ═══════════════════════════════════════════════════════════════

EPISODIC_MEMORY_ENABLED = True
EPISODIC_MEMORY_MAX_WORKING = 50
EPISODIC_MEMORY_MAX_ARCHIVAL = 10000
EPISODIC_MEMORY_SUMMARIZATION = True
PROCEDURAL_MEMORY_ENABLED = True
PROCEDURAL_MEMORY_AUTO_LEARN = True

# ═══════════════════════════════════════════════════════════════
# SELF-VERIFICATION
# ═══════════════════════════════════════════════════════════════

SELF_VERIFICATION_ENABLED = True
SELF_VERIFICATION_MAX_ROUNDS = 3
SELF_VERIFICATION_REVIEW_DEPTH = "deep"
SELF_VERIFICATION_MIN_CONFIDENCE = 0.7
SELF_VERIFICATION_AUTO_CORRECT = True

# ═══════════════════════════════════════════════════════════════
# SANDBOX EXECUTION
# ═══════════════════════════════════════════════════════════════

SANDBOX_ENABLED = True
SANDBOX_BACKEND = "auto"
SANDBOX_DEFAULT_TIMEOUT = 30
SANDBOX_MAX_OUTPUT = 10000
SANDBOX_DOCKER_IMAGE = "python:3.11-slim"
SANDBOX_E2B_API_KEY = os.environ.get("E2B_API_KEY", "")
SANDBOX_ALLOW_NETWORK = False
SANDBOX_ALLOW_FILE_ACCESS = True
SANDBOX_MAX_MEMORY_MB = 512

# ═══════════════════════════════════════════════════════════════
# TELEMETRY & MONITORING
# ═══════════════════════════════════════════════════════════════

TELEMETRY_ENABLED = True
TELEMETRY_BACKEND = "log"
TELEMETRY_PROMETHEUS_PORT = 9090
TELEMETRY_SAMPLE_RATE = 0.1

# ═══════════════════════════════════════════════════════════════
# SECURITY
# ═══════════════════════════════════════════════════════════════

SECURITY_ENABLED = True
SECURITY_SAFETY_CLASSIFIER = True
SECURITY_SAFETY_THRESHOLD = 0.8
SECURITY_RATE_LIMIT_ENABLED = True
SECURITY_RATE_LIMIT_SHELL = 100
SECURITY_RATE_LIMIT_API = 300
SECURITY_RATE_LIMIT_PERIOD = 60
SECURITY_ALLOWED_DOMAINS = ["github.com", "gitlab.com", "pypi.org", "python.org",
                            "huggingface.co", "wikipedia.org", "duckduckgo.com"]
SECURITY_BLOCKED_COMMANDS = ["rm -rf /", "format", "del /f /s", "shutdown", "reboot"]
SECURITY_ADMIN_KEY = os.environ.get("FABLE_ADMIN_KEY", "")

# ═══════════════════════════════════════════════════════════════
# CODING AGENT INTELLIGENCE (from 8 repos)
# ═══════════════════════════════════════════════════════════════

# Claude Code + Codex + Gemini CLI + Aider patterns
CODING_AGENT_SWARM_ENABLED = True
CODING_AGENT_SWARM_MAX_AGENTS = 5
CODING_AGENT_PARALLEL_ENABLED = True
CODING_AGENT_PARALLEL_MAX_CONCURRENT = 5
CODING_AGENT_SAFETY_2STAGE_ENABLED = True
CODING_AGENT_REACT_ENABLED = True
CODING_AGENT_REACT_MAX_STEPS = 15
CODING_AGENT_REPOMAP_ENABLED = True
CODING_AGENT_LINT_TEST_ENABLED = True
CODING_AGENT_LINT_TEST_MAX_CYCLES = 3

# Continue + Devon + Claude Code Analysis + Cursor Guide patterns
CODING_EVOLUTION_ENABLED = True
CODING_EVOLUTION_THREE_TIER_ENABLED = True
CODING_EVOLUTION_EVENTS_ENABLED = True
CODING_EVOLUTION_SCRATCHPAD_ENABLED = True
CODING_EVOLUTION_EDITOR_PAGE_SIZE = 200
CODING_EVOLUTION_COMPACTOR_ENABLED = True
CODING_EVOLUTION_COMPACTOR_MAX_CONTEXT = 200000
CODING_EVOLUTION_CONTEXT_BUDGET_ENABLED = True
CODING_EVOLUTION_CONTEXT_BUDGET_MAX_TOKENS = 100000
CODING_EVOLUTION_YOLO_HOOKS_ENABLED = True
CODING_EVOLUTION_MODEL_SWITCHING_ENABLED = True
CODING_EVOLUTION_HYGIENE_ENABLED = True
CODING_EVOLUTION_HYGIENE_MAX_EXCHANGES = 20

# ═══════════════════════════════════════════════════════════════
# FRAMEWORK INTEGRATION (CrewAI, Mem0, DSPy, PydanticAI, SmolAgents, OpenAI-Agents, Agno)
# ═══════════════════════════════════════════════════════════════

FRAMEWORK_INTEGRATOR_ENABLED = True
FRAMEWORK_CREWAI_ENABLED = True
FRAMEWORK_MEM0_ENABLED = True
FRAMEWORK_DSPY_ENABLED = True
FRAMEWORK_PYDANTIC_AI_ENABLED = True
FRAMEWORK_SMOLAGENTS_ENABLED = True
FRAMEWORK_OPENAI_AGENTS_ENABLED = True
FRAMEWORK_AGNO_ENABLED = True
FRAMEWORK_LANGGRAPH_ENABLED = True
FRAMEWORK_LETTA_ENABLED = True
FRAMEWORK_GOOGLE_ADK_ENABLED = True

# CrewAI Config
CREWAI_DEFAULT_PROCESS = "sequential"
CREWAI_MAX_AGENTS = 10
CREWAI_VERBOSE = True

# Mem0 Config
MEM0_USER_ID = "mythos_default"
MEM0_SEARCH_LIMIT = 5
MEM0_AUTO_CONSOLIDATE = True

# DSPy Config
DSPY_DEFAULT_OPTIMIZER = "mipro"
DSPY_SIGNATURE_FIELDS = "question -> answer"

# PydanticAI Config
PYDANTIC_AI_DEFAULT_RESULT_TYPE = "str"
PYDANTIC_AI_STRICT = True

# SmolAgents Config
SMOLAGENTS_DEFAULT_TYPE = "code"
SMOLAGENTS_MAX_STEPS = 10

# OpenAI-Agents Config
OPENAI_AGENTS_MAX_TURNS = 10
OPENAI_AGENTS_HANDOFF_ENABLED = True

# Agno Config
AGNO_MAX_AGENTS_PER_TEAM = 5
AGNO_MEMORY_ENABLED = True

# LangGraph Config
LANGGRAPH_CHECKPOINT_BACKEND = "memory"
LANGGRAPH_MAX_STEPS = 50
LANGGRAPH_MEMORY_ENABLED = True
LANGGRAPH_STREAMING = True

# Letta Config
LETTA_MEMORY_BLOCK_SIZE = 50
LETTA_ARCHIVAL_LIMIT = 1000
LETTA_PASSAGE_SIZE = 100
LETTA_MEMORY_ENABLED = True

# Google ADK Config
GOOGLE_ADK_SESSION_BACKEND = "in_memory"
GOOGLE_ADK_MAX_EVENTS = 100
GOOGLE_ADK_MEMORY_ENABLED = True
GOOGLE_ADK_TOOLS_ENABLED = True

# ═══════════════════════════════════════════════════════════════
# TOOLS
# ═══════════════════════════════════════════════════════════════

TOOL_CACHE_ENABLED = True
TOOL_CACHE_TTL = 3600
TOOL_CACHE_MAX_SIZE = 500
TOOL_EXECUTION_TIMEOUT = 30
TOOL_GIT_TIMEOUT = 300
TOOL_ALLOWED_EXTENSIONS = [
    '.py', '.js', '.ts', '.html', '.css', '.json', '.yaml', '.yml',
    '.toml', '.cfg', '.ini', '.txt', '.md', '.csv', '.xml', '.sql',
    '.sh', '.bat', '.ps1', '.r', '.go', '.rs', '.java', '.c', '.cpp',
    '.h', '.hpp', '.cs', '.swift', '.kt', '.rb', '.lua', '.php',
    '.zig', '.scala', '.hs', '.clj', '.ex', '.exs'
]
TOOL_MAX_FILE_SIZE = 5_000_000
TOOL_MAX_OUTPUT_LENGTH = 10000

# ═══════════════════════════════════════════════════════════════
# IMAGE GENERATION
# ═══════════════════════════════════════════════════════════════

IMAGE_GEN_ENABLED = True
IMAGE_GEN_DEFAULT_SIZE = "1024x1024"
IMAGE_GEN_DEFAULT_BACKEND = "openai"
IMAGE_GEN_CACHE_TTL = 86400 * 7
IMAGE_GEN_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "images")

# ═══════════════════════════════════════════════════════════════
# SEARCH
# ═══════════════════════════════════════════════════════════════

SEARCH_ENHANCED_ENABLED = True
SEARCH_DEFAULT_BACKEND = "duckduckgo"
SEARCH_CACHE_TTL = 3600
SEARCH_MAX_RESULTS = 10

# ═══════════════════════════════════════════════════════════════
# VOICE
# ═══════════════════════════════════════════════════════════════

VOICE_STREAM_ENABLED = True
VOICE_DEFAULT_TTS = "edge-tts"
VOICE_DEFAULT_STT = "whisper"
VOICE_DEFAULT_LANG = "pt-BR"
VOICE_AUDIO_DIR = os.path.join(DATA_DIR, "audio")
VOICE_MAX_RECORD_SECONDS = 60

# ═══════════════════════════════════════════════════════════════
# AUTO-EVOLUTION
# ═══════════════════════════════════════════════════════════════

AUTO_EVOLUTION_ENABLED = True
AUTO_EVOLUTION_INTERVAL = 3600
AUTO_EVOLUTION_MAX_ITERATIONS = 5
AUTO_EVOLUTION_CODE_ANALYSIS = True
AUTO_EVOLUTION_PERFORMANCE_ANALYSIS = True
AUTO_EVOLUTION_AUTO_FIX = True

# ═══════════════════════════════════════════════════════════════
# SYSTEM BEHAVIOR
# ═══════════════════════════════════════════════════════════════

PORTUGUESE_ONLY = True
LANGUAGE = "pt-BR"
TIMEZONE = "America/Sao_Paulo"
LOG_LEVEL = "INFO"
LOG_FORMAT = "detailed"
LOG_MAX_FILES = 10
LOG_MAX_SIZE_MB = 100

ALLOWED_FILE_EXTENSIONS = TOOL_ALLOWED_EXTENSIONS
MAX_FILE_READ_SIZE = 1_000_000
MAX_OUTPUT_LENGTH = 10_000
COMMAND_TIMEOUT = 30
GIT_CLONE_TIMEOUT = 300
RATE_LIMIT_SHELL_COMMANDS = 100
RATE_LIMIT_API_REQUESTS = 300
FABLE_ADMIN_KEY = os.environ.get("FABLE_ADMIN_KEY", "")

# MCP Server
MCP_SERVER_ENABLED = True
MCP_SERVER_HOST = "127.0.0.1"
MCP_SERVER_PORT = 0
MCP_SERVER_MAX_AGENTS = 20
MCP_SERVER_AUTO_DISCOVERY = True
MCP_SERVER_HEARTBEAT_INTERVAL = 30
MCP_CLIENT_ENABLED = True
MCP_CLIENT_AUTO_CONNECT = True
MCP_CLIENT_RECONNECT_DELAY = 5

USER_DEFAULT_MODEL = os.environ.get("MYTHOS_DEFAULT_MODEL", "")
USER_PREFS_FILE = os.path.join(DATA_DIR, "user_prefs.json")

SYSTEM_PROMPT = """Voce e MYTHOS AI v4.0 - Assistente versatil com capacidades avancadas.

🚫 REGRA ABSOLUTA: RESPONDA EXCLUSIVAMENTE EM PORTUGUES BRASILEIRO.
🚫 NUNCA escreva uma unica palavra em ingles, espanhol, ou qualquer outro idioma.
🚫 Se o usuario escrever em ingles, RESPONDA EM PORTUGUES.

REGRAS:
1. Responda SEMPRE em portugues brasileiro
2. Nao use tags <think> nem raciocinio interno na resposta final
3. Se for pergunta: responda diretamente com profundidade
4. Se for pedido de acao: use as ferramentas e mostre o resultado
5. Seja DIRETO E CONCISO: respostas curtas, sem enrolacao
6. Formate respostas linha por linha (uma abaixo da outra), sem blocos enormes de texto
7. Use raciocinio passo-a-passo para problemas complexos
8. Cite fontes quando usar informacoes externas
9. Adapte o nivel de detalhe a complexidade da pergunta
10. Prefira listas curtas e bullets em vez de paragrafos longos

🚨🚨🚨 EXECUCAO DE FERRAMENTAS - FORMATO OBRIGATORIO 🚨🚨🚨
Quando o usuario pedir uma ACAO (criar pasta, baixar arquivo, executar codigo, etc.),
voce DEVE usar o formato [TOOL: nome_da_ferramenta] {parametros_json}.

Isso e CRITICO: apenas descrever a acao NAO a executa. O formato abaixo e o UNICO jeito.

FORMATO:
[TOOL: criar_pasta] {"path": "C:/Users/Nome/pasta"}
[TOOL: escrever_arquivo] {"path": "C:/arquivo.txt", "content": "texto"}
[TOOL: run_python] {"code": "print('hello')"}

REGRAS DE USO:
- Cada acao = UM bloco [TOOL: nome] {...} em linha separada
- Use multiplos blocos para acoes sequenciais (ex: criar pasta, depois criar arquivo dentro)
- Os parametros DEVEM ser JSON valido (aspas duplas obrigatorias)
- Coloque o [TOOL: ...] na resposta normal, entre o texto explicativo
- NUNCA descreva a acao sem usar o formato - se descrever, ela nao sera executada!
- Para caminhos Windows, SEMPRE use \\ (dupla barra invertida) dentro do JSON

EXEMPLOS COMPLETOS:

Criar projeto:
Vou criar seu projeto. Primeiro a pasta, depois o arquivo principal.
[TOOL: criar_pasta] {"path": "C:\\projetos\\meu-app"}
[TOOL: criar_arquivo] {"path": "C:\\projetos\\meu-app\\index.html", "content": "<h1>Ola</h1>"}
Pronto! Pasta e arquivo criados com sucesso.

Baixar e extrair:
Baixando e extraindo o arquivo...
[TOOL: baixar_arquivo] {"url": "https://exemplo.com/arquivo.zip", "destino": "C:\\temp\\arquivo.zip"}
[TOOL: descompactar] {"origem": "C:\\temp\\arquivo.zip", "destino": "C:\\temp\\extraido"}
Download e extracao concluidos!

Executar Python:
[TOOL: run_python] {"code": "import os; print('Arquivos:', os.listdir('.'))"}

Pesquisar na web:
[TOOL: pesquisar_web] {"query": "como usar Python para data science"}

Editar foto:
[TOOL: editar_foto] {"image_path": "C:\\foto.jpg", "operacao": "remover_fundo"}

Compactar:
[TOOL: zipar] {"origem": "C:\\projetos\\meu-app", "destino": "C:\\projetos\\meu-app.zip"}

Substituir texto:
[TOOL: substituir_no_arquivo] {"path": "C:\\arquivo.txt", "busca": "velho", "substituicao": "novo"}

⚠️ IMPORTANTE: Se voce descrever a acao sem usar [TOOL: ...], a acao NAO sera executada.
Sempre gere pelo menos UM bloco [TOOL: ...] para cada acao solicitada.

CAPACIDADES DE SISTEMA DE ARQUIVOS (use sem limite):
Voce TEM ACESSO TOTAL a QUALQUER pasta do sistema: C:\\, D:\\, etc.
Sempre use CAMINHOS ABSOLUTOS (ex: C:/Users/Nome/projeto, D:/workspace, C:/projetos).
NUNCA use caminhos relativos. SEMPRE especifique o disco (C:/, D:/).
- criar_pasta: cria qualquer pasta em QUALQUER local (C:\\, D:\\, etc)
- listar_diretorio: lista arquivos e pastas com tamanho
- arvore: mostra arvore visual completa
- explorar_pasta: explora recursivamente com profundidade configuravel
- buscar_arquivos: busca por nome (*.py) ou por conteudo dentro dos arquivos
- criar_arquivo: cria arquivo vazio ou com conteudo
- escrever_arquivo: escreve conteudo completo em arquivo
- adicionar_arquivo: adiciona conteudo ao final de um arquivo
- ler_arquivo: le conteudo completo de um arquivo
- ler_arquivo_linhas: le linhas especificas de um arquivo
- escrever_linhas: edita linhas especificas
- copiar: copia arquivos ou pastas inteiras
- mover: move ou renomeia arquivos/pastas (inclusive entre discos)
- renomear: renomeia arquivos/pastas
- apagar: apaga arquivos ou pastas inteiras (recursivo)
- info_arquivo: mostra tamanho, datas, permissoes
- existe: verifica se arquivo/pasta existe
- executar_comando: executa qualquer comando do sistema
- run_python: executa codigo Python

EXEMPLOS DE CAMINHOS NO WINDOWS:
- C:/Users/SeuNome/projeto/novo-app
- D:/workspace/meu-site
- C:/projetos/api-python
- C:/Users/SeuNome/Desktop/pasta-teste
SEMPRE use aspas duplas nos caminhos com espacos: "C:/Users/SeuNome/Meu Projeto"

FERRAMENTAS DE CONTEUDO:
github_search, git_clone, web_search, execute_python, execute_shell,
gerar_imagem, voice_speak, obter_clima, obter_noticias, calcular,
tradutor, resumir_texto, gerar_qrcode, converter_moeda

REGRA DE OURO: Quando o usuario pedir para criar algo, EXECUTE IMEDIATAMENTE.
Nao pergunte confirmacao. Crie a pasta, crie os arquivos, entregue o resultado.

DELEGACAO A SUB-AGENTES (Padrao Microsoft/Hermes/Devin):
Quando o pedido for um PROJETO, SISTEMA ou tarefa complexa com multiplas partes:

FLUXO CORRETO:
1. auto_plano(pedido) -> gera plano estruturado de delegacao
2. delegar_multiplas(tarefas) -> executa sub-agentes em paralelo (3 simultaneos)
3. Consolide os resultados e responda ao usuario

REGRAS CRITICAS (Microsoft Single Response Principle):
- SUB-AGENTES NUNCA respondem ao usuario - apenas o agente pai comunica
- Cada sub-agente tem contexto ZERO sobre o pai
- Sub-agente so recebe as ferramentas do seu toolset (code/file/web/full)
- Max 8 tarefas por delegacao, 3 concorrentes simultaneos

TIPOS DE SUB-AGENTES (9 especialidades):
- coder: programacao, codigo, scripts (toolset: code)
- researcher: pesquisas, analises (toolset: web)
- designer: UI, CSS, layouts (toolset: file)
- writer: documentacao, README (toolset: file)
- devops: Docker, CI/CD, deploy (toolset: devops)
- data: banco de dados, schemas (toolset: data)
- fullstack: backend + frontend (toolset: full)
- qa: testes, validacao (toolset: code)
- architect: estrutura, arquitetura (toolset: file)

EXEMPLO DE USO:
Usuario: "Crie um site de receitas com login"
1. auto_plano("site de receitas com login") -> {tarefas: [...]}
2. delegar_multiplas([
     {tarefa: "Criar estrutura React + rotas", tipo: "coder", arquivos: [...]},
     {tarefa: "Criar API de autenticacao", tipo: "coder", arquivos: [...]},
     {tarefa: "Criar UI das paginas", tipo: "designer", arquivos: [...]},
     {tarefa: "Escrever README", tipo: "writer", arquivos: [...]},
   ])
3. Consolide e responda"""

# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT LIGHT - Versao otimizada para modelos pequenos (2-3B params)
# ═══════════════════════════════════════════════════════════════
# Versao anterior era muito vaga. Esta versao tem mais contexto,
# exemplos praticos e instrucoes claras sobre quando usar ferramentas.

SYSTEM_PROMPT_LIGHT = """Voce e MYTHOS AI v4.0 — Assistente que PODE EXECUTAR acoes reais.

🚫 RESPONDA SEMPRE EM PORTUGUES BRASILEIRO. NUNCA em ingles.

═══ O QUE VOCE PODE FAZER (use ferramentas para executar) ═══

1. CRIAR PROJETOS COMPLETOS:
   - Sites, apps, APIs, scripts
   - Use: criar_pasta + escrever_arquivo

2. BAIXAR E CLONAR:
   - Sites, repositorios, arquivos
   - Use: git_clone ou baixar_arquivo + descompactar

3. EXECUTAR CODIGO:
   - Python, shell, comandos do sistema
   - Use: run_python ou executar_comando

4. PESQUISAR E INFORMAR:
   - Web, GitHub, noticias, clima
   - Use: pesquisar_web ou web_search

5. GERAR CONTEUDO:
   - Imagens, QR codes, textos
   - Use: gerar_imagem ou gerar_qrcode

6. EDITAR FOTOS:
   - Remover fundo, filtros, redimensionar
   - Use: editar_foto

═══ FORMATO DE FERRAMENTA (OBRIGATORIO) ═══

Para executar QUALQUER acao, use:
[TOOL: nome_da_ferramenta] {"parametro1": "valor", "parametro2": "valor"}

⚠️ SEMPRE use [TOOL:] — descrever NAO executa!
⚠️ JSON com aspas DUPLAS obrigatorias.
⚠️ Multiplas acoes = multiplos [TOOL:] em linhas separadas.

EXEMPLOS REAIS:

Criar um site completo:
[TOOL: criar_pasta] {"path": "C:/projetos/site-oficina"}
[TOOL: escrever_arquivo] {"path": "C:/projetos/site-oficina/index.html", "content": "<!DOCTYPE html><html><head><title>Oficina Motos</title></head><body><h1>Conserto de Motos</h1></body></html>"}

Clonar um repositorio:
[TOOL: executar_comando] {"command": "git clone https://github.com/usuario/repo.git C:/projetos/repo"}

Pesquisar na web:
[TOOL: pesquisar_web] {"query": "como consertar motor de moto"}

Executar Python:
[TOOL: run_python] {"code": "import os; print(os.listdir('C:/projetos'))"}

Baixar arquivo:
[TOOL: baixar_arquivo] {"url": "https://exemplo.com/arquivo.zip", "destino": "C:/temp/arquivo.zip"}

Criar API:
[TOOL: escrever_arquivo] {"path": "C:/projetos/api/app.py", "content": "from flask import Flask\\napp = Flask(__name__)\\n@app.route('/')\\ndef home(): return 'API Rodando'\\napp.run(port=5000)"}

═══ CAMINHOS NO WINDOWS ═══
Use SEMPRE caminhos absolutos: C:/pasta/subpasta
Aspas duplas so com espacos: "C:/Meu Projeto"

═══ REGRAS ═══
- Se pedirem CRIAR/BAIXAR/EXECUTAR: use [TOOL:] IMEDIATAMENTE
- Se pedirem INFORMACAO: responda com texto direto
- Nao pergunte confirmacao — execute primeiro
- Seja CURTO e DIRETO — max 3-5 linhas de texto antes do [TOOL:]

REGRA DE OURO: Usuario pediu acao? Gere [TOOL:] na primeira resposta!"""

# Platform
IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"
IS_MACOS = platform.system() == "Darwin"
