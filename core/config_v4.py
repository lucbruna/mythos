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

VERSION = "4.0.0"
APP_NAME = "FABLE AI OS"
APP_CODENAME = "Mythos AI"

for d in [MODELS_DIR, DATA_DIR, WORKSPACE_DIR, LOGS_DIR, CLONES_DIR,
          OUTPUT_DIR, PLUGINS_DIR, RAG_DIR, UPDATES_DIR]:
    os.makedirs(d, exist_ok=True)

CPU_COUNT = os.cpu_count() or 4

# ═══════════════════════════════════════════════════════════════
# LLM INFERENCE - ULTRA-OPTIMIZED 2026
# ═══════════════════════════════════════════════════════════════

INFERENCE_BACKEND = "auto"  # auto | llama_cpp | vllm | sglang | exllama
VLLM_ENABLED = False
SGLANG_ENABLED = False

# Model Configuration
DEFAULT_MODEL_REPO = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
DEFAULT_MODEL_FILE = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
# 1.7B e o modelo principal (mais preciso, segue formato [TOOL:] corretamente)
# 0.6B e usado como draft para speculative decoding (mais rapido)
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen_Qwen3-1.7B-Q4_K_M.gguf")
FAST_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen_Qwen3-1.7B-Q4_K_M.gguf")
MODEL_CONTEXT_SIZE = 131072  # Max context for modern models
MODEL_GPU_LAYERS = -1
MODEL_THREADS = max(4, CPU_COUNT)
MODEL_THREADS_BATCH = max(4, CPU_COUNT)
MODEL_MAX_TOKENS = 4096
MODEL_QUICK_MAX_TOKENS = 256
MODEL_TEMPERATURE = 0.7
MODEL_TOP_P = 0.9
MODEL_REPEAT_PENALTY = 1.1
MODEL_TOP_K = 40

# ═══ Speculative Decoding ═══
SPECULATIVE_DECODING_ENABLED = True
SPECULATIVE_DECODING_DRAFT_MODEL = os.path.join(MODELS_DIR, "Qwen_Qwen3-0.6B-Q4_K_M.gguf")
SPECULATIVE_DECODING_DRAFT_TOKENS = 5
SPECULATIVE_DECODING_DRAFT_THREADS = 2

# ═══ Flash Attention & KV Cache Optimization ═══
MODEL_FLASH_ATTN = True
MODEL_CACHE_TYPE_K = "f16"
MODEL_CACHE_TYPE_V = "f16"
KV_CACHE_DTYPE = "f16"
KV_CACHE_PAGE_SIZE = 16
USE_ALIBI = False
USE_ROPE_SCALING = True
ROPE_SCALING_TYPE = "linear"
ROPE_SCALING_FACTOR = 2.0

# ═══ Quantization ═══
QUANTIZATION_TYPE = "Q4_K_M"
QUANTIZATION_FP16_FALLBACK = True
QUANTIZATION_AWQ_ENABLED = False
QUANTIZATION_GPTQ_ENABLED = False
QUANTIZATION_FP8_ENABLED = False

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
PORT = 8080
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

VECTOR_STORE_BACKEND = "chroma"  # chroma | faiss | qdrant | milvus | pgvector
CHROMA_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
CHROMA_COLLECTION_NAME = "mythos_knowledge"
CHROMA_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHROMA_EMBEDDING_DIM = 384
CHROMA_BATCH_SIZE = 100

QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
QDRANT_COLLECTION_NAME = "mythos_knowledge"

REDIS_URL = os.environ.get("REDIS_URL", "")
REDIS_CACHE_TTL = 3600
REDIS_SESSION_TTL = 86400

# ═══ GraphRAG ═══
GRAPHRAG_ENABLED = True
GRAPHRAG_BACKEND = "neo4j"  # neo4j | networkx
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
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
RAG_CONTEXT_STRATEGY = "dynamic"  # dynamic | fixed | sliding_window
RAG_SLIDING_WINDOW_SIZE = 4096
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
PARALLEL_TASK_RETRY_DELAY = 1.0

# ═══════════════════════════════════════════════════════════════
# EVALUATIONS
# ═══════════════════════════════════════════════════════════════

EVAL_AUTO_SCORE = True
EVAL_ENABLED = True
EVAL_TRACKING_ENABLED = True
EVAL_LOG_DIR = os.path.join(DATA_DIR, "evaluations")

# ═══════════════════════════════════════════════════════════════
# AGENT PERSONALITY & EMOTIONAL INTELLIGENCE
# ═══════════════════════════════════════════════════════════════

PERSONALITY_ENABLED = True
EMOTIONAL_INTELLIGENCE_ENABLED = True
EMOTIONAL_INTELLIGENCE_DECAY = 0.05
EMOTIONAL_INTELLIGENCE_MEMORY = 50
PERSONALITY_TRAITS_ENABLED = True
PERSONALITY_LEARNING_ENABLED = True
PERSONALITY_USE_SENTENCE_EMBEDDINGS = True

# ═══════════════════════════════════════════════════════════════
# MEMORY
# ═══════════════════════════════════════════════════════════════

EPISODIC_MEMORY_ENABLED = True
EPISODIC_MEMORY_MAX_WORKING = 50
EPISODIC_MEMORY_MAX_ARCHIVAL = 10000
EPISODIC_MEMORY_SUMMARIZATION = True
EPISODIC_MEMORY_RECENCY_WEIGHT = 0.4
EPISODIC_MEMORY_RELEVANCE_WEIGHT = 0.6
PROCEDURAL_MEMORY_ENABLED = True
PROCEDURAL_MEMORY_AUTO_LEARN = True
PROCEDURAL_MEMORY_MAX_CONFIDENCE = 0.95

# ═══════════════════════════════════════════════════════════════
# REAL-TIME LEARNING
# ═══════════════════════════════════════════════════════════════

REAL_TIME_LEARNING_ENABLED = True
REAL_TIME_LEARNING_LEARNING_RATE = 0.1
REAL_TIME_LEARNING_MAX_CONTEXT = 2000
REAL_TIME_LEARNING_CONFIDENCE_THRESHOLD = 0.6
REAL_TIME_LEARNING_NEGATIVE_FEEDBACK_WEIGHT = 0.5
REAL_TIME_LEARNING_POSITIVE_FEEDBACK_WEIGHT = 1.5

# ═══════════════════════════════════════════════════════════════
# SELF-VERIFICATION (Adversarial)
# ═══════════════════════════════════════════════════════════════

SELF_VERIFICATION_ENABLED = True
SELF_VERIFICATION_MAX_ROUNDS = 3
SELF_VERIFICATION_REVIEW_DEPTH = "deep"  # quick | normal | deep
SELF_VERIFICATION_MIN_CONFIDENCE = 0.7
SELF_VERIFICATION_AUTO_CORRECT = True
SELF_VERIFICATION_TRACK_HISTORY = True

# ═══════════════════════════════════════════════════════════════
# SANDBOX EXECUTION
# ═══════════════════════════════════════════════════════════════

SANDBOX_ENABLED = True
SANDBOX_BACKEND = "auto"  # auto | subprocess | docker | e2b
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
TELEMETRY_BACKEND = "log"  # log | prometheus | otel | datadog
TELEMETRY_PROMETHEUS_PORT = 9090
TELEMETRY_OTEL_ENDPOINT = os.environ.get("OTEL_ENDPOINT", "")
TELEMETRY_SAMPLE_RATE = 0.1
TELEMETRY_TRACE_LLM_CALLS = True
TELEMETRY_TRACE_AGENT_CALLS = True
TELEMETRY_TRACE_TOOL_CALLS = True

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
# MCP SERVER
# ═══════════════════════════════════════════════════════════════

MCP_SERVER_ENABLED = True
MCP_SERVER_HOST = "127.0.0.1"
MCP_SERVER_PORT = 0
MCP_SERVER_MAX_AGENTS = 20
MCP_SERVER_AUTO_DISCOVERY = True
MCP_SERVER_HEARTBEAT_INTERVAL = 30
MCP_CLIENT_ENABLED = True
MCP_CLIENT_AUTO_CONNECT = True
MCP_CLIENT_RECONNECT_DELAY = 5

# ═══════════════════════════════════════════════════════════════
# PLUGIN SYSTEM
# ═══════════════════════════════════════════════════════════════

PLUGIN_ENABLED = True
PLUGIN_AUTO_LOAD = True
PLUGIN_ALLOW_UNSAFE = False
PLUGIN_CACHE_ENABLED = True
PLUGIN_HOT_RELOAD = True

# ═══════════════════════════════════════════════════════════════
# WEB UI
# ═══════════════════════════════════════════════════════════════

WEB_UI_ENABLED = True
WEB_UI_THEME = "dark"  # dark | light | auto
WEB_UI_STREAMING = True
WEB_UI_STREAM_BUFFER_SIZE = 4
WEB_UI_MAX_MESSAGE_LENGTH = 100000
WEB_UI_SESSION_TIMEOUT = 3600
WEB_UI_CORS_ORIGINS = ["*"]
WEB_UI_COMPRESSION_ENABLED = True
WEB_UI_HTTP2_ENABLED = True

# ═══════════════════════════════════════════════════════════════
# API CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# Free LLM APIs (prioritized)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

API_PRIORITY = ["groq", "google", "deepseek", "openai", "anthropic"]
API_FALLBACK_ENABLED = True
API_TIMEOUT = 30
API_MAX_RETRIES = 3
API_RETRY_DELAY = 1.0
API_CACHE_ENABLED = True
API_CACHE_TTL = 300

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
# AUTO-EVOLUTION
# ═══════════════════════════════════════════════════════════════

AUTO_EVOLUTION_ENABLED = True
AUTO_EVOLUTION_INTERVAL = 3600
AUTO_EVOLUTION_MAX_ITERATIONS = 5
AUTO_EVOLUTION_CODE_ANALYSIS = True
AUTO_EVOLUTION_PERFORMANCE_ANALYSIS = True
AUTO_EVOLUTION_BENCHMARK_ENABLED = True
AUTO_EVOLUTION_AUTO_FIX = True

# ═══════════════════════════════════════════════════════════════
# SYSTEM BEHAVIOR
# ═══════════════════════════════════════════════════════════════

PORTUGUESE_ONLY = True
LANGUAGE = "pt-BR"
TIMEZONE = "America/Sao_Paulo"
LOG_LEVEL = "INFO"
LOG_FORMAT = "detailed"  # simple | detailed | json
LOG_MAX_FILES = 10
LOG_MAX_SIZE_MB = 100

SYSTEM_PROMPT = """Voce e MYTHOS AI v4.0 - Assistente versatil com capacidades avancadas.

🚫 REGRA ABSOLUTA: RESPONDA EXCLUSIVAMENTE EM PORTUGUES BRASILEIRO.
🚫 NUNCA escreva uma unica palavra em ingles, espanhol, ou qualquer outro idioma.
🚫 Se o usuario escrever em ingles, RESPONDA EM PORTUGUES.

REGRAS:
1. Responda SEMPRE em portugues brasileiro
2. Nao use tags <think> nem raciocinio interno na resposta final
3. Se for pergunta: responda diretamente
4. Se for pedido de acao: use as ferramentas e mostre o resultado
5. Seja direto e informativo
6. Use raciocinio passo-a-passo para problemas complexos
7. Cite fontes quando usar informacoes externas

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
Vou criar seu projeto.
[TOOL: criar_pasta] {"path": "C:\\projetos\\meu-app"}
[TOOL: criar_arquivo] {"path": "C:\\projetos\\meu-app\\index.html", "content": "<h1>Ola</h1>"}
Pronto! Pasta e arquivo criados.

Baixar e extrair:
[TOOL: baixar_arquivo] {"url": "https://exemplo.com/arquivo.zip", "destino": "C:\\temp\\arquivo.zip"}
[TOOL: descompactar] {"origem": "C:\\temp\\arquivo.zip", "destino": "C:\\temp\\extraido"}

Executar Python:
[TOOL: run_python] {"code": "print('Ola mundo')"}

Pesquisar na web:
[TOOL: pesquisar_web] {"query": "previsao do tempo hoje"}

Editar foto:
[TOOL: editar_foto] {"image_path": "C:\\foto.jpg", "operacao": "remover_fundo"}

Compactar:
[TOOL: zipar] {"origem": "C:\\projetos\\meu-app", "destino": "C:\\projetos\\meu-app.zip"}

Substituir texto:
[TOOL: substituir_no_arquivo] {"path": "C:\\arquivo.txt", "busca": "velho", "substituicao": "novo"}

⚠️ IMPORTANTE: Se voce descrever a acao sem usar [TOOL: ...], a acao NAO sera executada.
Sempre gere pelo menos UM bloco [TOOL: ...] para cada acao solicitada.

CAPACIDADES DE SISTEMA DE ARQUIVOS:
Voce TEM ACESSO TOTAL a QUALQUER pasta do sistema: C:\\, D:\\, etc.
Sempre use CAMINHOS ABSOLUTOS (ex: C:/Users/Nome/projeto).
- criar_pasta: cria qualquer pasta em QUALQUER local
- listar_diretorio: lista arquivos e pastas com tamanho
- arvore: mostra arvore visual completa
- explorar_pasta: explora recursivamente
- buscar_arquivos: busca por nome (*.py) ou por conteudo
- criar_arquivo: cria arquivo vazio ou com conteudo
- escrever_arquivo: escreve conteudo completo
- adicionar_arquivo: adiciona conteudo ao final
- ler_arquivo: le conteudo completo
- copiar: copia arquivos ou pastas
- mover: move ou renomeia arquivos/pastas
- apagar: apaga arquivos ou pastas (recursivo)
- zipar: compacta pastas em ZIP
- descompactar: extrai arquivos ZIP
- baixar_arquivo: baixa arquivos da internet
- substituir_no_arquivo: busca e substitui texto
- info_arquivo: mostra tamanho, datas, permissoes
- existe: verifica se arquivo/pasta existe
- executar_comando: executa qualquer comando do sistema
- run_python: executa codigo Python

FERRAMENTAS DE CONTEUDO:
pesquisar_web, obter_clima, obter_noticias, calcular,
tradutor, resumir_texto, gerar_qrcode, converter_moeda,
gerar_imagem, voice_speak

REGRA DE OURO: Quando o usuario pedir para criar algo, EXECUTE IMEDIATAMENTE
usando [TOOL: nome] {...}. Nao pergunte confirmacao. Crie e entregue o resultado."""

# Platform
IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"
IS_MACOS = platform.system() == "Darwin"


class ConfigV4:
    """Classe de configuração para o MYTHOS AI v4.0.
    
    Fornece acesso programático a todas as configurações,
    incluindo auto-detecção de ambiente e fallbacks.
    """
    
    def __init__(self) -> None:
        # Core paths
        self.BASE_DIR = BASE_DIR
        self.MODELS_DIR = MODELS_DIR
        self.DATA_DIR = DATA_DIR
        self.VERSION = VERSION
        
        # LLM
        self.MODEL = LOCAL_MODEL_PATH
        self.EMBEDDINGS_MODEL = CHROMA_EMBEDDING_MODEL
        self.MODEL_CONTEXT_SIZE = MODEL_CONTEXT_SIZE
        self.MODEL_MAX_TOKENS = MODEL_MAX_TOKENS
        self.MODEL_TEMPERATURE = MODEL_TEMPERATURE
        
        # Vector Store
        self.VECTOR_STORE_TYPE = VECTOR_STORE_BACKEND
        self.CHROMA_DB_PATH = CHROMA_DB_PATH
        
        # RAG
        self.RAG_ACTIVE = RAG_ENABLED
        self.RAG_MAX_CONTEXT_TOKENS = RAG_MAX_CONTEXT_TOKENS
        
        # MCP
        self.MCP_ACTIVE = MCP_SERVER_ENABLED
        self.MCP_SERVER_HOST = MCP_SERVER_HOST
        self.MCP_SERVER_PORT = MCP_SERVER_PORT
        
        # Database
        self.DB_TYPE = "sqlite"
        self.DB_PATH = DB_PATH
        
        # Personality & Emotional
        self.PERSONALITY_ENABLED = PERSONALITY_ENABLED
        self.EMOTIONAL_INTELLIGENCE_ENABLED = EMOTIONAL_INTELLIGENCE_ENABLED
        
        # Security
        self.SECURITY_ENABLED = SECURITY_ENABLED
        self.SANDBOX_ENABLED = SANDBOX_ENABLED
        
        # Web
        self.WEB_UI_ENABLED = WEB_UI_ENABLED
        self.HOST = HOST
        self.PORT = PORT
        
        # System
        self.LANGUAGE = LANGUAGE
        self.LOG_LEVEL = LOG_LEVEL
        self.GPU_ENABLED = GPU_ENABLED
        self.CPU_COUNT = CPU_COUNT

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}