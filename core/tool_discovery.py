"""
╔══════════════════════════════════════════════════════════════╗
║     TOOL DISCOVERY - On-Demand Tool Loading (Codex-style)   ║
║                                                              ║
║ Instead of loading ALL 32 tools into every prompt, this     ║
║ system classifies the task and loads ONLY relevant tools.    ║
║                                                              ║
║ Inspired by Anthropic's Tool Search Tool pattern:            ║
║ - Classify task type → select relevant tool categories       ║
║ - Load only relevant tools → save tokens                    ║
║ - On-demand discovery → find tools mid-conversation         ║
║ - Tool relevance scoring → rank by usefulness               ║
╚══════════════════════════════════════════════════════════════╝
"""

import re
import time
import logging
import threading
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class ToolCategory(Enum):
    CODE = "code"
    FILE = "file"
    WEB = "web"
    MEDIA = "media"
    DATA = "data"
    UTILITY = "utility"
    ENTERTAINMENT = "entertainment"
    INFO = "info"
    AGENT = "agent"


# ─── Tool Registry with Categories ───────────────────────────

TOOL_CATEGORIES: Dict[str, List[str]] = {
    ToolCategory.CODE.value: [
        "run_python", "executar_comando",
    ],
    ToolCategory.FILE.value: [
        "ler_arquivo", "escrever_arquivo", "listar_diretorio",
    ],
    ToolCategory.WEB.value: [
        "pesquisar_web", "obter_noticias", "obter_wikipedia",
        "obter_dados_publicos", "encurtar_url",
    ],
    ToolCategory.MEDIA.value: [
        "gerar_imagem", "voice_speak", "obter_papel_parede",
        "gerar_qrcode", "obter_letra_musica", "obter_letra_musica_alt",
    ],
    ToolCategory.DATA.value: [
        "calcular", "obter_cotacao", "converter_moeda",
        "obter_localizacao_ip", "obter_cep",
    ],
    ToolCategory.UTILITY.value: [
        "obter_data_hora", "tradutor", "resumir_texto",
        "obter_definicao",
    ],
    ToolCategory.ENTERTAINMENT.value: [
        "obter_piada", "obter_conselho", "obter_citacao",
        "obter_anime", "obter_filme",
    ],
    ToolCategory.INFO.value: [
        "obter_clima", "obter_github",
    ],
    ToolCategory.AGENT.value: [
        "delegar_tarefa", "delegar_multiplas",
    ],
}

# ─── Task → Tool Category Mapping ────────────────────────────

TASK_TO_CATEGORIES: Dict[str, List[str]] = {
    "coding": [ToolCategory.CODE.value, ToolCategory.FILE.value],
    "file_ops": [ToolCategory.FILE.value],
    "web_research": [ToolCategory.WEB.value, ToolCategory.INFO.value],
    "media": [ToolCategory.MEDIA.value],
    "data": [ToolCategory.DATA.value, ToolCategory.CODE.value],
    "info": [ToolCategory.INFO.value, ToolCategory.UTILITY.value],
    "entertainment": [ToolCategory.ENTERTAINMENT.value],
    "creative": [ToolCategory.MEDIA.value, ToolCategory.CODE.value],
    "utility": [ToolCategory.UTILITY.value, ToolCategory.DATA.value],
    "general": [],  # Load minimal set
}

# ─── Keyword → Category Mapping ──────────────────────────────

KEYWORD_TO_CATEGORY: Dict[str, List[str]] = {
    # Code keywords
    "python": [ToolCategory.CODE.value],
    "code": [ToolCategory.CODE.value],
    "execute": [ToolCategory.CODE.value],
    "run": [ToolCategory.CODE.value],
    "script": [ToolCategory.CODE.value],
    "program": [ToolCategory.CODE.value],
    "comando": [ToolCategory.CODE.value],
    "terminal": [ToolCategory.CODE.value],
    "shell": [ToolCategory.CODE.value],
    # File keywords
    "arquivo": [ToolCategory.FILE.value],
    "file": [ToolCategory.FILE.value],
    "ler": [ToolCategory.FILE.value],
    "escrever": [ToolCategory.FILE.value],
    "salvar": [ToolCategory.FILE.value],
    "listar": [ToolCategory.FILE.value],
    "pasta": [ToolCategory.FILE.value],
    "diretorio": [ToolCategory.FILE.value],
    "read": [ToolCategory.FILE.value],
    "write": [ToolCategory.FILE.value],
    "save": [ToolCategory.FILE.value],
    # Web keywords
    "pesquisar": [ToolCategory.WEB.value],
    "search": [ToolCategory.WEB.value],
    "web": [ToolCategory.WEB.value],
    "internet": [ToolCategory.WEB.value],
    "google": [ToolCategory.WEB.value],
    "buscar": [ToolCategory.WEB.value],
    "wikipedia": [ToolCategory.WEB.value],
    "noticia": [ToolCategory.WEB.value],
    "news": [ToolCategory.WEB.value],
    # Media keywords
    "imagem": [ToolCategory.MEDIA.value],
    "image": [ToolCategory.MEDIA.value],
    "foto": [ToolCategory.MEDIA.value],
    "video": [ToolCategory.MEDIA.value],
    "audio": [ToolCategory.MEDIA.value],
    "musica": [ToolCategory.MEDIA.value],
    "song": [ToolCategory.MEDIA.value],
    "letra": [ToolCategory.MEDIA.value],
    "qr": [ToolCategory.MEDIA.value],
    "falar": [ToolCategory.MEDIA.value],
    "fala": [ToolCategory.MEDIA.value],
    "voz": [ToolCategory.MEDIA.value],
    # Data keywords
    "calcular": [ToolCategory.DATA.value],
    "calc": [ToolCategory.DATA.value],
    "math": [ToolCategory.DATA.value],
    "moeda": [ToolCategory.DATA.value],
    "cotacao": [ToolCategory.DATA.value],
    "currency": [ToolCategory.DATA.value],
    "cep": [ToolCategory.DATA.value],
    "endereco": [ToolCategory.DATA.value],
    "ip": [ToolCategory.DATA.value],
    # Info keywords
    "clima": [ToolCategory.INFO.value],
    "weather": [ToolCategory.INFO.value],
    "temperatura": [ToolCategory.INFO.value],
    "github": [ToolCategory.INFO.value],
    # Entertainment keywords
    "piada": [ToolCategory.ENTERTAINMENT.value],
    "joke": [ToolCategory.ENTERTAINMENT.value],
    "conselho": [ToolCategory.ENTERTAINMENT.value],
    "advice": [ToolCategory.ENTERTAINMENT.value],
    "citacao": [ToolCategory.ENTERTAINMENT.value],
    "quote": [ToolCategory.ENTERTAINMENT.value],
    "anime": [ToolCategory.ENTERTAINMENT.value],
    "filme": [ToolCategory.ENTERTAINMENT.value],
    "movie": [ToolCategory.ENTERTAINMENT.value],
    # Agent/delegation keywords
    "delegar": [ToolCategory.AGENT.value, ToolCategory.FILE.value],
    "sub-agente": [ToolCategory.AGENT.value],
    "subagent": [ToolCategory.AGENT.value],
    "projeto": [ToolCategory.AGENT.value, ToolCategory.FILE.value, ToolCategory.CODE.value],
    "criar projeto": [ToolCategory.AGENT.value, ToolCategory.FILE.value],
    "desenvolver": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "construir": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "modulo": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "sistema": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "aplicacao": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "equipe": [ToolCategory.AGENT.value],
    "time": [ToolCategory.AGENT.value],
    "tarefa": [ToolCategory.AGENT.value],
    "paralelo": [ToolCategory.AGENT.value],
    "multiplas": [ToolCategory.AGENT.value],
    "fullstack": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "backend": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    "frontend": [ToolCategory.AGENT.value, ToolCategory.CODE.value],
    # Utility keywords
    "traduzir": [ToolCategory.UTILITY.value],
    "tradutor": [ToolCategory.UTILITY.value],
    "translate": [ToolCategory.UTILITY.value],
    "resumo": [ToolCategory.UTILITY.value],
    "resumir": [ToolCategory.UTILITY.value],
    "definicao": [ToolCategory.UTILITY.value],
    "definir": [ToolCategory.UTILITY.value],
    "data": [ToolCategory.UTILITY.value],
    "hora": [ToolCategory.UTILITY.value],
}


@dataclass
class ToolSearchResult:
    """Result of a tool search/discovery operation."""
    tool_name: str
    tool_schema: Dict
    relevance_score: float
    matched_keywords: List[str] = field(default_factory=list)
    category: str = ""


class ToolDiscovery:
    """
    On-demand tool discovery system.
    
    Instead of loading ALL tools into every prompt (wasting tokens),
    this system:
    1. Classifies the user's task
    2. Identifies relevant tool categories
    3. Returns ONLY the most relevant tools
    
    This saves ~60-70% of token usage for tool definitions.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tools_cache: Dict[str, Dict] = {}
        self._search_history: List[Dict] = []
        self._stats = {
            "total_searches": 0,
            "total_tools_discovered": 0,
            "avg_tools_per_search": 0.0,
            "category_hits": {},
        }

    def discover_tools(
        self,
        task_description: str,
        task_type: str = None,
        max_tools: int = 8,
    ) -> List[Dict]:
        """
        Discover relevant tools for a task description.
        
        Args:
            task_description: What the user wants to do
            task_type: Pre-classified task type (optional)
            max_tools: Maximum number of tools to return
            
        Returns:
            List of tool schemas, sorted by relevance
        """
        start = time.time()
        
        # Step 1: Classify the task
        categories = self._classify_task(task_description, task_type)
        
        # Step 2: Collect tools from relevant categories
        candidates = []
        for cat in categories:
            tool_names = TOOL_CATEGORIES.get(cat, [])
            for name in tool_names:
                schema = self._get_tool_schema(name)
                if schema:
                    score = self._score_tool_relevance(name, task_description, cat)
                    candidates.append(ToolSearchResult(
                        tool_name=name,
                        tool_schema=schema,
                        relevance_score=score,
                        category=cat,
                    ))
        
        # Step 3: Sort by relevance and return top N
        candidates.sort(key=lambda x: -x.relevance_score)
        selected = candidates[:max_tools]
        
        # Update stats
        elapsed_ms = (time.time() - start) * 1000
        with self._lock:
            self._stats["total_searches"] += 1
            self._stats["total_tools_discovered"] += len(selected)
            total = self._stats["total_searches"]
            self._stats["avg_tools_per_search"] = (
                (self._stats["avg_tools_per_search"] * (total - 1) + len(selected)) / total
            )
            for cat in categories:
                self._stats["category_hits"][cat] = self._stats["category_hits"].get(cat, 0) + 1
        
        logger.info(
            "Tool discovery: %d tools found for task '%s' (%.1fms)",
            len(selected), task_description[:50], elapsed_ms,
        )
        
        return [r.tool_schema for r in selected]

    def search_tools(self, query: str, max_results: int = 5) -> List[ToolSearchResult]:
        """
        Free-text search for tools by name or description.
        Used for mid-conversation tool discovery.
        """
        results = []
        query_lower = query.lower()
        words = set(query_lower.split())
        
        for name, schema in self._get_all_schemas().items():
            score = 0.0
            matched = []
            
            # Match tool name
            if query_lower in name.lower() or name.lower() in query_lower:
                score += 0.5
                matched.append(f"name:{name}")
            
            # Match keywords in name
            name_words = set(name.lower().split("_"))
            word_matches = words & name_words
            if word_matches:
                score += len(word_matches) * 0.2
                matched.extend([f"word:{w}" for w in word_matches])
            
            # Match description
            desc = schema.get("description", "").lower()
            desc_words = set(re.findall(r'\w+', desc))
            desc_matches = words & desc_words
            if desc_matches:
                score += len(desc_matches) * 0.1
                matched.extend([f"desc:{w}" for w in desc_matches])
            
            if score > 0:
                results.append(ToolSearchResult(
                    tool_name=name,
                    tool_schema=schema,
                    relevance_score=score,
                    matched_keywords=matched,
                ))
        
        results.sort(key=lambda x: -x.relevance_score)
        return results[:max_results]

    def get_tools_for_category(self, category: str) -> List[Dict]:
        """Get all tools in a specific category."""
        tool_names = TOOL_CATEGORIES.get(category, [])
        return [self._get_tool_schema(n) for n in tool_names if self._get_tool_schema(n)]

    def get_all_categories(self) -> Dict[str, List[str]]:
        """Get all categories and their tool names."""
        return dict(TOOL_CATEGORIES)

    def get_minimal_tools(self) -> List[Dict]:
        """Get the absolute minimum tool set for simple queries."""
        minimal = ["obter_data_hora", "calcular", "resumir_texto"]
        return [self._get_tool_schema(n) for n in minimal if self._get_tool_schema(n)]

    # ─── Internal Methods ───────────────────────────────────

    def _classify_task(self, task: str, task_type: str = None) -> List[str]:
        """Classify a task and return relevant categories."""
        categories = set()
        
        # Use pre-classified task type if available
        if task_type and task_type in TASK_TO_CATEGORIES:
            for cat in TASK_TO_CATEGORIES[task_type]:
                categories.add(cat)
        
        # Keyword matching
        task_lower = task.lower()
        words = set(re.findall(r'\w+', task_lower))
        
        for keyword, cats in KEYWORD_TO_CATEGORY.items():
            if keyword in task_lower or keyword in words:
                for cat in cats:
                    categories.add(cat)
        
        # If no categories matched, use general (minimal)
        if not categories:
            categories.add(ToolCategory.UTILITY.value)
        
        return list(categories)

    def _score_tool_relevance(self, tool_name: str, task: str, category: str) -> float:
        """Score how relevant a tool is for the given task."""
        score = 0.5  # Base score for being in a relevant category
        
        task_lower = task.lower()
        name_words = set(tool_name.lower().split("_"))
        task_words = set(re.findall(r'\w+', task_lower))
        
        # Direct name match
        if tool_name.lower() in task_lower:
            score += 0.5
        
        # Word overlap
        overlap = name_words & task_words
        score += len(overlap) * 0.15
        
        # Boost core tools
        if tool_name in ("run_python", "pesquisar_web", "ler_arquivo", "escrever_arquivo"):
            score += 0.1
        
        return min(1.0, score)

    def _get_tool_schema(self, name: str) -> Optional[Dict]:
        """Get tool schema by name from the tools registry."""
        # Lazy import to avoid circular dependency
        try:
            from tools.tools import TOOLS
            tool = TOOLS.get(name)
            if tool:
                return tool.get("schema", {})
        except ImportError:
            logger.debug("except ImportError (optional dep missing)")
        return None

    def _get_all_schemas(self) -> Dict[str, Dict]:
        """Get all tool schemas."""
        try:
            from tools.tools import TOOLS
            return {name: tool.get("schema", {}) for name, tool in TOOLS.items()}
        except ImportError:
            return {}

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


# Singleton
tool_discovery = ToolDiscovery()