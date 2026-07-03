"""
╔══════════════════════════════════════════════════════════════╗
║      ENHANCED SEARCH ENGINE - Multi-Backend Web Search      ║
╚══════════════════════════════════════════════════════════════╝

Sistema de busca inspirado em:
- ChatGPT Web Browsing (navegação + sumarização)
- Gemini Google Search Integration (resultados em tempo real)
- Perplexity Search (respostas com fontes)

Recursos:
- Múltiplos backends: Google CSE, Bing, DuckDuckGo, Wikipedia, Brave, Serper
- Auto-fallback entre backends
- Sumarização com LLM (estilo Perplexity)
- Cache de resultados em arquivo
- Extração de conteúdo de URLs
- Busca em lote paralela
- Integração com pipeline RAG
- Busca de notícias e imagens
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import re
import hashlib
import threading
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote_plus, urlparse
from enum import Enum

from core import config


# ─── Enums ────────────────────────────────────────────────────

class SearchBackend(str, Enum):
    """Backends de busca disponíveis."""
    DUCKDUCKGO = "duckduckgo"
    GOOGLE = "google"
    BING = "bing"
    BRAVE = "brave"
    SERPER = "serper"
    WIKIPEDIA = "wikipedia"


class SearchType(str, Enum):
    """Tipos de busca."""
    WEB = "web"
    NEWS = "news"
    IMAGE = "image"
    VIDEO = "video"


# ─── Dataclasses ──────────────────────────────────────────────

@dataclass
class SearchResult:
    """Resultado de uma busca na web."""
    title: str = ""
    url: str = ""
    snippet: str = ""
    content: str = ""
    source: str = ""
    backend: str = ""
    score: float = 1.0
    position: int = 0
    published: str = ""
    thumbnail: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SearchResponse:
    """Resposta completa de uma operação de busca."""
    query: str = ""
    results: List[SearchResult] = field(default_factory=list)
    answer: str = ""
    sources: List[Dict[str, str]] = field(default_factory=list)
    total_results: int = 0
    backend_used: str = ""
    fallbacks_tried: List[str] = field(default_factory=list)
    time_ms: float = 0.0
    cached: bool = False
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "results_count": len(self.results),
            "has_answer": bool(self.answer),
            "sources_count": len(self.sources),
            "total_results": self.total_results,
            "backend_used": self.backend_used,
            "fallbacks_tried": self.fallbacks_tried,
            "time_ms": round(self.time_ms, 1),
            "cached": self.cached,
            "error": self.error,
        }


# ─── Backend Configurations ──────────────────────────────────

class BackendConfigs:
    """Configurações de API para cada backend de busca."""

    GOOGLE_API_KEY = os.environ.get("GOOGLE_CSE_API_KEY", "")
    GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID", "")
    BING_API_KEY = os.environ.get("BING_API_KEY", "")
    BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")
    SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")

    BACKEND_PRIORITY = [
        SearchBackend.GOOGLE,
        SearchBackend.BRAVE,
        SearchBackend.SERPER,
        SearchBackend.BING,
        SearchBackend.DUCKDUCKGO,
        SearchBackend.WIKIPEDIA,
    ]

    @classmethod
    def is_configured(cls, backend: SearchBackend) -> bool:
        """Verifica se um backend tem credenciais configuradas."""
        checks = {
            SearchBackend.GOOGLE: bool(cls.GOOGLE_API_KEY and cls.GOOGLE_CSE_ID),
            SearchBackend.BING: bool(cls.BING_API_KEY),
            SearchBackend.BRAVE: bool(cls.BRAVE_API_KEY),
            SearchBackend.SERPER: bool(cls.SERPER_API_KEY),
            SearchBackend.DUCKDUCKGO: True,
            SearchBackend.WIKIPEDIA: True,
        }
        return checks.get(backend, False)

    @classmethod
    def get_available_backends(cls) -> List[SearchBackend]:
        """Retorna backends disponíveis em ordem de prioridade."""
        return [b for b in cls.BACKEND_PRIORITY if cls.is_configured(b)]


# ─── Enhanced Search Engine ──────────────────────────────────

class EnhancedSearchEngine:
    """
    Motor de busca aprimorado com múltiplos backends, cache,
    sumarização e extração de conteúdo.

    Inspirado no funcionamento de:
    - Perplexity: search + summarize with sources
    - ChatGPT Web Browsing: fetch + extract + answer
    - Gemini: real-time Google results
    """

    def __init__(self) -> None:
        self.instance_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        self._lock = threading.Lock()
        self._llm = None
        self._rag = None

        self.cache_dir = os.path.join(config.DATA_DIR, "enhanced_search")
        self.search_cache_dir = os.path.join(self.cache_dir, "searches")
        self.page_cache_dir = os.path.join(self.cache_dir, "pages")
        os.makedirs(self.search_cache_dir, exist_ok=True)
        os.makedirs(self.page_cache_dir, exist_ok=True)

        self.cache_ttl_search = 86400
        self.cache_ttl_page = 3600
        self.default_max_results = 5
        self.summary_max_chars = 2000
        self.extract_max_chars = 8000
        self.request_timeout = 15
        self.user_agent = "MythosAI/3.0 (Enhanced Search; compatible)"
        self.max_workers = 4

        self.search_history: List[Dict] = []

        # Stats
        self.stats = {
            "total_searches": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "fallbacks_used": 0,
            "pages_fetched": 0,
            "errors": 0,
        }

    # ─── Lazy Dependencies ─────────────────────────────────

    def _get_llm(self):
        """Lazy-load LLM for summarization."""
        if self._llm is None:
            try:
                from core.llm_intelligence import llm
                self._llm = llm
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._llm

    def _get_rag(self):
        """Lazy-load RAG pipeline for integration."""
        if self._rag is None:
            try:
                from core.rag_pipeline import rag_pipeline
                self._rag = rag_pipeline
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._rag

    # ─── Cache ─────────────────────────────────────────────

    def _cache_key(self, prefix: str, text: str) -> str:
        return hashlib.md5(f"{prefix}:{text.lower().strip()}".encode()).hexdigest()

    def _get_cached(self, cache_dir: str, key: str, max_age: int) -> Optional[dict]:
        cache_file = os.path.join(cache_dir, f"{key}.json")
        if not os.path.exists(cache_file):
            return None
        try:
            mtime = os.path.getmtime(cache_file)
            if time.time() - mtime > max_age:
                return None
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _set_cache(self, cache_dir: str, key: str, data: dict):
        cache_file = os.path.join(cache_dir, f"{key}.json")
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Search Backends ───────────────────────────────────

    def _search_duckduckgo(self, query: str, max_results: int,
                           search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via DuckDuckGo (sem API key necessária)."""
        import urllib.request
        import urllib.parse

        results = []

        if search_type == SearchType.WEB:
            ddg_url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
        elif search_type == SearchType.NEWS:
            ddg_url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1&t=news"
        else:
            ddg_url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"

        req = urllib.request.Request(ddg_url)
        req.add_header("User-Agent", self.user_agent)
        response = urllib.request.urlopen(req, timeout=self.request_timeout)
        data = json.loads(response.read().decode("utf-8"))

        # Abstract result
        if data.get("Abstract"):
            results.append(SearchResult(
                title=data.get("Heading", query),
                snippet=data["Abstract"],
                url=data.get("AbstractURL", ""),
                source=data.get("AbstractSource", ""),
                backend="duckduckgo",
                position=1,
            ))

        # Related topics
        for i, topic in enumerate(data.get("RelatedTopics", [])[:max_results]):
            if isinstance(topic, dict) and "Text" in topic:
                results.append(SearchResult(
                    title=topic.get("Text", "")[:150],
                    snippet=topic.get("Text", ""),
                    url=topic.get("FirstURL", ""),
                    backend="duckduckgo",
                    position=len(results) + 1,
                ))

        return results[:max_results]

    def _search_google(self, query: str, max_results: int,
                       search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via Google Custom Search API."""
        import urllib.request
        import urllib.parse

        params = {
            "key": BackendConfigs.GOOGLE_API_KEY,
            "cx": BackendConfigs.GOOGLE_CSE_ID,
            "q": query,
            "num": min(max_results, 10),
        }
        if search_type == SearchType.NEWS:
            params["tbm"] = "nws"
        elif search_type == SearchType.IMAGE:
            params["searchType"] = "image"

        url = f"https://www.googleapis.com/customsearch/v1?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url)
        req.add_header("User-Agent", self.user_agent)
        response = urllib.request.urlopen(req, timeout=self.request_timeout)
        data = json.loads(response.read().decode("utf-8"))

        results = []
        for i, item in enumerate(data.get("items", [])[:max_results]):
            result = SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                source="google",
                backend="google",
                position=i + 1,
                metadata={"displayLink": item.get("displayLink", "")},
            )
            if search_type == SearchType.IMAGE:
                result.thumbnail = item.get("image", {}).get("thumbnailLink", "")
                result.metadata["imageWidth"] = item.get("image", {}).get("width")
                result.metadata["imageHeight"] = item.get("image", {}).get("height")
            results.append(result)

        return results

    def _search_bing(self, query: str, max_results: int,
                     search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via Bing Search API."""
        import urllib.request
        import urllib.parse

        headers = {
            "Ocp-Apim-Subscription-Key": BackendConfigs.BING_API_KEY,
            "User-Agent": self.user_agent,
        }

        search_url = "https://api.bing.microsoft.com/v7.0/search"
        if search_type == SearchType.NEWS:
            search_url = "https://api.bing.microsoft.com/v7.0/news/search"
        elif search_type == SearchType.IMAGE:
            search_url = "https://api.bing.microsoft.com/v7.0/images/search"

        params = {"q": query, "count": min(max_results, 50), "mkt": "pt-BR"}
        url = f"{search_url}?{urllib.parse.urlencode(params)}"

        req = urllib.request.Request(url, headers=headers)
        response = urllib.request.urlopen(req, timeout=self.request_timeout)
        data = json.loads(response.read().decode("utf-8"))

        results = []
        items = data.get("webPages", {}).get("value", []) if search_type == SearchType.WEB else \
                data.get("value", [])

        for i, item in enumerate(items[:max_results]):
            result = SearchResult(
                title=item.get("name", ""),
                url=item.get("url", ""),
                snippet=item.get("snippet", ""),
                source="bing",
                backend="bing",
                position=i + 1,
            )
            if search_type == SearchType.NEWS:
                result.published = item.get("datePublished", "")
                result.metadata["provider"] = item.get("provider", [{}])[0].get("name", "") if item.get("provider") else ""
            elif search_type == SearchType.IMAGE:
                result.thumbnail = item.get("thumbnailUrl", "")
            results.append(result)

        return results

    def _search_brave(self, query: str, max_results: int,
                      search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via Brave Search API."""
        import urllib.request
        import urllib.parse

        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": BackendConfigs.BRAVE_API_KEY,
        }

        brave_url = "https://api.search.brave.com/res/v1/web/search"
        if search_type == SearchType.NEWS:
            brave_url = "https://api.search.brave.com/res/v1/news/search"
        elif search_type == SearchType.IMAGE:
            brave_url = "https://api.search.brave.com/res/v1/images/search"

        params = {"q": query, "count": min(max_results, 20)}
        if search_type == SearchType.NEWS:
            params["freshness"] = "pd"

        url = f"{brave_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=headers)
        response = urllib.request.urlopen(req, timeout=self.request_timeout)
        data = json.loads(response.read().decode("utf-8"))

        results = []
        items = []

        if search_type == SearchType.WEB:
            items = data.get("web", {}).get("results", [])
        elif search_type == SearchType.NEWS:
            items = data.get("results", [])
        elif search_type == SearchType.IMAGE:
            items = data.get("results", [])

        for i, item in enumerate(items[:max_results]):
            result = SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("description", ""),
                source="brave",
                backend="brave",
                position=i + 1,
            )
            if search_type == SearchType.IMAGE:
                result.thumbnail = item.get("thumbnail", {}).get("src", "")
            elif search_type == SearchType.NEWS:
                result.published = item.get("age", "")
                result.metadata["source"] = item.get("meta_url", {}).get("hostname", "")
            results.append(result)

        return results

    def _search_serper(self, query: str, max_results: int,
                       search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via Serper API (Google-style results, no OAuth)."""
        import urllib.request
        import json as json_module

        headers = {
            "X-API-KEY": BackendConfigs.SERPER_API_KEY,
            "Content-Type": "application/json",
        }

        serper_type = "search"
        if search_type == SearchType.NEWS:
            serper_type = "news"
        elif search_type == SearchType.IMAGE:
            serper_type = "images"

        url = f"https://google.serper.dev/{serper_type}"
        payload = json_module.dumps({"q": query, "num": min(max_results, 20)}).encode()

        req = urllib.request.Request(url, data=payload, headers=headers)
        response = urllib.request.urlopen(req, timeout=self.request_timeout)
        data = json_module.loads(response.read().decode("utf-8"))

        results = []
        items = []

        if search_type == SearchType.WEB:
            items = data.get("organic", [])
        elif search_type == SearchType.NEWS:
            items = data.get("news", [])
        elif search_type == SearchType.IMAGE:
            items = data.get("images", [])

        for i, item in enumerate(items[:max_results]):
            result = SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                source="serper",
                backend="serper",
                position=i + 1,
            )
            if search_type == SearchType.IMAGE:
                result.thumbnail = item.get("imageUrl", "")
                result.metadata["source"] = item.get("source", "")
            elif search_type == SearchType.NEWS:
                result.published = item.get("date", "")
                result.metadata["source"] = item.get("source", "")
            results.append(result)

        return results

    def _search_wikipedia(self, query: str, max_results: int = 3,
                          search_type: SearchType = SearchType.WEB) -> List[SearchResult]:
        """Busca via Wikipedia REST API."""
        import urllib.request
        import urllib.parse

        results = []

        try:
            url = f"https://pt.wikipedia.org/api/rest_v1/page/summary/{quote_plus(query)}"
            req = urllib.request.Request(url)
            req.add_header("User-Agent", self.user_agent)
            response = urllib.request.urlopen(req, timeout=self.request_timeout)
            data = json.loads(response.read().decode("utf-8"))

            if data.get("extract"):
                results.append(SearchResult(
                    title=data.get("title", query),
                    snippet=data.get("extract", "")[:500],
                    url=data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                    content=data.get("extract", ""),
                    source="wikipedia",
                    backend="wikipedia",
                    position=1,
                    thumbnail=data.get("thumbnail", {}).get("source", ""),
                ))
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # Try search if direct page not found
        if not results:
            try:
                search_url = f"https://pt.wikipedia.org/w/api.php?action=query&list=search&srsearch={quote_plus(query)}&format=json&srlimit={max_results}"
                req = urllib.request.Request(search_url)
                req.add_header("User-Agent", self.user_agent)
                response = urllib.request.urlopen(req, timeout=self.request_timeout)
                data = json.loads(response.read().decode("utf-8"))

                for i, item in enumerate(data.get("query", {}).get("search", [])[:max_results]):
                    page_title = quote_plus(item.get("title", ""))
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        snippet=item.get("snippet", "").replace("<span class=\"searchmatch\">", "").replace("</span>", ""),
                        url=f"https://pt.wikipedia.org/wiki/{page_title}",
                        source="wikipedia",
                        backend="wikipedia",
                        position=i + 1,
                    ))
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return results[:max_results]

    # ─── Backend Dispatcher ────────────────────────────────

    def _dispatch_search(self, backend: SearchBackend, query: str,
                         max_results: int, search_type: SearchType) -> List[SearchResult]:
        """Dispatch para o backend apropriado."""
        dispatcher = {
            SearchBackend.DUCKDUCKGO: self._search_duckduckgo,
            SearchBackend.GOOGLE: self._search_google,
            SearchBackend.BING: self._search_bing,
            SearchBackend.BRAVE: self._search_brave,
            SearchBackend.SERPER: self._search_serper,
            SearchBackend.WIKIPEDIA: self._search_wikipedia,
        }
        method = dispatcher.get(backend)
        if not method:
            return []
        return method(query, max_results, search_type)

    # ─── Public API ────────────────────────────────────────

    def search(self, query: str, backend: Optional[SearchBackend] = None,
               max_results: int = None, search_type: SearchType = SearchType.WEB,
               summarize: bool = False) -> SearchResponse:
        """
        Busca na web com fallback automático entre backends.

        Args:
            query: Consulta de busca
            backend: Backend específico (auto-detect se None)
            max_results: Máximo de resultados
            search_type: Tipo de busca (web, news, image)
            summarize: Se deve sumarizar resultados com LLM

        Returns:
            SearchResponse com resultados e metadados
        """
        start = time.time()
        max_results = max_results or self.default_max_results
        response = SearchResponse(query=query)

        # Check cache first
        cache_key = self._cache_key(f"{search_type.value}:{backend.value if backend else 'auto'}", query)
        cached = self._get_cached(self.search_cache_dir, cache_key, self.cache_ttl_search)
        if cached:
            response.results = [SearchResult(**r) for r in cached.get("results", [])]
            response.answer = cached.get("answer", "")
            response.sources = cached.get("sources", [])
            response.total_results = len(response.results)
            response.backend_used = cached.get("backend_used", "")
            response.cached = True
            response.time_ms = (time.time() - start) * 1000
            self.stats["cache_hits"] += 1
            return response

        self.stats["cache_misses"] += 1

        # Determine which backends to try
        if backend and BackendConfigs.is_configured(backend):
            backends_to_try = [backend]
        else:
            backends_to_try = BackendConfigs.get_available_backends()
            if not backends_to_try:
                backends_to_try = [SearchBackend.DUCKDUCKGO]

        # Try backends in order until one succeeds
        all_results = []
        used_backend = None
        fallbacks = []

        for try_backend in backends_to_try:
            try:
                results = self._dispatch_search(try_backend, query, max_results, search_type)
                if results:
                    all_results = results
                    used_backend = try_backend
                    break
                fallbacks.append(try_backend.value)
            except Exception as e:
                fallbacks.append(f"{try_backend.value}(error: {str(e)[:50]})")
                continue

        if not all_results:
            response.error = "Nenhum backend retornou resultados"
            response.time_ms = (time.time() - start) * 1000
            self.stats["errors"] += 1
            return response

        if len(fallbacks) > 0:
            self.stats["fallbacks_used"] += 1

        response.results = all_results
        response.total_results = len(all_results)
        response.backend_used = used_backend.value if used_backend else ""
        response.fallbacks_tried = fallbacks

        # Summarize if requested
        if summarize:
            try:
                response.answer, response.sources = self._summarize_results(query, all_results)
            except Exception as e:
                response.answer = f"Erro na sumarização: {str(e)}"

        response.time_ms = (time.time() - start) * 1000

        # Cache the response
        self._set_cache(self.search_cache_dir, cache_key, {
            "results": [r.to_dict() for r in all_results],
            "answer": response.answer,
            "sources": response.sources,
            "backend_used": response.backend_used,
            "timestamp": time.time(),
        })

        # Record history
        self.stats["total_searches"] += 1
        self.search_history.append({
            "query": query,
            "backend": response.backend_used,
            "results": len(all_results),
            "time_ms": response.time_ms,
            "cached": False,
            "timestamp": time.time(),
        })

        return response

    def search_with_summary(self, query: str, max_results: int = None) -> Tuple[str, List[Dict[str, str]]]:
        """
        Busca e retorna resposta sumarizada com fontes (estilo Perplexity).

        Returns:
            Tuple de (answer_text, list_of_sources)
            Cada source: {"title": str, "url": str, "snippet": str}
        """
        response = self.search(query, max_results=max_results, summarize=True)
        return response.answer, response.sources

    def _summarize_results(self, query: str, results: List[SearchResult]) -> Tuple[str, List[Dict[str, str]]]:
        """Sumariza resultados usando LLM (estilo Perplexity)."""
        llm = self._get_llm()

        sources = [
            {"title": r.title, "url": r.url, "snippet": r.snippet[:300]}
            for r in results[:5] if r.url
        ]

        if not llm:
            # Fallback: extract best snippet as answer
            best = results[0] if results else None
            if best:
                answer = best.snippet or best.content[:500]
            else:
                answer = "Nenhum resultado encontrado."
            return answer, sources

        # Build context from results
        context = "\n\n".join(
            f"Fonte {i+1}: {r.title}\nURL: {r.url}\nConteúdo: {(r.content or r.snippet)[:600]}"
            for i, r in enumerate(results[:5])
        )

        prompt = (
            f"Com base nos resultados de busca abaixo, responda à pergunta do usuário "
            f"de forma direta e informativa em português brasileiro. "
            f"Cite as fontes numeradas quando relevante.\n\n"
            f"Pergunta: {query}\n\n"
            f"Resultados:\n{context}\n\n"
            f"Resposta:"
        )

        try:
            answer = llm.generate(prompt, max_tokens=500)
            answer = answer.strip()
            if not answer:
                answer = results[0].snippet[:500] if results else "Sem resposta disponível."
        except Exception:
            answer = results[0].snippet[:500] if results else "Erro ao gerar sumário."

        return answer, sources

    # ─── Page Fetching & Extraction ────────────────────────

    def fetch_and_extract(self, url: str, max_chars: int = None) -> Dict[str, Any]:
        """
        Fetch de página web com extração de conteúdo principal.

        Args:
            url: URL para buscar
            max_chars: Máximo de caracteres do conteúdo

        Returns:
            Dict com title, content, text, url, success
        """
        start = time.time()
        max_chars = max_chars or self.extract_max_chars

        cache_key = self._cache_key("page", url)
        cached = self._get_cached(self.page_cache_dir, cache_key, self.cache_ttl_page)
        if cached:
            cached["cached"] = True
            return cached

        import urllib.request

        result = {"url": url, "success": False, "title": "", "content": "", "text": "", "time_ms": 0}

        try:
            req = urllib.request.Request(url)
            req.add_header("User-Agent", self.user_agent)
            req.add_header("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
            req.add_header("Accept-Language", "pt-BR,pt;q=0.9,en;q=0.8")

            response = urllib.request.urlopen(req, timeout=self.request_timeout)
            html = response.read().decode("utf-8", errors="replace")

            # Extract title
            title_match = re.search(r'<title[^>]*>(.*?)</title>', html, re.IGNORECASE | re.DOTALL)
            result["title"] = title_match.group(1).strip() if title_match else ""

            # Extract meta description
            meta_match = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']', html, re.IGNORECASE)
            meta_desc = meta_match.group(1) if meta_match else ""

            # Strip HTML tags for clean text
            text = re.sub(r'<script[^>]*>.*?</script>', "", html, flags=re.DOTALL)
            text = re.sub(r'<style[^>]*>.*?</style>', "", text, flags=re.DOTALL)
            text = re.sub(r'<nav[^>]*>.*?</nav>', "", text, flags=re.DOTALL)
            text = re.sub(r'<footer[^>]*>.*?</footer>', "", text, flags=re.DOTALL)
            text = re.sub(r'<header[^>]*>.*?</header>', "", text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', " ", text)
            text = re.sub(r'\s+', " ", text).strip()
            text = re.sub(r'&[a-z]+;', " ", text)
            text = re.sub(r'http\S+', "", text)

            if meta_desc and len(text) < 200:
                text = f"{meta_desc}\n{text}"

            result["content"] = html[:max_chars * 2]
            result["text"] = text[:max_chars]
            result["success"] = True
            result["time_ms"] = (time.time() - start) * 1000

            self.stats["pages_fetched"] += 1
            self._set_cache(self.page_cache_dir, cache_key, result)

        except Exception as e:
            result["error"] = str(e)
            result["time_ms"] = (time.time() - start) * 1000

        return result

    # ─── Batch Search ──────────────────────────────────────

    def batch_search(self, queries: List[str], backend: Optional[SearchBackend] = None,
                     max_results: int = None, search_type: SearchType = SearchType.WEB,
                     max_workers: int = None) -> List[SearchResponse]:
        """
        Busca paralela de múltiplas queries.

        Args:
            queries: Lista de consultas
            backend: Backend específico
            max_results: Máximo de resultados por query
            search_type: Tipo de busca
            max_workers: Threads paralelas

        Returns:
            Lista de SearchResponse (mesma ordem das queries)
        """
        max_workers = max_workers or self.max_workers
        responses: List[Optional[SearchResponse]] = [None] * len(queries)

        def search_wrapper(idx: int, q: str) -> Tuple[int, SearchResponse]:
            return idx, self.search(q, backend=backend, max_results=max_results, search_type=search_type)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(search_wrapper, i, q): i for i, q in enumerate(queries)}
            for future in as_completed(futures):
                idx, resp = future.result()
                responses[idx] = resp

        return [r for r in responses if r is not None]

    # ─── News Search ───────────────────────────────────────

    def news_search(self, topic: str, max_results: int = None,
                    backend: Optional[SearchBackend] = None) -> SearchResponse:
        """
        Busca de notícias sobre um tópico.

        Args:
            topic: Tópico para buscar notícias
            max_results: Máximo de resultados
            backend: Backend específico

        Returns:
            SearchResponse com resultados de notícias
        """
        return self.search(
            query=topic,
            backend=backend,
            max_results=max_results,
            search_type=SearchType.NEWS,
        )

    # ─── Image Search ──────────────────────────────────────

    def image_search(self, query: str, max_results: int = None,
                     backend: Optional[SearchBackend] = None) -> SearchResponse:
        """
        Busca de imagens.

        Args:
            query: Termo para busca de imagens
            max_results: Máximo de resultados
            backend: Backend específico

        Returns:
            SearchResponse com resultados de imagem
        """
        return self.search(
            query=query,
            backend=backend,
            max_results=max_results,
            search_type=SearchType.IMAGE,
        )

    # ─── RAG Integration ───────────────────────────────────

    def search_to_rag(self, query: str, max_results: int = None) -> Dict[str, Any]:
        """
        Busca na web e alimenta o pipeline RAG com os resultados.

        Útil para queries que precisam de informação atualizada
        que não está na base de conhecimento local.
        """
        response = self.search(query, max_results=max_results)

        if not response.results:
            return {"success": False, "error": "Nenhum resultado de busca"}

        rag = self._get_rag()
        if not rag:
            return {"success": False, "error": "RAG pipeline não disponível"}

        added = 0
        for r in response.results[:3]:
            try:
                rag.add_to_knowledge(
                    content=f"{r.title}\n{r.snippet}\nFonte: {r.url}",
                    source="web_search",
                    metadata={
                        "backend": response.backend_used,
                        "url": r.url,
                        "query": query,
                        "timestamp": time.time(),
                    },
                )
                added += 1
            except Exception:
                continue

        return {
            "success": True,
            "added_to_knowledge": added,
            "total_results": len(response.results),
            "backend_used": response.backend_used,
        }

    # ─── Stats & Management ────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do motor de busca."""
        return {
            **self.stats,
            "cache_dir": self.cache_dir,
            "search_history_count": len(self.search_history),
            "cache_ttl_search": self.cache_ttl_search,
            "cache_ttl_page": self.cache_ttl_page,
            "available_backends": [b.value for b in BackendConfigs.get_available_backends()],
            "configured_backends": [b.value for b in SearchBackend if BackendConfigs.is_configured(b)],
        }

    def clear_cache(self, older_than_hours: int = 0):
        """Limpa cache de buscas e páginas."""
        now = time.time()
        cleared = 0
        for cache_dir in [self.search_cache_dir, self.page_cache_dir]:
            if not os.path.exists(cache_dir):
                continue
            for fname in os.listdir(cache_dir):
                fpath = os.path.join(cache_dir, fname)
                try:
                    if older_than_hours > 0:
                        age_hours = (now - os.path.getmtime(fpath)) / 3600
                        if age_hours < older_than_hours:
                            continue
                    os.remove(fpath)
                    cleared += 1
                except Exception:
                    continue
        return {"cleared": cleared}


# Singleton
search_engine = EnhancedSearchEngine()