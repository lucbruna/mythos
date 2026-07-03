import os
import json
import time
import hashlib
import re
import html as html_mod
from typing import Optional, List, Dict

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool

import logging
logger = logging.getLogger(__name__)

# ─── HTTP Client: httpx with connection pooling ────────────────
_httpx_available = False
try:
    import httpx
    _httpx_available = True
    # Reusable connection pool (faster than urllib)
    _http_client = httpx.Client(
        timeout=30.0,
        limits=httpx.Limits(max_keepalive_connections=10, max_connections=50),
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        },
    )
except ImportError:
    _httpx_available = False
    import urllib.request
    import urllib.parse
    import urllib.error


class WebScraperAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="WebScraper",
            role="Pesquisador Web",
            description="Busca e extrai informações da internet em tempo real, pesquisa em múltiplas fontes"
        )
        self.capabilities = [
            "web_search", "scrape", "extract_content", "fetch_url",
            "research", "data_mining", "news", "api_consume"
        ]
        self.cache_dir = os.path.join(config.DATA_DIR, "web_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_ttl = 3600

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "research")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type in ("research", "web_search"):
            return self._web_search(description, params)
        elif task_type == "scrape":
            return self._scrape_url(description, params)
        elif task_type == "fetch_url":
            return self._fetch_url(description, params)
        elif task_type == "extract_content":
            return self._extract_content(description, params)
        else:
            return self._web_search(description, params)

    def _web_search(self, description: str, params: dict) -> dict:
        query = params.get("query", description)
        sources = params.get("sources", ["duckduckgo", "wikipedia"])
        max_results = params.get("max_results", 8)

        results = []

        for source in sources:
            if source == "duckduckgo":
                try:
                    ddg_results = self._search_duckduckgo(query, max_results)
                    results.extend(ddg_results)
                except Exception as e:
                    logger.warning("except Exception as e suppressed", exc_info=True)

            if source == "wikipedia":
                try:
                    wiki_results = self._search_wikipedia(query)
                    results.extend(wiki_results)
                except Exception as e:
                    logger.warning("except Exception as e suppressed", exc_info=True)

        if not results:
            try:
                fallback = self._fallback_search(query)
                results.extend(fallback)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return {
            "success": len(results) > 0,
            "query": query,
            "results_count": len(results),
            "results": results[:max_results],
            "sources_used": sources
        }

    def _search_duckduckgo(self, query: str, max_results: int = 8) -> list:
        """Search DuckDuckGo using httpx (connection pooling, faster)."""
        results = []
        import urllib.parse
        encoded = urllib.parse.quote(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"

        try:
            if _httpx_available:
                response = _http_client.get(url)
                response.raise_for_status()
                html = response.text
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    html = resp.read().decode("utf-8", errors="replace")

            result_pattern = re.compile(
                r'class="result__title">.*?<a[^>]*href="(.*?)".*?>(.*?)</a>.*?'
                r'class="result__snippet">(.*?)</(?:a|div)',
                re.DOTALL
            )
            for match in result_pattern.finditer(html):
                link = match.group(1)
                title = re.sub(r'<[^>]+>', '', match.group(2)).strip()
                snippet = re.sub(r'<[^>]+>', '', match.group(3)).strip()
                title = html_mod.unescape(title)
                snippet = html_mod.unescape(snippet)

                if title and len(title) > 5:
                    results.append({
                        "title": title[:200],
                        "url": link,
                        "snippet": snippet[:300],
                        "source": "duckduckgo"
                    })
                    if len(results) >= max_results:
                        break

        except Exception as e:
            logger.warning(f"DuckDuckGo search failed: {e}")

        return results

    def _search_wikipedia(self, query: str) -> list:
        """Search Wikipedia using httpx."""
        results = []
        import urllib.parse
        encoded = urllib.parse.quote(query)
        api_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&format=json&srlimit=5"

        try:
            if _httpx_available:
                response = _http_client.get(api_url)
                response.raise_for_status()
                data = response.json()
            else:
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "")
                snippet = re.sub(r'<[^>]+>', '', item.get("snippet", ""))
                snippet = html_mod.unescape(snippet)
                page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                results.append({
                    "title": title[:200],
                    "url": page_url,
                    "snippet": snippet[:300],
                    "source": "wikipedia"
                })
        except Exception as e:
            logger.warning(f"Wikipedia search failed: {e}")

        return results

    def _fallback_search(self, query: str) -> list:
        """Fallback search using httpx."""
        results = []
        import urllib.parse
        encoded = urllib.parse.quote(query)
        search_urls = [
            f"https://www.google.com/search?q={encoded}",
            f"https://search.yahoo.com/search?p={encoded}",
        ]

        for url in search_urls:
            try:
                if _httpx_available:
                    response = _http_client.get(url)
                    html = response.text
                else:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        html = resp.read().decode("utf-8", errors="replace")

                snippets = re.findall(r'<span[^>]*>(.*?)</span>', html)[:5]
                for s in snippets:
                    clean = re.sub(r'<[^>]+>', '', s).strip()
                    if len(clean) > 20:
                        results.append({
                            "title": clean[:100],
                            "url": url,
                            "snippet": clean[:300],
                            "source": "google_fallback"
                        })
            except Exception as e:
                logger.warning(f"Fallback search failed for {url}: {e}")
                continue

        return results

    def _scrape_url(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        if not url:
            return {"success": False, "error": "URL não fornecida"}

        return self._fetch_url_content(url)

    def _fetch_url(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        if not url:
            return {"success": False, "error": "URL não fornecida"}

        return self._fetch_url_content(url)

    def _fetch_url_content(self, url: str) -> dict:
        """Fetch URL content using httpx with connection pooling. Falls back to urllib."""
        cache_key = hashlib.md5(url.encode()).hexdigest()
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")

        # Check cache
        if os.path.exists(cache_path):
            cache_age = time.time() - os.path.getmtime(cache_path)
            if cache_age < self.cache_ttl:
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

        try:
            if _httpx_available:
                response = _http_client.get(url, follow_redirects=True)
                response.raise_for_status()
                content = response.text
                content_type = response.headers.get("content-type", "")
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    content = resp.read().decode("utf-8", errors="replace")
                    content_type = resp.headers.get("Content-Type", "")

            # Clean HTML
            text_content = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL)
            text_content = re.sub(r'<style[^>]*>.*?</style>', '', text_content, flags=re.DOTALL)
            text_content = re.sub(r'<[^>]+>', ' ', text_content)
            text_content = re.sub(r'\s+', ' ', text_content).strip()
            text_content = html_mod.unescape(text_content)[:5000]

            title_match = re.search(r'<title>(.*?)</title>', content, re.IGNORECASE)
            title = html_mod.unescape(title_match.group(1)) if title_match else url

            result = {
                "success": True,
                "url": url,
                "title": title[:200],
                "content": text_content,
                "content_type": content_type,
                "content_length": len(text_content),
                "fetched_at": time.time()
            }

            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

            return result

        except Exception as e:
            logger.warning(f"Failed to fetch {url}: {e}")
            return {"success": False, "error": f"Erro ao acessar {url}: {str(e)}"}

    def _extract_content(self, description: str, params: dict) -> dict:
        source = params.get("source", "")
        if not source:
            return {"success": False, "error": "Nenhuma fonte fornecida"}

        if source.startswith("http://") or source.startswith("https://"):
            return self._fetch_url_content(source)

        return self._web_search(source, params)