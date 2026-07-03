"""
╔══════════════════════════════════════════════════════════════╗
║             ONLINE MANAGER - Internet Intelligence          ║
╚══════════════════════════════════════════════════════════════╝

Gerencia conexão com a internet para:
- Buscar informações via DuckDuckGo, Wikipedia, APIs
- Scraping de páginas web
- Download de dados para cache offline
- Verificar status de conexão
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
import socket
from typing import Optional
from urllib.parse import quote_plus

from core import config


def check_internet(timeout: float = 3.0) -> bool:
    """Verifica se há conexão com a internet."""
    try:
        socket.setdefaulttimeout(timeout)
        socket.create_connection(("1.1.1.1", 53))
        return True
    except (OSError, socket.timeout):
        return False


def check_url_accessible(url: str, timeout: float = 5.0) -> bool:
    """Verifica se uma URL está acessível."""
    try:
        import urllib.request
        req = urllib.request.Request(url, method='HEAD')
        req.add_header('User-Agent', 'Mozilla/5.0 (Mythos AI)')
        urllib.request.urlopen(req, timeout=timeout)
        return True
    except Exception:
        return False


class OnlineManager:
    """Gerencia operações online e cache local."""

    def __init__(self) -> None:
        self.cache_dir = os.path.join(config.DATA_DIR, "cache")
        self.web_cache_dir = os.path.join(self.cache_dir, "web")
        self.search_cache_dir = os.path.join(self.cache_dir, "search")
        os.makedirs(self.web_cache_dir, exist_ok=True)
        os.makedirs(self.search_cache_dir, exist_ok=True)
        self.is_online = False
        self._last_check = 0
        self._check_interval = 60  # seconds (was 30 - reduced network calls)

    def _get_cache_key(self, url: str) -> str:
        """Gera uma chave de cache para uma URL."""
        return hashlib.md5(url.encode()).hexdigest()

    def _get_cached(self, cache_dir: str, key: str, max_age: int = 3600) -> Optional[dict]:
        """Recupera dados do cache se ainda válidos."""
        cache_file = os.path.join(cache_dir, f"{key}.json")
        if not os.path.exists(cache_file):
            return None
        try:
            mtime = os.path.getmtime(cache_file)
            if time.time() - mtime > max_age:
                return None
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None

    def _set_cache(self, cache_dir: str, key: str, data: dict):
        """Salva dados no cache."""
        cache_file = os.path.join(cache_dir, f"{key}.json")
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def update_status(self) -> bool:
        """Atualiza o status de conexão."""
        if time.time() - self._last_check < self._check_interval:
            return self.is_online
        self.is_online = check_internet()
        self._last_check = time.time()
        return self.is_online

    def web_search(self, query: str, max_results: int = 5) -> dict:
        """Busca na web via DuckDuckGo (quando online) ou cache."""
        cache_key = self._get_cache_key(f"search:{query}")
        cached = self._get_cached(self.search_cache_dir, cache_key, max_age=86400)
        if cached:
            cached["from_cache"] = True
            return cached

        if not self.update_status():
            # Try to find any cached search
            cached = self._get_cached(self.search_cache_dir, cache_key, max_age=604800)
            if cached:
                cached["from_cache"] = True
                cached["offline"] = True
                return cached
            return {"success": False, "error": "Sem conexão com a internet", "offline": True}

        try:
            results = self._duckduckgo_search(query, max_results)
            cache_data = {"success": True, "results": results, "query": query, "timestamp": time.time()}
            self._set_cache(self.search_cache_dir, cache_key, cache_data)
            return cache_data
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _duckduckgo_search(self, query: str, max_results: int = 5) -> list:
        """Busca via DuckDuckGo API."""
        try:
            import urllib.request
            import urllib.parse

            url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0 (Mythos AI)')
            response = urllib.request.urlopen(req, timeout=10)
            data = json.loads(response.read().decode('utf-8'))

            results = []
            # Abstract
            if data.get("Abstract"):
                results.append({
                    "title": data.get("Heading", query),
                    "snippet": data["Abstract"],
                    "url": data.get("AbstractURL", ""),
                    "source": data.get("AbstractSource", "")
                })

            # Related topics
            for topic in data.get("RelatedTopics", [])[:max_results]:
                if isinstance(topic, dict) and "Text" in topic:
                    results.append({
                        "title": topic.get("Text", "")[:100],
                        "snippet": topic.get("Text", ""),
                        "url": topic.get("FirstURL", "")
                    })

            return results[:max_results]
        except Exception as e:
            return [{"title": "Erro na busca", "snippet": str(e), "url": ""}]

    def fetch_url(self, url: str, max_chars: int = 10000) -> dict:
        """Busca o conteúdo de uma URL."""
        cache_key = self._get_cache_key(url)
        cached = self._get_cached(self.web_cache_dir, cache_key, max_age=3600)
        if cached:
            cached["from_cache"] = True
            return cached

        if not self.update_status():
            cached = self._get_cached(self.web_cache_dir, cache_key, max_age=604800)
            if cached:
                cached["from_cache"] = True
                cached["offline"] = True
                return cached
            return {"success": False, "error": "Sem conexão", "offline": True}

        try:
            import urllib.request
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0 (Mythos AI)')
            response = urllib.request.urlopen(req, timeout=15)
            content = response.read().decode('utf-8', errors='replace')

            # Simple HTML stripping
            import re
            text = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()

            result = {
                "success": True,
                "content": text[:max_chars],
                "url": url,
                "length": len(text),
                "timestamp": time.time()
            }
            self._set_cache(self.web_cache_dir, cache_key, result)
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "url": url}

    def fetch_wikipedia(self, topic: str) -> dict:
        """Busca artigo da Wikipedia em português."""
        cache_key = self._get_cache_key(f"wiki:{topic}")
        cached = self._get_cached(self.web_cache_dir, cache_key, max_age=86400)
        if cached:
            cached["from_cache"] = True
            return cached

        if not self.update_status():
            cached = self._get_cached(self.web_cache_dir, cache_key, max_age=604800)
            if cached:
                cached["from_cache"] = True
                cached["offline"] = True
                return cached
            return {"success": False, "error": "Sem conexão", "offline": True}

        try:
            import urllib.request
            url = f"https://pt.wikipedia.org/api/rest_v1/page/summary/{quote_plus(topic)}"
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'MythosAI/1.0')
            response = urllib.request.urlopen(req, timeout=10)
            data = json.loads(response.read().decode('utf-8'))

            result = {
                "success": True,
                "title": data.get("title", topic),
                "summary": data.get("extract", ""),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                "thumbnail": data.get("thumbnail", {}).get("source", ""),
                "timestamp": time.time()
            }
            self._set_cache(self.web_cache_dir, cache_key, result)
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "topic": topic}

    def batch_prefetch(self, topics: list) -> dict:
        """Faz prefetch de múltiplos tópicos para uso offline."""
        results = {"success": True, "fetched": 0, "cached": 0, "errors": 0}
        for topic in topics[:10]:
            try:
                r = self.fetch_wikipedia(topic)
                if r.get("success"):
                    if r.get("from_cache"):
                        results["cached"] += 1
                    else:
                        results["fetched"] += 1
                else:
                    results["errors"] += 1
            except Exception:
                results["errors"] += 1
        return results

    def get_cache_stats(self) -> dict:
        """Retorna estatísticas do cache."""
        web_files = len([f for f in os.listdir(self.web_cache_dir) if f.endswith('.json')]) if os.path.exists(self.web_cache_dir) else 0
        search_files = len([f for f in os.listdir(self.search_cache_dir) if f.endswith('.json')]) if os.path.exists(self.search_cache_dir) else 0
        return {
            "is_online": self.is_online,
            "web_cache_count": web_files,
            "search_cache_count": search_files,
            "total_cached": web_files + search_files
        }


# Singleton
online = OnlineManager()