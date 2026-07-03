"""
╔══════════════════════════════════════════════════════════════╗
║          BROWSER AGENT - Web Automation with Playwright       ║
╚══════════════════════════════════════════════════════════════╝

Browser automation agent para:
- Navegação web autônoma
- Extração de conteúdo
- Captura de screenshots
- Preenchimento de formulários
- Download de páginas
- Análise visual de sites

Compatível com o padrão MCP para integração com outros agentes.
"""

import json
import os
import time
import threading
import logging
import base64
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("browser_agent")


@dataclass
class BrowserTask:
    url: str
    action: str = "navigate"
    selector: str = ""
    value: str = ""
    wait_ms: int = 0
    screenshot: bool = False
    extract_text: bool = True
    timeout: int = 30


@dataclass
class BrowserResult:
    success: bool
    url: str = ""
    title: str = ""
    text: str = ""
    screenshot_path: str = ""
    error: str = ""
    metadata: Dict = field(default_factory=dict)


class BrowserAgent:
    """Agente de automação web com Playwright."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._available = False
        self._stats = {
            "pages_visited": 0,
            "screenshots_taken": 0,
            "elements_clicked": 0,
            "forms_filled": 0,
            "errors": 0,
        }
        self._init_playwright()

    def _init_playwright(self):
        try:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(
                headless=True,
                args=['--no-sandbox', '--disable-dev-shm-usage']
            )
            self._context = self._browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            )
            self._page = self._context.new_page()
            self._available = True
            logger.info("[BrowserAgent] Playwright initialized successfully")
        except ImportError:
            logger.warning("[BrowserAgent] Playwright not installed. Run: pip install playwright && playwright install chromium")
            self._available = False
        except Exception as e:
            logger.warning(f"[BrowserAgent] Failed to init Playwright: {e}")
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def navigate(self, url: str, wait_ms: int = 0) -> BrowserResult:
        if not self._available:
            return BrowserResult(success=False, error="Playwright not available")
        try:
            self._page.goto(url, timeout=30000, wait_until="domcontentloaded")
            if wait_ms > 0:
                self._page.wait_for_timeout(wait_ms)
            title = self._page.title()
            with self._lock:
                self._stats["pages_visited"] += 1
            return BrowserResult(success=True, url=url, title=title)
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return BrowserResult(success=False, url=url, error=str(e))

    def extract_text(self, url: str = None) -> BrowserResult:
        if not self._available:
            return BrowserResult(success=False, error="Playwright not available")
        try:
            if url:
                self.navigate(url)
            title = self._page.title()
            text = self._page.inner_text("body")
            text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            if len(text) > 10000:
                text = text[:10000] + "\n... [truncado]"
            with self._lock:
                self._stats["pages_visited"] += 1
            return BrowserResult(success=True, url=self._page.url, title=title, text=text)
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return BrowserResult(success=False, error=str(e))

    def screenshot(self, url: str = None, save_path: str = None) -> BrowserResult:
        if not self._available:
            return BrowserResult(success=False, error="Playwright not available")
        try:
            if url:
                self.navigate(url)
            if not save_path:
                from core import config
                os.makedirs(os.path.join(config.DATA_DIR, "screenshots"), exist_ok=True)
                save_path = os.path.join(config.DATA_DIR, "screenshots", f"shot_{int(time.time())}.png")
            self._page.screenshot(path=save_path, full_page=False)
            with self._lock:
                self._stats["screenshots_taken"] += 1
            return BrowserResult(success=True, url=self._page.url, screenshot_path=save_path)
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return BrowserResult(success=False, error=str(e))

    def click(self, selector: str) -> BrowserResult:
        if not self._available:
            return BrowserResult(success=False, error="Playwright not available")
        try:
            self._page.click(selector, timeout=10000)
            with self._lock:
                self._stats["elements_clicked"] += 1
            return BrowserResult(success=True, url=self._page.url)
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return BrowserResult(success=False, error=str(e))

    def fill_form(self, selector: str, value: str) -> BrowserResult:
        if not self._available:
            return BrowserResult(success=False, error="Playwright not available")
        try:
            self._page.fill(selector, value, timeout=10000)
            with self._lock:
                self._stats["forms_filled"] += 1
            return BrowserResult(success=True, url=self._page.url)
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return BrowserResult(success=False, error=str(e))

    def search_and_extract(self, query: str) -> BrowserResult:
        try:
            url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
            result = self.navigate(url, wait_ms=2000)
            if not result.success:
                return result
            text = self.extract_text()
            return BrowserResult(
                success=True, url=url, title=f"Search: {query}",
                text=text.text[:5000]
            )
        except Exception as e:
            return BrowserResult(success=False, error=str(e))

    def get_page_info(self) -> Dict:
        if not self._available or not self._page:
            return {"available": False}
        return {
            "available": True,
            "url": self._page.url,
            "title": self._page.title(),
            "stats": dict(self._stats),
        }

    def close(self):
        try:
            if self._browser:
                self._browser.close()
            if self._playwright:
                self._playwright.stop()
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        self._available = False


browser_agent = BrowserAgent()