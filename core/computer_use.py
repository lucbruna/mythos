import json
import time
import os
import threading
import logging
import base64
import io
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

from core import config

logger = logging.getLogger("computer_use")

try:
    import pyautogui
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


@dataclass
class ScreenAnalysis:
    text_detected: str = ""
    elements: List[Dict] = field(default_factory=list)
    coordinates_of_interest: List[Dict] = field(default_factory=list)
    summary: str = ""
    raw_response: str = ""


class ComputerUseAgent:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._screenshot_dir = os.path.join(config.DATA_DIR, "screenshots")
        os.makedirs(self._screenshot_dir, exist_ok=True)
        self._stats = {
            "total_screenshots": 0,
            "total_clicks": 0,
            "total_keystrokes": 0,
            "total_llm_analyses": 0,
        }
        self._screen_size = None

    def _get_llm(self):
        try:
            from llm.llm_router import router as llm_router
            backends = llm_router.get_available_backends_report()
            for b in backends:
                if b.get("available") and b.get("key_configured"):
                    if b["backend"] in ("google", "openai", "anthropic"):
                        return llm_router, b["backend"]
            return llm_router, None
        except Exception:
            return None, None

    def screenshot(self, region: tuple = None) -> Optional[str]:
        if not HAS_PYAUTOGUI:
            return None
        try:
            w, h = pyautogui.size()
            self._screen_size = (w, h)
            if region:
                img = pyautogui.screenshot(region=region)
            else:
                img = pyautogui.screenshot()
            ts = int(time.time())
            path = os.path.join(self._screenshot_dir, f"screenshot_{ts}.png")
            img.save(path)
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            with self._lock:
                self._stats["total_screenshots"] += 1
            return b64
        except Exception as e:
            logger.warning(f"Screenshot failed: {e}")
            return None

    def click(self, x: int, y: int, button: str = "left") -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.click(x, y, button=button)
            with self._lock:
                self._stats["total_clicks"] += 1
            return {"success": True, "x": x, "y": y}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def double_click(self, x: int, y: int) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.doubleClick(x, y)
            with self._lock:
                self._stats["total_clicks"] += 1
            return {"success": True, "x": x, "y": y}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def type_text(self, text: str, interval: float = 0.05) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.typewrite(text, interval=interval)
            with self._lock:
                self._stats["total_keystrokes"] += len(text)
            return {"success": True, "chars": len(text)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def press_key(self, key: str) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.press(key)
            return {"success": True, "key": key}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def hotkey(self, *keys: str) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.hotkey(*keys)
            return {"success": True, "keys": list(keys)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def scroll(self, clicks: int) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            pyautogui.scroll(clicks)
            return {"success": True, "clicks": clicks}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_screen_size(self) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"width": 0, "height": 0}
        try:
            w, h = pyautogui.size()
            return {"width": w, "height": h}
        except Exception:
            return {"width": 0, "height": 0}

    def mouse_position(self) -> Dict:
        if not HAS_PYAUTOGUI:
            return {"success": False, "error": "pyautogui not installed"}
        try:
            x, y = pyautogui.position()
            return {"success": True, "x": x, "y": y}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def analyze_screen(self, task: str = "") -> ScreenAnalysis:
        result = ScreenAnalysis()
        b64 = self.screenshot()
        if not b64:
            result.summary = "No screenshot available"
            return result

        llm_router, backend = self._get_llm()
        if not llm_router or not backend:
            result.summary = "No multimodal LLM available"
            return result

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a computer vision agent. Analyze the screenshot and describe:\n"
                    "1. What text you see on screen\n"
                    "2. Interactive elements (buttons, links, inputs, icons)\n"
                    "3. Coordinates of important elements\n"
                    "4. What action should be taken next to complete the task\n\n"
                    "Respond in JSON: {text_detected, elements: [{type, text, x, y}], coordinates_of_interest: [{label, x, y}], summary}"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Task: {task[:1000]}\nAnalyze this screen and tell me what to do next."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64[:50000]}"}},
                ],
            },
        ]

        try:
            response = llm_router.chat(
                messages=messages, backend=backend,
                task_type="screen_analysis", max_tokens=2048, temperature=0.3,
            )
            with self._lock:
                self._stats["total_llm_analyses"] += 1
            result.raw_response = response
            parsed = self._parse_analysis(response)
            result.text_detected = parsed.get("text_detected", "")
            result.elements = parsed.get("elements", [])
            result.coordinates_of_interest = parsed.get("coordinates_of_interest", [])
            result.summary = parsed.get("summary", response[:500])
        except Exception as e:
            result.summary = f"Analysis failed: {e}"

        return result

    def _parse_analysis(self, response: str) -> Dict:
        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            return json.loads(response)
        except (json.JSONDecodeError, IndexError):
            return {"text_detected": "", "elements": [], "coordinates_of_interest": [], "summary": response[:500]}

    def execute_natural_language(self, instruction: str) -> Dict:
        analysis = self.analyze_screen(instruction)
        if not analysis.coordinates_of_interest and not analysis.elements:
            return {"success": False, "error": "Could not understand screen", "analysis": analysis.summary}

        target = None
        if analysis.coordinates_of_interest:
            target = analysis.coordinates_of_interest[0]
        elif analysis.elements:
            target = analysis.elements[0]

        if target and "x" in target and "y" in target:
            self.click(target["x"], target["y"])
            return {
                "success": True,
                "action": "click",
                "x": target["x"],
                "y": target["y"],
                "element": target.get("text", target.get("label", "")),
                "analysis": analysis.summary,
            }

        return {"success": False, "error": "No actionable element found", "analysis": analysis.summary}

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


computer_use = ComputerUseAgent()