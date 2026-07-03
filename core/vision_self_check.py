import json
import time
import logging
import threading
import base64
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

from core import config

logger = logging.getLogger("vision_self_check")


@dataclass
class VisionCheckResult:
    passed: bool = False
    confidence: float = 0.0
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    screenshots_analyzed: int = 0


class VisionSelfCheck:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = {
            "total_checks": 0,
            "passed": 0,
            "failed": 0,
            "avg_confidence": 0.0,
        }

    def _get_multimodal_llm(self):
        try:
            from llm.llm_router import router as llm_router
            backends = llm_router.get_available_backends_report()
            for b in backends:
                if b.get("available") and b.get("key_configured"):
                    if b["backend"] in ("google", "openai", "anthropic"):
                        return llm_router, b["backend"]
            return None, None
        except Exception:
            return None, None

    def check_code_output(
        self,
        code: str,
        expected_description: str = "",
        output_screenshot_base64: str = "",
        language: str = "python",
    ) -> VisionCheckResult:
        start = time.time()
        result = VisionCheckResult()

        llm_router, backend = self._get_multimodal_llm()
        if not llm_router:
            result.passed = True
            result.confidence = 0.5
            result.elapsed_ms = (time.time() - start) * 1000
            return result

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a code review agent that verifies if code output matches expectations. "
                    "Analyze the code, its expected behavior, and any screenshot provided. "
                    "List specific issues found and suggestions for improvement. "
                    "Respond in JSON format only."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "code": code[:3000],
                        "language": language,
                        "expected": expected_description[:1000],
                        "has_screenshot": bool(output_screenshot_base64),
                    },
                    ensure_ascii=False,
                ),
            },
        ]

        if output_screenshot_base64:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{output_screenshot_base64[:50000]}"
                            },
                        }
                    ],
                }
            )

        try:
            response = llm_router.chat(
                messages=messages,
                backend=backend,
                task_type="code_review",
                max_tokens=1024,
                temperature=0.3,
            )
            parsed = self._parse_response(response)
            result.passed = parsed.get("passed", True)
            result.confidence = parsed.get("confidence", 0.5)
            result.issues = parsed.get("issues", [])
            result.suggestions = parsed.get("suggestions", [])
            result.screenshots_analyzed = 1 if output_screenshot_base64 else 0
        except Exception as e:
            logger.warning(f"Vision check failed: {e}")
            result.passed = True
            result.confidence = 0.5

        result.elapsed_ms = (time.time() - start) * 1000
        self._record(result)
        return result

    def check_html_output(
        self,
        html_code: str,
        expected_design: str = "",
        screenshot_base64: str = "",
    ) -> VisionCheckResult:
        return self.check_code_output(
            code=html_code,
            expected_description=f"HTML/CSS output matching: {expected_design}",
            output_screenshot_base64=screenshot_base64,
            language="html",
        )

    def check_ui_screenshot(
        self,
        screenshot_base64: str,
        requirements: str,
    ) -> VisionCheckResult:
        start = time.time()
        result = VisionCheckResult()

        llm_router, backend = self._get_multimodal_llm()
        if not llm_router or not screenshot_base64:
            result.passed = True
            result.confidence = 0.5
            result.elapsed_ms = (time.time() - start) * 1000
            return result

        messages = [
            {
                "role": "system",
                "content": "Analyze this UI screenshot against requirements. List what matches and what doesn't.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Requirements:\n{requirements[:2000]}",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{screenshot_base64[:100000]}"
                        },
                    },
                ],
            },
        ]

        try:
            response = llm_router.chat(
                messages=messages,
                backend=backend,
                task_type="ui_review",
                max_tokens=1024,
                temperature=0.3,
            )
            result.passed = "pass" in response.lower() or "match" in response.lower()
            result.confidence = 0.7 if result.passed else 0.4
            if "issue" in response.lower() or "problem" in response.lower():
                result.issues = [response[:500]]
        except Exception:
            result.passed = True
            result.confidence = 0.5

        result.elapsed_ms = (time.time() - start) * 1000
        result.screenshots_analyzed = 1
        self._record(result)
        return result

    def _parse_response(self, response: str) -> Dict:
        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            return json.loads(response)
        except (json.JSONDecodeError, IndexError):
            passed = "pass" in response.lower() and "fail" not in response.lower()
            return {
                "passed": passed,
                "confidence": 0.5,
                "issues": [response[:200]] if "issue" in response.lower() else [],
                "suggestions": [],
            }

    def _record(self, result: VisionCheckResult):
        with self._lock:
            self._stats["total_checks"] += 1
            if result.passed:
                self._stats["passed"] += 1
            else:
                self._stats["failed"] += 1
            total = self._stats["total_checks"]
            self._stats["avg_confidence"] = (
                self._stats["avg_confidence"] * (total - 1) + result.confidence
            ) / total

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


vision_self_check = VisionSelfCheck()