"""
AI Photo Agent - Natural language photo editing with LLM understanding.
Translates user requests like "make this warmer" into photo editor operations.
Integrates with MYTHOS LLM engine and photo editor for intelligent editing.
"""

import json
import re
import os
import logging
from typing import Dict, List, Any
from dataclasses import dataclass, field

_logger = logging.getLogger(__name__)


@dataclass
class EditPlan:
    operations: List[Dict[str, Any]] = field(default_factory=list)
    description: str = ""
    quality_score: float = 0.0


class AIPhotoAgent:
    """
    AI-powered photo editing agent that understands natural language.
    Uses LLM to interpret user requests and plan/edit images intelligently.
    """

    def __init__(self):
        self._photo_editor = None
        self._pro_engine = None
        self._llm = None
        self._pix2pix = None

    @property
    def photo_editor(self):
        if self._photo_editor is None:
            from tools.photo_editor import photo_editor
            self._photo_editor = photo_editor
        return self._photo_editor

    @property
    def pro_engine(self):
        if self._pro_engine is None:
            from tools.pro_photo_engine import pro_engine
            self._pro_engine = pro_engine
        return self._pro_engine

    def _get_llm(self):
        if self._llm is None:
            try:
                from llm.engine import AIAgent
                self._llm = AIAgent()
            except Exception as e:
                _logger.warning("LLM not available for AI Photo Agent: %s", e)
                self._llm = False
        return self._llm if self._llm is not False else None

    def analyze_image(self, image_path: str) -> dict:
        """Analyze image and return detailed information for AI decision-making."""
        img = self.photo_editor.load_image(image_path)
        if img is None:
            return {"error": "Could not load image"}

        img_np = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if 'cv2' in dir() else np.mean(img_np, axis=2)

        h, w = img_np.shape[:2]
        avg_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        avg_saturation = np.mean(
            cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)[:, :, 1]
        ) if 'cv2' in dir() else 0.5

        edges = cv2.Canny(gray.astype(np.uint8), 100, 200) if 'cv2' in dir() else np.zeros_like(gray)
        sharpness = np.mean(edges) / 255.0 if np.max(edges) > 0 else 0

        face_count = 0
        if 'cv2' in dir():
            try:
                face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                faces = face_cascade.detectMultiScale(gray.astype(np.uint8), 1.1, 4)
                face_count = len(faces)
            except Exception:
                pass

        analysis = {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 2) if h > 0 else 0,
            "brightness": round(float(avg_brightness / 255), 2),
            "contrast": round(float(std_brightness / 255), 2),
            "saturation": round(float(avg_saturation), 2),
            "sharpness": round(float(sharpness), 2),
            "has_faces": face_count > 0,
            "face_count": face_count,
            "is_portrait": face_count > 0,
            "is_landscape": h > 0 and w / h > 1.5,
            "is_low_light": float(avg_brightness / 255) < 0.3,
            "is_overexposed": float(avg_brightness / 255) > 0.85,
            "is_low_saturation": float(avg_saturation) < 0.2,
            "is_high_saturation": float(avg_saturation) > 0.8,
        }
        return analysis

    def understand_request(self, user_input: str, image_analysis: dict) -> Dict[str, Any]:
        """Use LLM to understand what the user wants to do with the photo."""
        llm = self._get_llm()
        if not llm:
            return self._rule_based_understanding(user_input, image_analysis)

        analysis_str = json.dumps(image_analysis, indent=2)
        prompt = f"""Analyze this photo editing request and the image analysis below.
Return ONLY a JSON object with the edit plan.

Image Analysis:
{analysis_str}

User Request: "{user_input}"

Determine what edits to make. Available operations:
- adjust: brightness, contrast, saturation, exposure, highlights, shadows, temperature, tint, vibrance, sharpness, clarity, dehaze, blacks, whites
- apply_filter: vintage, cinematic, bnw, warm, cool, dramatic, soft, vivid, sepia, fade, noir, retro, dreamy, matte
- auto_enhance: auto, portrait, landscape, product
- remove_background: auto
- upscale: scale factor 2 or 4
- pro_denoise: strength 0.1-1.0
- pro_sharpen: amount 0.1-3.0, radius 0.5-3.0
- beauty_retouch: skin_smooth, teeth_whiten, red_eye, blemish
- pro_color_grade: cinematic, film, commercial, matte, teal_orange, bleach_bypass
- cor_seletiva: target_color (red, blue, green, etc.), threshold
- desfoque_lente: blur_strength, vignette
- gradacao_cor: enhanced, blockbuster, moody, teal_orange, warm_golden, etc.

Response format:
{{"operations": [{{"operation": "adjust", "params": {{"brightness": 10, "contrast": 15}}}}, ...], "description": "Brief description of what will be done", "quality_goal": "natural/professional/artistic"}}

Only respond with JSON, no other text."""

        try:
            result = llm.process_message(prompt)
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                plan = json.loads(json_match.group())
                return plan
        except Exception as e:
            _logger.warning("LLM understanding failed: %s", e)

        return self._rule_based_understanding(user_input, image_analysis)

    def _rule_based_understanding(self, user_input: str, analysis: dict) -> Dict[str, Any]:
        """Fallback rule-based understanding when LLM is unavailable."""
        text = user_input.lower()
        ops = []

        if any(w in text for w in ["quente", "warm", "ensolarado", "sunny", "dourado"]):
            ops.append({"operation": "adjust", "params": {"temperature": 25, "saturation": 10}})
        if any(w in text for w in ["frio", "cold", "gelado", "azul", "blue"]):
            ops.append({"operation": "adjust", "params": {"temperature": -25, "tint": -5}})
        if any(w in text for w in ["contraste", "contrast", "dramatic", "dramático"]):
            ops.append({"operation": "adjust", "params": {"contrast": 30, "clarity": 15}})
        if any(w in text for w in ["brilh", "bright", "claro", "luminosidade"]):
            ops.append({"operation": "adjust", "params": {"brightness": 20, "exposure": 10}})
        if any(w in text for w in ["escuro", "dark", "sombra", "shadow"]):
            ops.append({"operation": "adjust", "params": {"shadows": 30, "brightness": -10}})
        if any(w in text for w in ["saturado", "vibrante", "vivid", "cor"]):
            ops.append({"operation": "adjust", "params": {"saturation": 25, "vibrance": 20}})
        if any(w in text for w in ["pb", "preto", "branco", "black", "white", "mono"]):
            ops.append({"operation": "apply_filter", "params": {"preset": "bnw"}})
        if any(w in text for w in ["vintage", "retro", "antigo", "old"]):
            ops.append({"operation": "apply_filter", "params": {"preset": "vintage"}})
        if any(w in text for w in ["cinema", "cinematic", "filme", "movie"]):
            ops.append({"operation": "pro_color_grade", "params": {"style": "cinematic"}})
        if any(w in text for w in ["nitid", "sharp", "foco", "focus", "detalhe"]):
            ops.append({"operation": "pro_sharpen", "params": {"amount": 1.5, "radius": 1.0}})
        if any(w in text for w in ["ruído", "noise", "granulado", "grain"]):
            ops.append({"operation": "pro_denoise", "params": {"strength": 0.5}})
        if any(w in text for w in ["fundo", "background", "remover fundo"]):
            ops.append({"operation": "remove_background", "params": {"method": "auto"}})
        if any(w in text for w in ["pele", "skin", "rosto", "face", "retrato", "portrait", "beleza"]):
            ops.append({"operation": "beauty_retouch", "params": {"skin_smooth": 0.5, "teeth_whiten": 0.3}})
        if any(w in text for w in ["melhor", "enhance", "qualidade", "auto"]):
            ops.append({"operation": "auto_enhance", "params": {"style": "auto"}})

        if not ops:
            ops.append({"operation": "auto_enhance", "params": {"style": "auto"}})

        return {"operations": ops, "description": f"Applying {len(ops)} edits", "quality_goal": "natural"}

    def execute_plan(self, image_path: str, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an edit plan on the image."""
        operations = plan.get("operations", [])
        if not operations:
            return {"success": False, "message": "No operations to execute"}

        current_path = image_path
        results = []

        for i, op in enumerate(operations):
            operation = op.get("operation", "")
            params = op.get("params", {})

            try:
                result = self._execute_single(current_path, operation, params)
                results.append(result)
                if result.get("success") and result.get("output_path"):
                    current_path = result["output_path"]
            except Exception as e:
                _logger.error("Operation %s failed: %s", operation, e)
                results.append({"success": False, "operation": operation, "error": str(e)})

        return {
            "success": any(r.get("success") for r in results),
            "results": results,
            "output_path": current_path,
            "description": plan.get("description", ""),
        }

    def _execute_single(self, image_path: str, operation: str, params: dict) -> dict:
        """Execute a single editing operation."""
        editor = self.photo_editor
        operation_map = {
            "adjust": lambda: editor.adjust(image_path, **params),
            "apply_filter": lambda: editor.apply_filter(image_path, params.get("preset", "vintage")),
            "auto_enhance": lambda: editor.auto_enhance_photo(image_path, params.get("style", "auto")),
            "remove_background": lambda: editor.remove_background(image_path, params.get("method", "auto")),
            "upscale": lambda: editor.upscale(image_path, params.get("scale", 2), params.get("face_enhance", False)),
            "pro_denoise": lambda: editor.pro_denoise(image_path, params.get("strength", 0.5)),
            "pro_sharpen": lambda: editor.pro_sharpen(image_path, params.get("amount", 1.0), params.get("radius", 1.0), params.get("threshold", 0)),
            "beauty_retouch": lambda: editor.beauty_retouch(image_path, **params),
            "pro_color_grade": lambda: editor.pro_color_grade(image_path, params.get("style", "cinematic"), params.get("strength", 0.7)),
            "cor_seletiva": lambda: editor.cor_seletiva(image_path, params.get("target_color", "red"), params.get("threshold", 30), params.get("keep_only", True)),
            "desfoque_lente": lambda: editor.desfoque_lente(image_path, params.get("blur_strength", 15), params.get("blur_type", "gaussian"), params.get("vignette", True)),
            "gradacao_cor": lambda: editor.gradacao_cor(image_path, params.get("preset", "enhanced"), params.get("saturation_shift", 0), params.get("temperature_shift", 0)),
            "pro_bilateral_adjust": lambda: editor.pro_bilateral_adjust(image_path, params.get("exposure", 0), params.get("contrast", 0.2), params.get("saturation", 0.1), params.get("temperature", 0)),
            "pro_frequency_edit": lambda: editor.pro_frequency_edit(image_path, params.get("texture", 0.3), params.get("structure", 0.0)),
        }

        func = operation_map.get(operation)
        if func is None:
            return {"success": False, "operation": operation, "error": f"Unknown operation: {operation}"}

        result = func()
        if hasattr(result, 'to_dict'):
            return result.to_dict()
        return {"success": True, "operation": operation, "message": str(result)}

    def smart_edit(self, image_path: str, user_input: str) -> Dict[str, Any]:
        """
        Main entry point: analyze image, understand request, plan, execute.
        """
        analysis = self.analyze_image(image_path)
        plan = self.understand_request(user_input, analysis)
        result = self.execute_plan(image_path, plan)
        result["analysis"] = analysis
        result["plan"] = plan

        try:
            editor = self.photo_editor
            b64_result = editor.image_to_base64(
                editor.load_image(result.get("output_path", image_path))
            )
            if b64_result:
                result["result_image"] = f"data:image/png;base64,{b64_result}"
        except Exception as e:
            _logger.warning("Base64 conversion failed: %s", e)

        return result

    def chat_edit(self, image_path: str, conversation: List[Dict]) -> Dict[str, Any]:
        """
        Conversational editing: maintains context across multiple edits.
        Each message in conversation has {"role": "user"/"assistant", "content": "..."}
        """
        last_user_msg = ""
        for msg in reversed(conversation):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break

        return self.smart_edit(image_path, last_user_msg)


try:
    import cv2
except ImportError:
    cv2 = None

ai_photo_agent = AIPhotoAgent()
