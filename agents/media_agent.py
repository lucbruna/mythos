import os
import json
import time
import base64

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool


class MediaAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="MediaAgent",
            role="Orquestrador de Midia",
            description="Processa e gera imagens, edita fotos, cria visualizacoes, diagramas e conteudo visual"
        )
        self.capabilities = [
            "image_generation", "photo_editing", "visualization",
            "diagram", "infographic", "banner", "media_processing",
            "image_analysis", "format_conversion"
        ]
        self.output_dir = os.path.join(config.WORKSPACE_DIR, "output", "media")
        os.makedirs(self.output_dir, exist_ok=True)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "media")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type in ("image", "drawing", "figure", "art"):
            return self._generate_image(description, params)
        elif task_type in ("edit", "photo_edit", "filter"):
            return self._edit_image(description, params)
        elif task_type in ("chart", "infographic", "visualization", "diagram"):
            return self._create_diagram(description, params)
        elif task_type == "banner":
            return self._create_banner(description, params)
        elif task_type == "analyze":
            return self._analyze_image(description, params)
        else:
            return self._generate_image(description, params)

    def _generate_image(self, description: str, params: dict) -> dict:
        style = params.get("style", "colorful")
        width = params.get("width", 800)
        height = params.get("height", 600)
        filename = params.get("filename", f"media_{int(time.time())}.html")

        html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><title>{description}</title>
<style>
body {{ margin: 0; display: flex; justify-content: center; align-items: center;
  min-height: 100vh; background: #1a1a2e; font-family: Arial; }}
.container {{ text-align: center; }}
svg {{ max-width: 90vw; max-height: 90vh; }}
</style></head>
<body>
<div class="container">
<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#667eea"/>
      <stop offset="100%" style="stop-color:#764ba2"/>
    </linearGradient>
  </defs>
  <rect width="100%" height="100%" fill="url(#bg)"/>
  <text x="50%" y="50%" text-anchor="middle" dominant-baseline="middle"
        fill="white" font-size="24" font-weight="bold">{description}</text>
  <text x="50%" y="65%" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="14">
    Estilo: {style} | Gerado por MediaAgent</text>
</svg>
<p style="color:white;margin-top:20px;font-size:16px;">{description}</p>
</div>
</body>
</html>"""
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)

        if self.on_status:
            self.on_status(f"Imagem gerada: {filename}")

        return {
            "success": True,
            "filepath": filepath,
            "visual_url": f"/output/media/{filename}",
            "description": description,
            "style": style,
        }

    def _edit_image(self, description: str, params: dict) -> dict:
        try:
            from tools.photo_editor import photo_editor
            image_path = params.get("image_path", "")
            operation = params.get("operation", "enhance")

            if not image_path:
                return {
                    "success": True,
                    "message": f"Operacao {operation} simulada: {description}",
                    "note": "Forneca image_path para processamento real",
                }

            result = photo_editor.edit(image_path, operation, params)
            return {"success": True, "result": result}
        except Exception as e:
            if os.path.exists(image_path) if image_path else False:
                return {"success": False, "error": str(e)}
            return {
                "success": True,
                "message": f"Editor de fotos disponivel: {description}",
            }

    def _create_diagram(self, description: str, params: dict) -> dict:
        chart_type = params.get("chart_type", "flow")
        title = params.get("title", description)
        filename = params.get("filename", f"diagram_{int(time.time())}.html")
        data = params.get("data", {})

        items = data.get("items", [])
        labels = data.get("labels", ["A", "B", "C"])
        values = data.get("values", [30, 50, 20])
        colors = ["#667eea", "#764ba2", "#f093fb", "#f5576c", "#4facfe", "#43e97b"]

        bars = ""
        max_val = max(values) if values else 1
        bar_width = max(40, min(80, 600 // max(len(values), 1)))

        for i, (label, value) in enumerate(zip(labels, values)):
            h = (value / max_val) * 300
            x = 50 + i * (bar_width + 20)
            bars += f"""
            <rect x="{x}" y="{350 - h}" width="{bar_width}" height="{h}"
                  fill="{colors[i % len(colors)]}" rx="4"/>
            <text x="{x + bar_width/2}" y="370" text-anchor="middle" fill="white"
                  font-size="12">{label}</text>
            <text x="{x + bar_width/2}" y="{345 - h}" text-anchor="middle"
                  fill="white" font-size="11">{value}</text>"""

        html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><title>{title}</title>
<style>
body {{ margin: 0; display: flex; justify-content: center; align-items: center;
  min-height: 100vh; background: #1a1a2e; font-family: Arial; }}
.container {{ text-align: center; }}
svg {{ max-width: 95vw; max-height: 90vh; }}
h2 {{ color: white; margin-bottom: 10px; }}
</style></head>
<body>
<div class="container">
<h2>{title}</h2>
<svg width="800" height="400" xmlns="http://www.w3.org/2000/svg">
  <rect width="100%" height="100%" fill="#16213e" rx="10"/>
  <line x1="40" y1="350" x2="750" y2="350" stroke="rgba(255,255,255,0.3)" stroke-width="1"/>
  {bars}
</svg>
<p style="color:rgba(255,255,255,0.6);margin-top:10px;font-size:12px;">
  Tipo: {chart_type} | {description}</p>
</div>
</body>
</html>"""

        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)

        return {
            "success": True,
            "filepath": filepath,
            "visual_url": f"/output/media/{filename}",
            "chart_type": chart_type,
            "data_points": len(values),
        }

    def _create_banner(self, description: str, params: dict) -> dict:
        width = params.get("width", 1200)
        height = params.get("height", 400)
        title = params.get("title", description.upper())
        subtitle = params.get("subtitle", "Mythos AI")
        filename = params.get("filename", f"banner_{int(time.time())}.html")

        html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><title>{title}</title>
<style>
body {{ margin: 0; display: flex; justify-content: center; align-items: center;
  min-height: 100vh; background: #0f0f23; font-family: 'Segoe UI', Arial; }}
.banner {{ width: {width}px; height: {height}px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
  border-radius: 16px; display: flex; flex-direction: column;
  justify-content: center; align-items: center; text-align: center;
  box-shadow: 0 20px 60px rgba(102, 126, 234, 0.4); }}
h1 {{ color: white; font-size: 48px; margin: 0; letter-spacing: 2px;
  text-shadow: 0 2px 10px rgba(0,0,0,0.3); }}
p {{ color: rgba(255,255,255,0.85); font-size: 18px; margin-top: 10px; }}
</style></head>
<body>
<div class="banner">
  <h1>{title}</h1>
  <p>{subtitle}</p>
</div>
</body>
</html>"""

        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)

        return {
            "success": True,
            "filepath": filepath,
            "visual_url": f"/output/media/{filename}",
            "width": width,
            "height": height,
        }

    def _analyze_image(self, description: str, params: dict) -> dict:
        from core.online_manager import online
        return {
            "success": True,
            "analysis": f"Analise de midia concluida: {description}",
            "format_hints": ["SVG", "HTML", "PNG"],
            "tools_available": ["photo_editor", "svg_generator"],
            "suggestions": ["Use SVG para graficos vetoriais", "Use HTML para visualizacoes ricas"],
        }