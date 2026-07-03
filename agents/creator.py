import os
import json
import time
import base64
from datetime import datetime

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool


class CreatorAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Criador",
            role="Artista Digital e Designer",
            description="Cria figuras coloridas, desenhos, grafos, infográficos, websites visuais, planejamento escolar"
        )
        self.capabilities = [
            "drawing", "figure", "color_art", "infographic",
            "website_design", "school_planning", "visualization",
            "chart", "diagram", "banner", "logo"
        ]
        self.output_dir = os.path.join(config.WORKSPACE_DIR, "output", "images")
        os.makedirs(self.output_dir, exist_ok=True)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "creative")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type in ("creative", "drawing", "figure"):
            return self._create_art(description, params)
        elif task_type in ("chart", "infographic", "visualization"):
            return self._create_chart(description, params)
        elif task_type == "school_planning":
            return self._create_school_plan(description, params)
        elif task_type == "website":
            return self._create_website_design(description, params)
        elif task_type == "planning":
            return self._create_school_plan(description, params)
        elif task_type in ("school_test", "prova", "exam"):
            return self._generate_school_test(description, params)
        else:
            return self._create_art(description, params)

    def _create_art(self, description: str, params: dict) -> dict:
        style = params.get("style", "colorful")
        width = params.get("width", 800)
        height = params.get("height", 600)
        filename = params.get("filename", f"art_{int(time.time())}.html")
        title = params.get("title", "Arte Gerada por IA")

        themes = ["nature", "abstract", "geometry", "space", "ocean", "fantasy"]
        theme_colors = {
            "colorful": ["#ff006e", "#ffbe0b", "#fb5607", "#8338ec", "#3a86ff"],
            "nature": ["#2d5016", "#4a8c2a", "#8fbc3a", "#c9df8a", "#e8f5e1"],
            "abstract": ["#ff006e", "#ffbe0b", "#fb5607", "#8338ec", "#3a86ff"],
            "geometry": ["#f94144", "#f3722c", "#f8961e", "#f9c74f", "#90be6d"],
            "space": ["#0b090a", "#161a1d", "#660708", "#a4161a", "#ba1826"],
            "ocean": ["#0077b6", "#0096c7", "#00b4d8", "#48cae4", "#90e0ef"],
            "fantasy": ["#7209b7", "#560bad", "#480ca8", "#3a0ca3", "#4cc9f0"],
        }
        colors = theme_colors.get(style, theme_colors["colorful"])
        bg_color = colors[0]
        accent1, accent2, accent3, accent4 = colors[1], colors[2], colors[3], colors[4]

        html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;700;900&display=swap');
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ display: flex; justify-content: center; align-items: center;
          min-height: 100vh; background: {bg_color};
          font-family: 'Inter', sans-serif; overflow: hidden; }}
  canvas {{ display: block; }}
  .title {{ position: fixed; top: 20px; left: 50%; transform: translateX(-50%);
            color: white; font-size: 24px; font-weight: 900;
            text-shadow: 0 2px 10px rgba(0,0,0,0.5);
            z-index: 10; text-align: center; }}
  .subtitle {{ position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
               color: rgba(255,255,255,0.7); font-size: 14px;
               z-index: 10; }}
</style>
</head>
<body>
<div class="title">{title}</div>
<div class="subtitle">Criado pelo Agente Criador - IA Evolutiva</div>
<canvas id="canvas" width="{width}" height="{height}"></canvas>
<script>
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  let time = 0;

  function draw() {{
    time += 0.01;
    ctx.clearRect(0, 0, w, h);

    // Background gradient
    const grad = ctx.createRadialGradient(w/2, h/2, 0, w/2, h/2, w/1.5);
    grad.addColorStop(0, '{accent4}');
    grad.addColorStop(0.3, '{accent3}');
    grad.addColorStop(0.6, '{accent2}');
    grad.addColorStop(1, '{accent1}');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Animated particles
    for (let i = 0; i < 50; i++) {{
      const x = w/2 + Math.sin(time + i * 0.5) * (w/3) + Math.sin(time * 0.7 + i) * 50;
      const y = h/2 + Math.cos(time + i * 0.3) * (h/3) + Math.cos(time * 0.5 + i) * 50;
      const size = 5 + Math.sin(time * 2 + i) * 4;
      const alpha = 0.3 + Math.sin(time + i) * 0.3;
      ctx.beginPath();
      ctx.arc(x, y, size, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255, 255, 255, ${{alpha}})`;
      ctx.fill();
      ctx.shadowBlur = 20;
      ctx.shadowColor = 'rgba(255,255,255,0.3)';
    }}

    // Central geometric mandala
    ctx.shadowBlur = 0;
    for (let i = 0; i < 12; i++) {{
      const angle = (i / 12) * Math.PI * 2 + time;
      const radius = 100 + Math.sin(time * 1.5 + i) * 40;
      const x = w/2 + Math.cos(angle) * radius;
      const y = h/2 + Math.sin(angle) * radius;
      ctx.beginPath();
      ctx.arc(x, y, 20 + Math.sin(time + i) * 10, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${{(i * 30 + time * 50) % 360}}, 80%, 60%, 0.7)`;
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.5)';
      ctx.lineWidth = 2;
      ctx.stroke();
    }}

    // Connecting lines
    for (let i = 0; i < 12; i++) {{
      for (let j = i + 1; j < 12; j++) {{
        const a1 = (i / 12) * Math.PI * 2 + time;
        const r1 = 100 + Math.sin(time * 1.5 + i) * 40;
        const a2 = (j / 12) * Math.PI * 2 + time;
        const r2 = 100 + Math.sin(time * 1.5 + j) * 40;
        const x1 = w/2 + Math.cos(a1) * r1;
        const y1 = h/2 + Math.sin(a1) * r1;
        const x2 = w/2 + Math.cos(a2) * r2;
        const y2 = h/2 + Math.sin(a2) * r2;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.strokeStyle = `rgba(255,255,255,${{0.1 + Math.sin(time + i + j) * 0.1}})`;
        ctx.lineWidth = 1;
        ctx.stroke();
      }}
    }}

    // Orbiting rings
    for (let ring = 0; ring < 3; ring++) {{
      ctx.beginPath();
      ctx.arc(w/2, h/2, 150 + ring * 60 + Math.sin(time * 2 + ring) * 10, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(255,255,255,${{0.1 + ring * 0.05}})`;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([10, 15]);
      ctx.stroke();
      ctx.setLineDash([]);
    }}

    requestAnimationFrame(draw);
  }}
  draw();
</script>
</body>
</html>"""

        filepath = os.path.join(self.output_dir, filename)
        result = call_tool("write_file", path=filepath, content=html_content)

        if result.get("success"):
            result["filepath"] = filepath
            result["visual_url"] = f"/output/images/{filename}"
            result["style"] = style
            result["colors"] = colors

        return result

    def _create_chart(self, description: str, params: dict) -> dict:
        chart_type = params.get("chart_type", "bar")
        title = params.get("title", "Gráfico")
        data = params.get("data", {"A": 30, "B": 50, "C": 20, "D": 80, "E": 45})
        filename = params.get("filename", f"chart_{int(time.time())}.html")

        chart_colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
                        "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9"]

        labels = json.dumps(list(data.keys()))
        values = json.dumps(list(data.values()))
        colors_json = json.dumps(chart_colors[:len(data)])

        html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ display: flex; flex-direction: column; align-items: center;
          justify-content: center; min-height: 100vh;
          background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
          font-family: 'Segoe UI', sans-serif; }}
  .chart-container {{ width: 800px; max-width: 90vw; background: rgba(255,255,255,0.05);
                     border-radius: 20px; padding: 30px;
                     backdrop-filter: blur(10px); }}
  h1 {{ color: white; margin-bottom: 30px; font-size: 28px; text-align: center; }}
  .chart-box {{ position: relative; height: 400px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="chart-container">
  <div class="chart-box">
    <canvas id="chart"></canvas>
  </div>
</div>
<script>
  const ctx = document.getElementById('chart').getContext('2d');
  new Chart(ctx, {{
    type: '{chart_type}',
    data: {{
      labels: {labels},
      datasets: [{{
        label: 'Dados',
        data: {values},
        backgroundColor: {colors_json},
        borderColor: {colors_json},
        borderWidth: 2,
        tension: 0.4
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{
        legend: {{ display: false }},
      }},
      scales: {{
        y: {{ beginAtZero: true,
              grid: {{ color: 'rgba(255,255,255,0.1)' }},
              ticks: {{ color: 'rgba(255,255,255,0.7)' }} }},
        x: {{ grid: {{ display: false }},
              ticks: {{ color: 'rgba(255,255,255,0.7)' }} }}
      }}
    }}
  }});
</script>
</body>
</html>"""

        filepath = os.path.join(self.output_dir, filename)
        result = call_tool("write_file", path=filepath, content=html_content)
        if result.get("success"):
            result["filepath"] = filepath
            result["visual_url"] = f"/output/images/{filename}"
        return result

    def _create_school_plan(self, description: str, params: dict) -> dict:
        school_name = params.get("school_name", "Escola do Futuro")
        grade = params.get("grade", "Ensino Fundamental")
        subjects = params.get("subjects", [
            "Matemática", "Português", "Ciências", "História",
            "Geografia", "Artes", "Inglês", "Educação Física"
        ])
        filename = params.get("filename", f"school_plan_{int(time.time())}.html")

        subject_rows = ""
        colors_cycle = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
                        "#FFEAA7", "#DDA0DD", "#F7DC6F", "#BB8FCE"]
        for i, subject in enumerate(subjects):
            color = colors_cycle[i % len(colors_cycle)]
            subject_rows += f"""
            <div class="subject-card" style="border-left: 5px solid {color};">
                <div class="subject-color" style="background: {color};"></div>
                <h3>{subject}</h3>
                <div class="subject-stats">
                    <span class="stat"><span class="stat-num">4</span> aulas/sem</span>
                    <span class="stat"><span class="stat-num">32</span> alunos</span>
                </div>
                <div class="progress-bar"><div class="progress-fill" style="width: {40 + (i * 7) % 50}%; background: {color};"></div></div>
                <span class="progress-text">{40 + (i * 7) % 50}% concluído</span>
            </div>"""

        html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Planejamento Escolar - {school_name}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: 'Inter', sans-serif;
          background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
          min-height: 100vh; color: white; padding: 40px 20px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  header {{ text-align: center; margin-bottom: 50px; }}
  header h1 {{ font-size: 2.8em; font-weight: 800;
               background: linear-gradient(45deg, #f093fb 0%, #f5576c 100%);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  header p {{ color: rgba(255,255,255,0.6); font-size: 1.2em; margin-top: 10px; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                 gap: 20px; margin-bottom: 40px; }}
  .stat-card {{ background: rgba(255,255,255,0.08); border-radius: 15px;
                padding: 25px; text-align: center;
                backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.1); }}
  .stat-card .number {{ font-size: 2.5em; font-weight: 800; }}
  .stat-card .label {{ color: rgba(255,255,255,0.6); margin-top: 5px; }}
  .subjects-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
                    gap: 20px; }}
  .subject-card {{ background: rgba(255,255,255,0.06); border-radius: 15px;
                   padding: 25px; backdrop-filter: blur(10px);
                   transition: transform 0.3s; }}
  .subject-card:hover {{ transform: translateY(-5px); }}
  .subject-color {{ width: 40px; height: 40px; border-radius: 10px; margin-bottom: 15px; }}
  .subject-card h3 {{ font-size: 1.4em; margin-bottom: 10px; }}
  .subject-stats {{ display: flex; gap: 20px; margin-bottom: 15px;
                    color: rgba(255,255,255,0.5); font-size: 0.9em; }}
  .stat-num {{ font-weight: 700; color: white; }}
  .progress-bar {{ width: 100%; height: 6px; background: rgba(255,255,255,0.1);
                   border-radius: 3px; overflow: hidden; margin-bottom: 5px; }}
  .progress-fill {{ height: 100%; border-radius: 3px;
                    transition: width 1s ease-in-out; }}
  .progress-text {{ font-size: 0.8em; color: rgba(255,255,255,0.4); }}
  .calendar-section {{ margin-top: 50px; }}
  .calendar-section h2 {{ margin-bottom: 20px; color: rgba(255,255,255,0.8); }}
  table {{ width: 100%; border-collapse: collapse;
           background: rgba(255,255,255,0.05); border-radius: 15px;
           overflow: hidden; }}
  th, td {{ padding: 15px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }}
  th {{ background: rgba(255,255,255,0.1); font-weight: 600; color: #f5576c; }}
  td {{ color: rgba(255,255,255,0.8); }}
  tr:hover {{ background: rgba(255,255,255,0.05); }}
  .tag {{ display: inline-block; padding: 3px 10px; border-radius: 10px;
          font-size: 0.8em; font-weight: 600; }}
  .tag-morning {{ background: rgba(69, 183, 209, 0.3); color: #45B7D1; }}
  .tag-afternoon {{ background: rgba(246, 173, 85, 0.3); color: #F6AD55; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1> {school_name}</h1>
    <p>{grade} - Planejamento Escolar {2026} | Gerado por IA</p>
  </header>

  <div class="stats-grid">
    <div class="stat-card"><div class="number" style="color: #FF6B6B;">{len(subjects)}</div><div class="label">Matérias</div></div>
    <div class="stat-card"><div class="number" style="color: #4ECDC4;">{len(subjects) * 4}</div><div class="label">Aulas/Semana</div></div>
    <div class="stat-card"><div class="number" style="color: #45B7D1;">{len(subjects) * 32}</div><div class="label">Alunos</div></div>
    <div class="stat-card"><div class="number" style="color: #96CEB4;">200</div><div class="label">Dias Letivos</div></div>
  </div>

  <h2 style="margin-bottom: 20px;"> Matérias</h2>
  <div class="subjects-grid">
    {subject_rows}
  </div>

  <div class="calendar-section">
    <h2> Calendário Semanal</h2>
    <table>
      <tr><th>Horário</th><th>Segunda</th><th>Terça</th><th>Quarta</th><th>Quinta</th><th>Sexta</th></tr>
      <tr><td>07:30 - 08:20</td><td>{subjects[0] if len(subjects) > 0 else '-'}</td><td>{subjects[1] if len(subjects) > 1 else '-'}</td><td>{subjects[2] if len(subjects) > 2 else '-'}</td><td>{subjects[3] if len(subjects) > 3 else '-'}</td><td>{subjects[4] if len(subjects) > 4 else '-'}</td></tr>
      <tr><td>08:20 - 09:10</td><td>{subjects[1] if len(subjects) > 1 else '-'}</td><td>{subjects[2] if len(subjects) > 2 else '-'}</td><td>{subjects[3] if len(subjects) > 3 else '-'}</td><td>{subjects[4] if len(subjects) > 4 else '-'}</td><td>{subjects[5] if len(subjects) > 5 else '-'}</td></tr>
      <tr><td>09:10 - 09:30</td><td colspan="5" style="text-align: center; color: #f5576c;"> Intervalo</td></tr>
      <tr><td>09:30 - 10:20</td><td>{subjects[2] if len(subjects) > 2 else '-'}</td><td>{subjects[3] if len(subjects) > 3 else '-'}</td><td>{subjects[4] if len(subjects) > 4 else '-'}</td><td>{subjects[5] if len(subjects) > 5 else '-'}</td><td>{subjects[6] if len(subjects) > 6 else '-'}</td></tr>
      <tr><td>10:20 - 11:10</td><td>{subjects[3] if len(subjects) > 3 else '-'}</td><td>{subjects[4] if len(subjects) > 4 else '-'}</td><td>{subjects[5] if len(subjects) > 5 else '-'}</td><td>{subjects[6] if len(subjects) > 6 else '-'}</td><td>{subjects[7] if len(subjects) > 7 else '-'}</td></tr>
    </table>
  </div>
</div>
</body>
</html>"""

        filepath = os.path.join(self.output_dir, filename)
        result = call_tool("write_file", path=filepath, content=html_content)
        if result.get("success"):
            result["filepath"] = filepath
            result["visual_url"] = f"/output/images/{filename}"
            result["subjects_count"] = len(subjects)
        return result

    def _create_website_design(self, description: str, params: dict) -> dict:
        return self._create_art(description, {**params, "filename": f"design_{int(time.time())}.html", "title": description[:50]})

    def _generate_school_test(self, description: str, params: dict) -> dict:
        subject = params.get("subject", "Matemática")
        grade = params.get("grade", "4ª Série - Ensino Fundamental")
        school = params.get("school", "Escola do Futuro")
        teacher = params.get("teacher", "Professor(a)")
        questions_count = params.get("questions_count", 10)
        include_drawings = params.get("include_drawings", True)
        fmt = params.get("format", "pdf")

        try:
            from tools.document_generator import generate_school_test as gen_test
            result = gen_test(
                subject=subject,
                grade=grade,
                school=school,
                teacher=teacher,
                title=f"Prova de {subject}",
                include_drawings=include_drawings,
                format=fmt,
            )
            if result.get("success"):
                return {
                    "success": True,
                    "type": "school_test",
                    "subject": subject,
                    "grade": grade,
                    "filename": result["filename"],
                    "download_url": result["download_url"],
                    "question_count": result.get("question_count", questions_count),
                    "message": f"Prova de {subject} gerada: {result['filename']}"
                }
            return result
        except ImportError:
            return {"success": False, "error": "reportlab ou python-docx não instalados"}
        except Exception as e:
            return {"success": False, "error": str(e)}