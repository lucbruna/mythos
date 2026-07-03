"""
╔══════════════════════════════════════════════════════════════╗
║          DOCUMENT GENERATOR - PDF, DOCX, School Tests       ║
╚══════════════════════════════════════════════════════════════╝

Gera documentos profissionais:
- Provas escolares com desenhos, gráficos, geometria
- Relatórios e infográficos
- Download em PDF, DOCX, ZIP
"""

import os
import logging
logger = logging.getLogger(__name__)
import io
import json
import math
import random
import tempfile
import zipfile
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict

from core import config


# ─── Attempt PDF generation (reportlab) ──────────────────────
_has_reportlab = False
_has_docx = False
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm, cm
    from reportlab.lib.colors import HexColor, black, white, Color
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
        PageBreak, Frame, PageTemplate, BaseDocTemplate
    )
    from reportlab.graphics.shapes import Drawing, Circle, Line, Rect, String, Polygon, Ellipse
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics import renderPDF
    from reportlab.pdfgen import canvas
    _has_reportlab = True
except ImportError:
    logger.debug("except ImportError (optional dep missing)")

try:
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    _has_docx = True
except ImportError:
    logger.debug("except ImportError (optional dep missing)")


# ─── Constants ────────────────────────────────────────────────
DOCUMENTS_DIR = os.path.join(config.WORKSPACE_DIR, "documents")
os.makedirs(DOCUMENTS_DIR, exist_ok=True)

A4_WIDTH, A4_HEIGHT = A4 if _has_reportlab else (595.27, 841.89)  # points


# ═══════════════════════════════════════════════════════════════
#  PDF GENERATOR
# ═══════════════════════════════════════════════════════════════

class PDFGenerator:
    """Generate professional PDF documents with drawings, charts, and school tests."""

    def __init__(self):
        self.output_dir = DOCUMENTS_DIR
        self._ensure_dirs()

    def _ensure_dirs(self):
        os.makedirs(os.path.join(self.output_dir, "pdf"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "docx"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "bundles"), exist_ok=True)

    # ─── School Test / Prova Escolar ────────────────────────

    def generate_school_test(
        self,
        title: str = "Prova de Matemática",
        subject: str = "Matemática",
        grade: str = "4ª Série - Ensino Fundamental",
        teacher: str = "Professor(a)",
        school: str = "Escola do Futuro",
        questions: Optional[List[Dict]] = None,
        include_drawings: bool = True,
        include_answer_key: bool = True,
        filename: str = "",
    ) -> Dict[str, Any]:
        """
        Generate a complete school test PDF with optional drawings.

        Each question dict:
        {
            "number": 1,
            "text": "Calcule a área do retângulo...",
            "type": "geometry|arithmetic|multiple_choice|essay|graph",
            "points": 2.0,
            "figure": "triangle|rectangle|circle|graph|none",
            "figure_params": {"base": 5, "height": 3},
            "options": ["a) 10", "b) 15", "c) 20"]  # for multiple_choice
        }
        """
        if not _has_reportlab:
            return {"success": False, "error": "reportlab não instalado. pip install reportlab"}

        questions = questions or self._default_math_questions()

        if not filename:
            filename = f"prova_{subject.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        filepath = os.path.join(self.output_dir, "pdf", filename)
        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            topMargin=2*cm,
            bottomMargin=2*cm,
            leftMargin=2.5*cm,
            rightMargin=2.5*cm,
        )

        styles = getSampleStyleSheet()
        story = []

        # ── Header ──
        story.append(Paragraph(
            f"<para alignment='center'><font size='18'><b>{school}</b></font></para>",
            styles["Title"]
        ))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"<para alignment='center'><font size='14'><b>{title}</b></font></para>",
            styles["Heading1"]
        ))
        story.append(Spacer(1, 4))
        header_info = (
            f"<para alignment='center'><font size='10'>"
            f"Disciplina: {subject} | {grade} | Professor(a): {teacher}<br/>"
            f"Data: ___/___/______ | Valor: {sum(q.get('points', 2) for q in questions):.0f} pontos"
            f"</font></para>"
        )
        story.append(Paragraph(header_info, styles["Normal"]))
        story.append(Spacer(1, 10))

        # ── Student Info ──
        story.append(Paragraph(
            "<para><font size='11'>Aluno(a): ___________________________________________ Nº ____ Turma: _______</font></para>",
            styles["Normal"]
        ))
        story.append(Spacer(1, 16))

        # ── Questions ──
        for i, q in enumerate(questions, 1):
            q["number"] = i
            story.extend(self._build_question(q, styles, include_drawings))
            story.append(Spacer(1, 12))

        # ── Answer Key (in a separate, appended section) ──
        if include_answer_key:
            story.append(PageBreak())
            story.append(Paragraph(
                "<para alignment='center'><font size='14' color='red'><b>GABARITO</b></font></para>",
                styles["Heading1"]
            ))
            story.append(Spacer(1, 8))
            for i, q in enumerate(questions, 1):
                answer = q.get("answer", "(resposta)")
                story.append(Paragraph(
                    f"<para><font size='10'><b>{i}.</b> {answer}</font></para>",
                    styles["Normal"]
                ))
                story.append(Spacer(1, 4))

        doc.build(story)
        size_kb = round(os.path.getsize(filepath) / 1024, 1)

        return {
            "success": True,
            "filepath": filepath,
            "filename": filename,
            "size_kb": size_kb,
            "question_count": len(questions),
            "total_points": sum(q.get("points", 2) for q in questions),
            "subject": subject,
            "grade": grade,
            "download_url": f"/api/documents/download/{filename}",
        }

    def _build_question(self, q: Dict, styles, include_drawings: bool) -> List:
        """Build a single question block."""
        elements = []
        num = q["number"]
        text = q.get("text", "")
        points = q.get("points", 2)
        qtype = q.get("type", "arithmetic")
        figure = q.get("figure", "none")

        # Question header
        elements.append(Paragraph(
            f"<para><font size='11'><b>{num}.</b> {text} "
            f"<font color='gray'>({points:.0f} pts)</font></font></para>",
            styles["Normal"]
        ))

        # Multiple choice options
        if qtype == "multiple_choice" and q.get("options"):
            for opt in q["options"]:
                elements.append(Paragraph(
                    f"<para><font size='10'>( ) {opt}</font></para>",
                    styles["Normal"]
                ))

        # Draw figure if requested
        if include_drawings and figure != "none":
            drawing = self._create_figure(figure, q.get("figure_params", {}))
            if drawing:
                elements.append(Spacer(1, 6))
                elements.append(drawing)
                elements.append(Spacer(1, 6))

        # Space for essay/manual answer
        if qtype == "essay":
            elements.append(Spacer(1, 40))
            elements.append(Paragraph(
                "<para><font size='10' color='gray'>_____________________________________________________________________________</font></para>",
                styles["Normal"]
            ))
            elements.append(Spacer(1, 20))

        return elements

    def _create_figure(self, figure_type: str, params: Dict) -> Optional[Drawing]:
        """Create a geometric figure or graph drawing."""
        width = params.get("width", 200)
        height = params.get("height", 150)
        d = Drawing(width, height)

        if figure_type == "triangle":
            self._draw_triangle(d, params)
        elif figure_type == "rectangle":
            self._draw_rectangle(d, params)
        elif figure_type == "circle":
            self._draw_circle(d, params)
        elif figure_type == "graph":
            self._draw_graph(d, params)
        elif figure_type == "number_line":
            self._draw_number_line(d, params)
        elif figure_type == "coordinate_plane":
            self._draw_coordinate_plane(d, params)
        elif figure_type == "bar_chart":
            self._draw_bar_chart(d, params)
        elif figure_type == "pie_chart":
            self._draw_pie_chart(d, params)

        return d

    def _draw_triangle(self, d: Drawing, params: Dict):
        """Draw a triangle with labeled sides."""
        base = params.get("base", 120)
        h = params.get("height", 100)
        color = HexColor(params.get("color", "#4A90D9"))
        x0 = 40
        y0 = 20

        d.add(Line(x0, y0, x0 + base, y0, strokeColor=color, strokeWidth=2))
        d.add(Line(x0, y0, x0 + base // 2, y0 + h, strokeColor=color, strokeWidth=2))
        d.add(Line(x0 + base // 2, y0 + h, x0 + base, y0, strokeColor=color, strokeWidth=2))

        # Labels
        d.add(String(x0 + base // 2 - 10, y0 - 15, f"base = {base}cm",
                     fontSize=9, fillColor=HexColor("#666666")))
        d.add(String(x0 + base // 2 + 5, y0 + h // 2, f"h = {h}cm",
                     fontSize=9, fillColor=HexColor("#666666")))

        # Right angle marker (if right triangle)
        if params.get("right_angle"):
            d.add(Rect(x0, y0, 10, 10, strokeColor=color, strokeWidth=1, fillColor=None))

    def _draw_rectangle(self, d: Drawing, params: Dict):
        """Draw a rectangle with dimensions."""
        w = params.get("width", 140)
        h = params.get("height", 80)
        color = HexColor(params.get("color", "#E74C3C"))
        x0 = 30
        y0 = 30

        d.add(Rect(x0, y0, w, h, strokeColor=color, strokeWidth=2, fillColor=HexColor("#FADBD8")))
        d.add(String(x0 + w // 2 - 20, y0 - 15, f"{w}cm", fontSize=9, fillColor=HexColor("#666666")))
        d.add(String(x0 + w + 5, y0 + h // 2, f"{h}cm", fontSize=9, fillColor=HexColor("#666666")))

    def _draw_circle(self, d: Drawing, params: Dict):
        """Draw a circle with radius label."""
        radius = params.get("radius", 50)
        color = HexColor(params.get("color", "#2ECC71"))
        cx = 100
        cy = 80

        d.add(Circle(cx, cy, radius, strokeColor=color, strokeWidth=2, fillColor=HexColor("#D5F5E3")))
        # Center point
        d.add(Circle(cx, cy, 2, strokeColor=black, fillColor=black))
        # Radius line
        d.add(Line(cx, cy, cx + radius, cy, strokeColor=HexColor("#666666"), strokeWidth=1))
        d.add(String(cx + radius // 2 - 15, cy - 15, f"r = {radius}cm",
                     fontSize=9, fillColor=HexColor("#666666")))
        # Diameter line
        d.add(Line(cx - radius, cy + 20, cx + radius, cy + 20,
                   strokeColor=HexColor("#AAAAAA"), strokeWidth=1, strokeDashArray=[4, 4]))
        d.add(String(cx - 10, cy + 25, f"d = {2*radius}cm",
                     fontSize=8, fillColor=HexColor("#999999")))

    def _draw_graph(self, d: Drawing, params: Dict):
        """Draw a function graph with axes."""
        color = HexColor(params.get("color", "#9B59B6"))
        func_type = params.get("function", "linear")  # linear, quadratic, sine

        # Axes
        d.add(Line(30, 75, 180, 75, strokeColor=black, strokeWidth=1.5))  # x-axis
        d.add(Line(100, 10, 100, 140, strokeColor=black, strokeWidth=1.5))  # y-axis

        # Labels
        d.add(String(175, 60, "x", fontSize=10, fillColor=black))
        d.add(String(105, 140, "y", fontSize=10, fillColor=black))
        d.add(String(95, 10, "O", fontSize=8, fillColor=black))

        # Grid lines
        for i in range(0, 150, 20):
            x = 30 + i
            y = 10 + i
            if x <= 180:
                d.add(Line(x, 10, x, 140, strokeColor=HexColor("#EEEEEE"), strokeWidth=0.5))
            if y <= 140:
                d.add(Line(30, y, 180, y, strokeColor=HexColor("#EEEEEE"), strokeWidth=0.5))

        # Function curve
        points = []
        for x in range(-70, 71, 2):
            if func_type == "linear":
                y = 0.5 * x
            elif func_type == "quadratic":
                y = 0.02 * x * x - 30
            elif func_type == "sine":
                y = 30 * math.sin(x * 0.05)
            else:
                y = 0.3 * x

            px = 100 + x
            py = 75 - y
            points.append((px, py))

        for i in range(len(points) - 1):
            if points[i][0] < 30 or points[i][0] > 180:
                continue
            if points[i+1][0] < 30 or points[i+1][0] > 180:
                continue
            d.add(Line(points[i][0], points[i][1],
                       points[i+1][0], points[i+1][1],
                       strokeColor=color, strokeWidth=2))

    def _draw_number_line(self, d: Drawing, params: Dict):
        """Draw a number line."""
        start = params.get("start", -5)
        end = params.get("end", 5)

        d.add(Line(20, 75, 280, 75, strokeColor=black, strokeWidth=1.5))
        # Arrow ends
        d.add(Line(280, 75, 275, 70, strokeColor=black, strokeWidth=1.5))
        d.add(Line(280, 75, 275, 80, strokeColor=black, strokeWidth=1.5))

        spacing = 240 / (end - start)
        for i in range(start, end + 1):
            x = 20 + (i - start) * spacing
            d.add(Line(x, 70, x, 80, strokeColor=black, strokeWidth=1))
            d.add(String(x - 6, 55, str(i), fontSize=8, fillColor=black))

    def _draw_coordinate_plane(self, d: Drawing, params: Dict):
        """Draw a cartesian coordinate plane."""
        size = params.get("size", 6)

        d.add(Line(150, 10, 150, 140, strokeColor=black, strokeWidth=1.5))  # y-axis
        d.add(Line(30, 75, 270, 75, strokeColor=black, strokeWidth=1.5))   # x-axis

        # Grid
        spacing = 240 / (size * 2)
        for i in range(-size, size + 1):
            x = 150 + i * spacing
            y = 75 + i * spacing
            if i != 0:
                d.add(Line(x, 10, x, 140, strokeColor=HexColor("#EEEEEE"), strokeWidth=0.5))
                d.add(Line(30, y, 270, y, strokeColor=HexColor("#EEEEEE"), strokeWidth=0.5))
                d.add(String(x - 4, 64, str(i), fontSize=7, fillColor=HexColor("#666666")))
                d.add(String(147, y - 4, str(i), fontSize=7, fillColor=HexColor("#666666")))

        d.add(String(265, 64, "x", fontSize=9, fillColor=black))
        d.add(String(153, 138, "y", fontSize=9, fillColor=black))

    def _draw_bar_chart(self, d: Drawing, params: Dict):
        """Draw a simple bar chart."""
        data = params.get("data", [30, 50, 20, 80, 45, 60])
        labels = params.get("labels", ["A", "B", "C", "D", "E", "F"])
        chart_color = HexColor(params.get("color", "#3498DB"))

        max_val = max(data) if data else 100
        bar_width = 140 / len(data)
        x0 = 30
        y0 = 20

        # Axes
        d.add(Line(x0, y0, x0 + 160, y0, strokeColor=black, strokeWidth=1.5))
        d.add(Line(x0, y0, x0, y0 + 110, strokeColor=black, strokeWidth=1.5))

        for i, (val, label) in enumerate(zip(data, labels)):
            bar_h = (val / max_val) * 100
            x = x0 + 10 + i * bar_width
            d.add(Rect(x, y0, bar_width - 4, bar_h,
                       fillColor=chart_color, strokeColor=chart_color, strokeWidth=1))
            d.add(String(x + 2, y0 - 12, label, fontSize=8, fillColor=black))

    def _draw_pie_chart(self, d: Drawing, params: Dict):
        """Draw a simple pie chart using reportlab's Pie."""
        data = params.get("data", [30, 25, 20, 15, 10])
        labels = params.get("labels", ["A", "B", "C", "D", "E"])
        colors = [HexColor(c) for c in params.get("colors", [
            "#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6"
        ])]

        pc = Pie()
        pc.x = 50
        pc.y = 30
        pc.width = 100
        pc.height = 100
        pc.data = data
        pc.labels = [f"{l} ({d}%)" for l, d in zip(labels, data)]
        pc.slices.strokeWidth = 0.5

        for i, (val, color) in enumerate(zip(data, colors)):
            if i < len(pc.slices):
                pc.slices[i].fillColor = color

        d.add(pc)

    # ─── Default Math Questions ─────────────────────────────

    def _default_math_questions(self) -> List[Dict]:
        """Generate default 4th grade math questions."""
        return [
            {
                "number": 1,
                "text": "João tem 245 figurinhas e ganhou mais 178 de seu primo. "
                       "Quantas figurinhas ele tem agora?",
                "type": "arithmetic",
                "figure": "none",
                "points": 2.0,
                "answer": "245 + 178 = 423 figurinhas"
            },
            {
                "number": 2,
                "text": "Observe o retângulo abaixo e calcule sua área:",
                "type": "geometry",
                "figure": "rectangle",
                "figure_params": {"width": 12, "height": 5, "color": "#4A90D9"},
                "points": 2.0,
                "answer": "Área = base × altura = 12 × 5 = 60 cm²"
            },
            {
                "number": 3,
                "text": "Maria comprou 3 dúzias de ovos. Quantos ovos ela comprou?",
                "type": "arithmetic",
                "figure": "none",
                "points": 1.5,
                "answer": "3 × 12 = 36 ovos"
            },
            {
                "number": 4,
                "text": "Qual é o valor de x na reta numérica abaixo?",
                "type": "arithmetic",
                "figure": "number_line",
                "figure_params": {"start": -3, "end": 3},
                "points": 2.0,
                "answer": "x = 2 (marcar na reta)"
            },
            {
                "number": 5,
                "text": "Observe o círculo abaixo. Se o raio mede 4cm, qual é o diâmetro?",
                "type": "geometry",
                "figure": "circle",
                "figure_params": {"radius": 40, "color": "#2ECC71"},
                "points": 1.5,
                "answer": "Diâmetro = 2 × raio = 2 × 4 = 8cm"
            },
            {
                "number": 6,
                "text": "Resolva as operações abaixo:",
                "type": "essay",
                "figure": "none",
                "points": 3.0,
                "options": [
                    "a) 234 + 567 = ______",
                    "b) 890 - 345 = ______",
                    "c) 12 × 8 = ______",
                    "d) 144 ÷ 12 = ______"
                ],
                "answer": "a) 801  b) 545  c) 96  d) 12"
            },
            {
                "number": 7,
                "text": "O gráfico abaixo mostra a quantidade de livros lidos por 5 alunos. "
                       "Qual aluno leu mais livros? Quantos livros no total?",
                "type": "graph",
                "figure": "bar_chart",
                "figure_params": {
                    "data": [5, 8, 3, 7, 6],
                    "labels": ["Ana", "Bia", "Carlos", "Davi", "Eva"],
                    "color": "#E67E22"
                },
                "points": 2.0,
                "answer": "Bia leu mais (8 livros). Total: 5+8+3+7+6 = 29 livros"
            },
            {
                "number": 8,
                "text": "Uma pista de corrida tem 400 metros de comprimento. "
                       "Se um atleta dá 5 voltas, quantos metros ele percorre?",
                "type": "arithmetic",
                "figure": "none",
                "points": 2.0,
                "answer": "5 × 400 = 2000 metros (2km)"
            },
        ]

    # ─── Generic Report / Relatório ─────────────────────────

    def generate_report(
        self,
        title: str = "Relatório",
        sections: Optional[List[Dict]] = None,
        filename: str = "",
        include_charts: bool = True,
    ) -> Dict[str, Any]:
        """Generate a generic report PDF."""
        if not _has_reportlab:
            return {"success": False, "error": "reportlab não instalado"}

        sections = sections or [
            {"heading": "Introdução", "content": "Este relatório foi gerado automaticamente pelo Mythos AI."},
            {"heading": "Resultados", "content": "Gráfico de resultados abaixo."},
        ]
        if not filename:
            filename = f"relatorio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        filepath = os.path.join(self.output_dir, "pdf", filename)
        doc = SimpleDocTemplate(filepath, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph(f"<para alignment='center'><b>{title}</b></para>", styles["Title"]))
        story.append(Spacer(1, 8))
        story.append(Paragraph(
            f"<para alignment='center'>Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}</para>",
            styles["Normal"]
        ))
        story.append(Spacer(1, 16))

        for sec in sections:
            story.append(Paragraph(sec.get("heading", ""), styles["Heading1"]))
            story.append(Paragraph(sec.get("content", ""), styles["Normal"]))
            story.append(Spacer(1, 8))

            if include_charts and sec.get("chart_data"):
                d = self._create_figure(sec.get("chart_type", "bar_chart"), sec["chart_data"])
                if d:
                    story.append(d)
                    story.append(Spacer(1, 8))

        doc.build(story)
        return {
            "success": True,
            "filepath": filepath,
            "filename": filename,
            "size_kb": round(os.path.getsize(filepath) / 1024, 1),
            "download_url": f"/api/documents/download/{filename}",
            "sections": len(sections),
        }

    # ─── Certificate / Certificado ──────────────────────────

    def generate_certificate(
        self,
        student_name: str = "Aluno(a)",
        course_name: str = "Curso de Matemática",
        date: str = "",
        filename: str = "",
    ) -> Dict[str, Any]:
        """Generate a certificate PDF."""
        if not _has_reportlab:
            return {"success": False, "error": "reportlab não instalado"}

        if not date:
            date = datetime.now().strftime("%d de %B de %Y")
        if not filename:
            filename = f"certificado_{student_name.lower().replace(' ', '_')}.pdf"

        filepath = os.path.join(self.output_dir, "pdf", filename)
        c = canvas.Canvas(filepath, pagesize=A4)

        # Border
        c.setStrokeColor(HexColor("#2C3E50"))
        c.setLineWidth(3)
        c.rect(20, 20, A4_WIDTH - 40, A4_HEIGHT - 40)
        c.setStrokeColor(HexColor("#3498DB"))
        c.setLineWidth(1)
        c.rect(25, 25, A4_WIDTH - 50, A4_HEIGHT - 50)

        # Decorative top line
        c.setStrokeColor(HexColor("#E74C3C"))
        c.setLineWidth(4)
        c.line(100, A4_HEIGHT - 80, A4_WIDTH - 100, A4_HEIGHT - 80)

        # Title
        c.setFont("Helvetica-Bold", 28)
        c.setFillColor(HexColor("#2C3E50"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 140, "CERTIFICADO")

        # Body
        c.setFont("Helvetica", 14)
        c.setFillColor(HexColor("#34495E"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 200,
                            "Certificamos que")

        c.setFont("Helvetica-Bold", 22)
        c.setFillColor(HexColor("#E74C3C"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 250, student_name)

        c.setFont("Helvetica", 14)
        c.setFillColor(HexColor("#34495E"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 290,
                            f"concluíu com êxito o(a)")

        c.setFont("Helvetica-Bold", 16)
        c.setFillColor(HexColor("#2980B9"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 330, course_name)

        c.setFont("Helvetica", 12)
        c.setFillColor(HexColor("#7F8C8D"))
        c.drawCentredString(A4_WIDTH / 2, A4_HEIGHT - 380, f"Em {date}")

        # Decorative bottom line
        c.setStrokeColor(HexColor("#E74C3C"))
        c.setLineWidth(4)
        c.line(100, 150, A4_WIDTH - 100, 150)

        c.save()
        return {
            "success": True,
            "filepath": filepath,
            "filename": filename,
            "size_kb": round(os.path.getsize(filepath) / 1024, 1),
            "download_url": f"/api/documents/download/{filename}",
        }

    # ─── List generated documents ──────────────────────────

    def list_documents(self, doc_type: str = "all") -> List[Dict]:
        """List all generated documents."""
        docs = []
        dirs = []
        if doc_type in ("all", "pdf"):
            dirs.append(("pdf", os.path.join(self.output_dir, "pdf")))
        if doc_type in ("all", "docx"):
            dirs.append(("docx", os.path.join(self.output_dir, "docx")))
        if doc_type in ("all", "bundles"):
            dirs.append(("bundles", os.path.join(self.output_dir, "bundles")))

        for dtype, dpath in dirs:
            if os.path.exists(dpath):
                for f in sorted(os.listdir(dpath), key=lambda x: os.path.getmtime(os.path.join(dpath, x)), reverse=True):
                    fp = os.path.join(dpath, f)
                    docs.append({
                        "name": f,
                        "type": dtype,
                        "size_kb": round(os.path.getsize(fp) / 1024, 1),
                        "modified": os.path.getmtime(fp),
                        "download_url": f"/api/documents/download/{f}",
                    })
        return docs


# ═══════════════════════════════════════════════════════════════
#  DOCX GENERATOR (Word)
# ═══════════════════════════════════════════════════════════════

class DOCXGenerator:
    """Generate Word documents (.docx) for school tests and reports."""

    def __init__(self):
        self.output_dir = os.path.join(DOCUMENTS_DIR, "docx")
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_school_test(
        self,
        title: str = "Prova de Matemática",
        subject: str = "Matemática",
        grade: str = "4ª Série",
        teacher: str = "Professor(a)",
        school: str = "Escola do Futuro",
        questions: Optional[List[Dict]] = None,
        filename: str = "",
    ) -> Dict[str, Any]:
        """Generate a school test in DOCX format."""
        if not _has_docx:
            return {"success": False, "error": "python-docx não instalado. pip install python-docx"}

        questions = questions or PDFGenerator()._default_math_questions()
        if not filename:
            filename = f"prova_{subject.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"

        filepath = os.path.join(self.output_dir, filename)
        doc = Document()

        # ── Page margins ──
        for section in doc.sections:
            section.top_margin = Cm(2)
            section.bottom_margin = Cm(2)
            section.left_margin = Cm(2.5)
            section.right_margin = Cm(2.5)

        # ── Title ──
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(school)
        run.bold = True
        run.font.size = Pt(18)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(14)

        # ── Info ──
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"Disciplina: {subject} | {grade} | Professor(a): {teacher}")
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        total = sum(q.get("points", 2) for q in questions)
        run = p.add_run(f"Data: ___/___/______ | Valor: {total:.0f} pontos")
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

        doc.add_paragraph()

        # ── Student info ──
        p = doc.add_paragraph()
        run = p.add_run("Aluno(a): _________________________________ Nº ____ Turma: _______")
        run.font.size = Pt(11)
        doc.add_paragraph()

        # ── Questions ──
        for i, q in enumerate(questions, 1):
            p = doc.add_paragraph()
            run = p.add_run(f"{i}. {q['text']} ({q.get('points', 2):.0f} pts)")
            run.bold = True
            run.font.size = Pt(11)

            if q.get("type") == "multiple_choice" and q.get("options"):
                for opt in q["options"]:
                    p = doc.add_paragraph()
                    run = p.add_run(f"( ) {opt}")
                    run.font.size = Pt(10)

            if q.get("type") == "essay":
                doc.add_paragraph()
                for _ in range(4):
                    p = doc.add_paragraph()
                    run = p.add_run("_" * 80)
                    run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
                    run.font.size = Pt(8)

            doc.add_paragraph()

        # ── Answer Key ──
        doc.add_page_break()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run("GABARITO")
        run.bold = True
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0xE7, 0x4C, 0x3C)

        for i, q in enumerate(questions, 1):
            p = doc.add_paragraph()
            run = p.add_run(f"{i}. {q.get('answer', '(resposta)')}")
            run.font.size = Pt(10)

        doc.save(filepath)
        return {
            "success": True,
            "filepath": filepath,
            "filename": filename,
            "size_kb": round(os.path.getsize(filepath) / 1024, 1),
            "download_url": f"/api/documents/download/{filename}",
        }


# ═══════════════════════════════════════════════════════════════
#  BUNDLE / ZIP DOWNLOAD
# ═══════════════════════════════════════════════════════════════

class BundleManager:
    """Create downloadable ZIP bundles of files from the dashboard."""

    def __init__(self) -> None:
        self.output_dir = os.path.join(DOCUMENTS_DIR, "bundles")
        os.makedirs(self.output_dir, exist_ok=True)

    def create_bundle(
        self,
        files: List[Dict[str, str]],
        bundle_name: str = "",
    ) -> Dict[str, Any]:
        """
        Create a ZIP bundle from a list of files.

        Each file dict: {"path": "/absolute/path/to/file.ext", "name": "display_name.ext"}
        """
        if not bundle_name:
            bundle_name = f"bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"

        if not bundle_name.endswith(".zip"):
            bundle_name += ".zip"

        filepath = os.path.join(self.output_dir, bundle_name)

        total_size = 0
        file_count = 0
        errors = []

        with zipfile.ZipFile(filepath, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                fpath = f.get("path", "")
                fname = f.get("name", os.path.basename(fpath))

                if not os.path.exists(fpath):
                    errors.append(f"Arquivo não encontrado: {fpath}")
                    continue

                try:
                    zf.write(fpath, fname)
                    total_size += os.path.getsize(fpath)
                    file_count += 1
                except Exception as e:
                    errors.append(f"Erro ao adicionar {fname}: {str(e)}")

        if file_count == 0:
            return {"success": False, "error": "Nenhum arquivo válido para empacotar", "errors": errors}

        size_kb = round(os.path.getsize(filepath) / 1024, 1)
        return {
            "success": True,
            "filepath": filepath,
            "filename": bundle_name,
            "size_kb": size_kb,
            "file_count": file_count,
            "errors": errors[:5],
            "download_url": f"/api/documents/download/{bundle_name}",
        }

    def create_dashboard_bundle(self) -> Dict[str, Any]:
        """Create a bundle with all dashboard-related files."""
        files = []

        # Collect PDFs
        pdf_dir = os.path.join(DOCUMENTS_DIR, "pdf")
        if os.path.exists(pdf_dir):
            for f in os.listdir(pdf_dir):
                files.append({
                    "path": os.path.join(pdf_dir, f),
                    "name": f"pdf/{f}",
                })

        # Collect DOCX files
        docx_dir = os.path.join(DOCUMENTS_DIR, "docx")
        if os.path.exists(docx_dir):
            for f in os.listdir(docx_dir):
                files.append({
                    "path": os.path.join(docx_dir, f),
                    "name": f"docx/{f}",
                })

        # Collect workspace artifacts
        output_dir = os.path.join(config.WORKSPACE_DIR, "output")
        if os.path.exists(output_dir):
            for root, dirs, fnames in os.walk(output_dir):
                for f in fnames:
                    fpath = os.path.join(root, f)
                    rel = os.path.relpath(fpath, config.WORKSPACE_DIR)
                    files.append({"path": fpath, "name": f"workspace/{rel}"})

        # Collect workspace scripts
        ws_dir = config.WORKSPACE_DIR
        if os.path.exists(ws_dir):
            for f in os.listdir(ws_dir):
                if f.endswith(".py") and not f.startswith("_"):
                    fpath = os.path.join(ws_dir, f)
                    files.append({"path": fpath, "name": f"scripts/{f}"})

        return self.create_bundle(
            files,
            bundle_name=f"mythos_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
        )

    def list_bundles(self) -> List[Dict]:
        """List all created bundles."""
        bundles = []
        if os.path.exists(self.output_dir):
            for f in sorted(os.listdir(self.output_dir), key=lambda x: os.path.getmtime(os.path.join(self.output_dir, x)), reverse=True):
                fp = os.path.join(self.output_dir, f)
                bundles.append({
                    "name": f,
                    "size_kb": round(os.path.getsize(fp) / 1024, 1),
                    "modified": os.path.getmtime(fp),
                    "download_url": f"/api/documents/download/{f}",
                })
        return bundles


# ─── Singleton ────────────────────────────────────────────────
pdf_generator = PDFGenerator()
docx_generator = DOCXGenerator()
bundle_manager = BundleManager()


# ─── Tool Functions ──────────────────────────────────────────

def generate_prova_escolar(
    subject: str = "Matemática",
    grade: str = "4ª Série - Ensino Fundamental",
    school: str = "Escola do Futuro",
    teacher: str = "Professor(a)",
    title: str = "",
    include_drawings: bool = True,
    format: str = "pdf",
    custom_questions: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gera uma prova escolar completa com figuras geométricas, gráficos e desenhos.

    Args:
        subject: Disciplina (Matemática, Português, etc.)
        grade: Série/Ano
        school: Nome da escola
        teacher: Nome do professor
        title: Título personalizado da prova
        include_drawings: Incluir figuras e desenhos
        format: "pdf" ou "docx"
        custom_questions: JSON com perguntas personalizadas (opcional)
    """
    if not title:
        title = f"Prova de {subject}"

    questions = None
    if custom_questions:
        try:
            questions = json.loads(custom_questions) if isinstance(custom_questions, str) else custom_questions
        except (json.JSONDecodeError, TypeError):
            logger.warning("except (json.JSONDecodeError, TypeError) suppressed", exc_info=True)

    if format == "docx":
        return docx_generator.generate_school_test(
            title=title, subject=subject, grade=grade,
            teacher=teacher, school=school, questions=questions,
        )
    else:
        result = pdf_generator.generate_school_test(
            title=title, subject=subject, grade=grade,
            teacher=teacher, school=school, questions=questions,
            include_drawings=include_drawings,
        )
        return result


def generate_relatorio(
    title: str = "Relatório",
    sections: Optional[List[Dict]] = None,
    include_charts: bool = True,
) -> Dict[str, Any]:
    """Gera um relatório PDF com gráficos e seções."""
    return pdf_generator.generate_report(
        title=title, sections=sections, include_charts=include_charts
    )


def generate_certificado(
    student_name: str = "Aluno(a)",
    course_name: str = "Curso",
    date: str = "",
) -> Dict[str, Any]:
    """Gera um certificado em PDF."""
    return pdf_generator.generate_certificate(
        student_name=student_name, course_name=course_name, date=date
    )


def download_dashboard_bundle() -> Dict[str, Any]:
    """Empacota todos os arquivos da dashboard para download."""
    return bundle_manager.create_dashboard_bundle()


# ─── English aliases ──────────────────────────────────────────
generate_school_test = generate_prova_escolar
generate_report = generate_relatorio
generate_certificate = generate_certificado


def list_documents(doc_type: str = "all") -> Dict[str, Any]:
    """Lista todos os documentos gerados."""
    # PDFGenerator.list_documents() already handles pdf, docx, and bundle directories
    items = pdf_generator.list_documents(doc_type)
    # Count by type
    pdf_count = sum(1 for d in items if d.get("type") == "pdf")
    docx_count = sum(1 for d in items if d.get("type") == "docx")
    bundle_count = sum(1 for d in items if d.get("type") == "bundles")
    return {
        "success": True,
        "documents": items,
        "pdf_count": pdf_count,
        "docx_count": docx_count,
        "bundle_count": bundle_count,
    }