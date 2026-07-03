import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool


@dataclass
class Mission:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    description: str = ""
    status: str = "pending"  # pending, active, completed, failed, paused
    priority: int = 5
    steps: List[Dict] = field(default_factory=list)
    current_step: int = 0
    assigned_agents: List[str] = field(default_factory=list)
    results: Dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: float = 0
    parent_mission: str = ""
    sub_missions: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class PlanStep:
    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent: str = ""
    action: str = ""
    params: Dict = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    parallel: bool = False
    status: str = "pending"
    result: Dict = field(default_factory=dict)
    retry_count: int = 0
    max_retries: int = 3


class PlannerAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Planejador",
            role="Arquiteto de Missões com IA",
            description="Planeja missões complexas com raciocínio LLM, decomõe em etapas, cria roadmaps, gerencia dependências"
        )
        self.capabilities = [
            "mission_planning", "task_decomposition", "roadmap_creation",
            "dependency_management", "resource_allocation", "timeline_estimation",
            "school_planning", "project_planning", "sprint_planning"
        ]
        self.missions_file = os.path.join(config.DATA_DIR, "missions.json")
        self.missions: Dict[str, Mission] = {}
        self.templates = self._load_templates()
        self._load_missions()

    def _load_templates(self) -> Dict:
        return {
            "website": {
                "name": "Criação de Website",
                "steps": [
                    {"agent": "Planejador", "action": "analyze_requirements", "params": {}},
                    {"agent": "Criador", "action": "create_design", "params": {"type": "website"}},
                    {"agent": "Codificador", "action": "build_frontend", "params": {}},
                    {"agent": "Codificador", "action": "build_backend", "params": {}},
                    {"agent": "Planejador", "action": "validate_and_deploy", "params": {}},
                ]
            },
            "school_plan": {
                "name": "Planejamento Escolar",
                "steps": [
                    {"agent": "Planejador", "action": "analyze_curriculum", "params": {}},
                    {"agent": "Criador", "action": "create_schedule", "params": {}},
                    {"agent": "Criador", "action": "create_materials", "params": {}},
                    {"agent": "Planejador", "action": "generate_reports", "params": {}},
                ]
            },
            "clone_media": {
                "name": "Clonagem de Mídia",
                "steps": [
                    {"agent": "Planejador", "action": "analyze_source", "params": {}},
                    {"agent": "Clonador", "action": "extract_media", "params": {}},
                    {"agent": "Clonador", "action": "download_and_organize", "params": {}},
                    {"agent": "Planejador", "action": "verify_completeness", "params": {}},
                ]
            },
            "research_project": {
                "name": "Projeto de Pesquisa",
                "steps": [
                    {"agent": "Planejador", "action": "define_scope", "params": {}},
                    {"agent": "WebScraper", "action": "deep_research", "params": {}},
                    {"agent": "Aprendiz", "action": "synthesize_knowledge", "params": {}},
                    {"agent": "Codificador", "action": "create_deliverable", "params": {}},
                    {"agent": "Planejador", "action": "final_review", "params": {}},
                ]
            },
            "automation": {
                "name": "Automação Completa",
                "steps": [
                    {"agent": "Planejador", "action": "analyze_workflow", "params": {}},
                    {"agent": "Codificador", "action": "create_scripts", "params": {}},
                    {"agent": "Codificador", "action": "test_automation", "params": {}},
                    {"agent": "Planejador", "action": "deploy_monitor", "params": {}},
                ]
            },
        }

    def _load_missions(self):
        if os.path.exists(self.missions_file):
            try:
                with open(self.missions_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for m_id, m_data in data.items():
                        self.missions[m_id] = Mission(**m_data)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self.missions_file + ".corrupted"
                try:
                    os.replace(self.missions_file, corrupted)
                except OSError:
                    pass
                logger.warning("Missoes corrompidas em %s: %s. Renomeado para %s.", self.missions_file, e, corrupted)

    def _save_missions(self):
        try:
            data = {m_id: m.to_dict() for m_id, m in self.missions.items()}
            tmp = self.missions_file + ".tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.missions_file)
        except Exception as e:
            logger.warning("Falha ao persistir missoes: %s", e)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "planning")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type == "mission_planning":
            return self._create_mission(description, params)
        elif task_type == "school_planning":
            return self._create_school_plan(description, params)
        elif task_type == "project_planning":
            return self._create_project_plan(description, params)
        elif task_type == "roadmap":
            return self._create_roadmap(description, params)
        elif task_type == "decompose":
            return self._decompose_task(description, params)
        elif task_type == "execute_mission":
            return self._execute_mission(params.get("mission_id", ""))
        elif task_type == "get_missions":
            return self._get_missions(params)
        else:
            return self._create_mission(description, params)

    def _create_mission(self, description: str, params: dict) -> dict:
        # Use LLM to create an intelligent mission plan
        plan = self.think_json(
            f"Create a detailed mission plan for this task. Return JSON with: name, steps (list of agent/action/description), priority, estimated_time.\n"
            f"Task: {description}\nAvailable agents: Codificador, Criador, Clonador, Aprendiz, WebScraper, Analisador, Evolver, MediaAgent, Planejador\n"
            f"Params: {json.dumps(params, ensure_ascii=False)[:500]}",
            context="Plan structured missions with clear agent assignments and dependencies."
        )

        if plan and isinstance(plan, dict) and plan.get("steps"):
            # Use LLM-generated plan
            mission = Mission(
                name=plan.get("name", params.get("name", f"Missão: {description[:50]}")),
                description=description,
                priority=plan.get("priority", params.get("priority", 5)),
                metadata={**params, "llm_plan": True}
            )
            for i, step_data in enumerate(plan["steps"]):
                step = PlanStep(
                    agent=step_data.get("agent", "Codificador"),
                    action=step_data.get("action", "general"),
                    description=step_data.get("description", description),
                    params=step_data.get("params", {}),
                    depends_on=step_data.get("depends_on", []),
                )
                mission.steps.append(step.__dict__)
        else:
            # Fallback to template-based plan
            template_name = params.get("template", "custom")
            template = self.templates.get(template_name, self.templates["research_project"])

            mission = Mission(
                name=params.get("name", template["name"]),
                description=description,
                priority=params.get("priority", 5),
                metadata=params
            )
            for i, step_data in enumerate(template["steps"]):
                step = PlanStep(
                    agent=step_data["agent"],
                    action=step_data["action"],
                    params={**step_data.get("params", {}), **params},
                    depends_on=[template["steps"][j]["agent"] for j in range(i) if not step_data.get("parallel", False)]
                )
                mission.steps.append(step.__dict__)

        self.missions[mission.id] = mission
        self._save_missions()

        return {
            "success": True,
            "mission_id": mission.id,
            "mission": mission.to_dict(),
            "message": f"Missão '{mission.name}' criada com {len(mission.steps)} etapas"
        }

    def _create_school_plan(self, description: str, params: dict) -> dict:
        school_name = params.get("school_name", "Escola do Futuro")
        grade = params.get("grade", "Ensino Fundamental")
        subjects = params.get("subjects", [
            "Matemática", "Português", "Ciências", "História",
            "Geografia", "Artes", "Inglês", "Educação Física"
        ])
        weeks = params.get("weeks", 4)

        plan = {
            "school_name": school_name,
            "grade": grade,
            "subjects": subjects,
            "weeks": weeks,
            "schedule": self._generate_weekly_schedule(subjects, weeks),
            "objectives": self._generate_objectives(subjects),
            "resources": self._suggest_resources(subjects),
            "assessment_plan": self._create_assessment_plan(subjects)
        }

        filename = f"school_plan_{school_name.replace(' ', '_')}_{int(time.time())}.json"
        filepath = os.path.join(config.WORKSPACE_DIR, "output", "plans", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        call_tool("write_file", path=filepath, content=json.dumps(plan, ensure_ascii=False, indent=2))

        html_report = self._generate_school_plan_html(plan)
        html_file = filepath.replace(".json", ".html")
        call_tool("write_file", path=html_file, content=html_report)

        return {
            "success": True,
            "plan": plan,
            "json_file": filepath,
            "html_file": html_file,
            "visual_url": f"/output/plans/{os.path.basename(html_file)}",
            "message": f"Planejamento escolar completo gerado para {school_name} - {grade}"
        }

    def _generate_weekly_schedule(self, subjects: List[str], weeks: int) -> Dict:
        schedule = {}
        times = ["07:30-08:20", "08:20-09:10", "09:30-10:20", "10:20-11:10", "13:30-14:20", "14:20-15:10"]
        days = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta"]

        for week in range(1, weeks + 1):
            week_key = f"Semana {week}"
            schedule[week_key] = {}
            for day_idx, day in enumerate(days):
                schedule[week_key][day] = {}
                for time_idx, time_slot in enumerate(times):
                    subj_idx = (day_idx * len(times) + time_idx + week) % len(subjects)
                    schedule[week_key][day][time_slot] = subjects[subj_idx]

        return schedule

    def _generate_objectives(self, subjects: List[str]) -> Dict:
        objectives = {}
        for subj in subjects:
            objectives[subj] = [
                f"Compreender conceitos fundamentais de {subj}",
                f"Aplicar conhecimentos de {subj} em situações práticas",
                f"Desenvolver pensamento crítico através de {subj}",
                f"Criar projetos integradores envolvendo {subj}"
            ]
        return objectives

    def _suggest_resources(self, subjects: List[str]) -> Dict:
        resources = {
            "Matemática": ["Khan Academy", "GeoGebra", "Desmos", "Livros didáticos PNLD"],
            "Português": ["Gramática normativa", "Obras literárias PNLD", "Redação Enem"],
            "Ciências": ["PhET Simulations", "NASA Education", "Experimentos caseiros"],
            "História": ["Arquivo Nacional", "Museus virtuais", "Documentários"],
            "Geografia": ["Google Earth", "IBGE", "Mapas interativos"],
            "Artes": ["Museus virtuais", "Tutoriais YouTube", "Materiais recicláveis"],
            "Inglês": ["Duolingo", "BBC Learning English", "TED Talks"],
            "Educação Física": ["Alongamentos", "Jogos cooperativos", "Circuito funcional"]
        }
        return {s: resources.get(s, ["Recursos gerais"]) for s in subjects}

    def _create_assessment_plan(self, subjects: List[str]) -> Dict:
        return {
            "formative": ["Observação contínua", "Exercícios em classe", "Participação"],
            "summative": ["Provas bimestrais", "Projetos integradores", "Portfólio"],
            "frequency": "Bimestral",
            "criteria": {s: ["Conhecimento", "Aplicação", "Comunicação", "Autonomia"] for s in subjects}
        }

    def _generate_school_plan_html(self, plan: Dict) -> str:
        subjects = plan["subjects"]
        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD", "#F7DC6F", "#BB8FCE"]

        subject_cards = ""
        for i, subj in enumerate(subjects):
            color = colors[i % len(colors)]
            obj = plan["objectives"].get(subj, [])
            res = plan["resources"].get(subj, [])
            subject_cards += f"""
            <div class="subject-card" style="border-left-color: {color};">
                <h3>{subj}</h3>
                <div class="objectives">
                    <h4>Objetivos:</h4>
                    <ul>{''.join(f'<li>{o}</li>' for o in obj)}</ul>
                </div>
                <div class="resources">
                    <h4>Recursos:</h4>
                    <ul>{''.join(f'<li>{r}</li>' for r in res)}</ul>
                </div>
            </div>"""

        schedule_html = ""
        for week, days in plan["schedule"].items():
            schedule_html += f"<h4>{week}</h4><table><tr><th>Horário</th>"
            for day in ["Segunda", "Terça", "Quarta", "Quinta", "Sexta"]:
                schedule_html += f"<th>{day}</th>"
            schedule_html += "</tr>"
            times = ["07:30-08:20", "08:20-09:10", "09:30-10:20", "10:20-11:10", "13:30-14:20", "14:20-15:10"]
            for time_slot in times:
                schedule_html += f"<tr><td>{time_slot}</td>"
                for day in ["Segunda", "Terça", "Quarta", "Quinta", "Sexta"]:
                    subj = days.get(day, {}).get(time_slot, "-")
                    schedule_html += f"<td>{subj}</td>"
                schedule_html += "</tr>"
            schedule_html += "</table>"

        return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Planejamento Escolar - {plan['school_name']}</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Segoe UI',sans-serif;background:linear-gradient(135deg,#0f0c29 0%,#302b63 50%,#24243e 100%);min-height:100vh;color:#fff;padding:40px 20px}}
.container{{max-width:1200px;margin:0 auto}}
header{{text-align:center;margin-bottom:50px}}
h1{{font-size:3em;background:linear-gradient(45deg,#f093fb,#f5576c);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
h2{{color:#f5576c;margin:30px 0 20px}}
h3{{color:#4ECDC4}}
h4{{color:#FFEAA7}}
.subjects-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;margin:40px 0}}
.subject-card{{background:rgba(255,255,255,0.08);border-radius:15px;padding:25px;border-left:5px solid;backdrop-filter:blur(10px)}}
.subject-card h3{{margin-bottom:15px}}
.objectives ul, .resources ul{{margin-top:10px;padding-left:20px;color:rgba(255,255,255,0.8)}}
table{{width:100%;border-collapse:collapse;background:rgba(255,255,255,0.05);border-radius:15px;overflow:hidden;margin-bottom:30px}}
th,td{{padding:12px;text-align:left;border-bottom:1px solid rgba(255,255,255,0.1)}}
th{{background:rgba(255,255,255,0.1);color:#f5576c}}
tr:hover{{background:rgba(255,255,255,0.05)}}
.assessment{{background:rgba(255,255,255,0.08);border-radius:15px;padding:25px;margin-top:30px}}
.stat-card{{background:rgba(255,255,255,0.08);border-radius:15px;padding:20px;text-align:center}}
.stats-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:20px;margin:30px 0}}
.stat-num{{font-size:2.5em;font-weight:800;color:#4ECDC4}}
</style>
</head>
<body>
<div class="container">
<header>
<h1> {plan['school_name']}</h1>
<p>{plan['grade']} - {plan['weeks']} Semanas | Gerado por IA Mythos</p>
</header>
<div class="stats-grid">
<div class="stat-card"><div class="stat-num">{len(subjects)}</div><div>Matérias</div></div>
<div class="stat-card"><div class="stat-num">{plan['weeks']}</div><div>Semanas</div></div>
<div class="stat-card"><div class="stat-num">{len(subjects)*5}</div><div>Aulas/Semana</div></div>
<div class="stat-card"><div class="stat-num">200</div><div>Dias Letivos</div></div>
</div>
<h2> Matérias e Objetivos</h2>
<div class="subjects-grid">{subject_cards}</div>
<h2> Cronograma Semanal</h2>
{schedule_html}
<div class="assessment">
<h2> Plano de Avaliação</h2>
<p><strong>Formativa:</strong> {', '.join(plan['assessment_plan']['formative'])}</p>
<p><strong>Somativa:</strong> {', '.join(plan['assessment_plan']['summative'])}</p>
<p><strong>Frequência:</strong> {plan['assessment_plan']['frequency']}</p>
</div>
</div>
</body></html>"""

    def _create_project_plan(self, description: str, params: dict) -> dict:
        project_name = params.get("name", f"Projeto_{int(time.time())}")
        timeline = params.get("timeline_weeks", 4)
        team_size = params.get("team_size", 1)

        phases = [
            {"phase": 1, "name": "Descoberta e Planejamento", "duration": "Semana 1", "deliverables": ["Escopo definido", "Requisitos", "Arquitetura"]},
            {"phase": 2, "name": "Desenvolvimento Core", "duration": f"Semanas 2-{timeline-1}", "deliverables": ["Módulos principais", "APIs", "Banco de dados"]},
            {"phase": 3, "name": "Integração e Testes", "duration": f"Semana {timeline}", "deliverables": ["Testes", "Deploy", "Documentação"]},
        ]

        plan = {
            "project_name": project_name,
            "description": description,
            "timeline_weeks": timeline,
            "team_size": team_size,
            "phases": phases,
            "risks": ["Escopo creep", "Dependências externas", "Dívida técnica"],
            "success_criteria": ["Entrega no prazo", "Qualidade de código", "Testes passando"]
        }

        filepath = os.path.join(config.WORKSPACE_DIR, "output", "plans", f"project_{project_name}_{int(time.time())}.json")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        call_tool("write_file", path=filepath, content=json.dumps(plan, ensure_ascii=False, indent=2))

        return {"success": True, "plan": plan, "file": filepath}

    def _create_roadmap(self, description: str, params: dict) -> dict:
        months = params.get("months", 6)
        roadmap = {
            "vision": description,
            "months": [],
            "milestones": []
        }

        for m in range(1, months + 1):
            roadmap["months"].append({
                "month": m,
                "focus": f"Fase {m}: {['Fundação', 'Desenvolvimento', 'Expansão', 'Otimização', 'Escala', 'Maturidade'][min(m-1, 5)]}",
                "goals": [f"Objetivo {m}.1", f"Objetivo {m}.2", f"Objetivo {m}.3"]
            })

        return {"success": True, "roadmap": roadmap}

    def _decompose_task(self, description: str, params: dict) -> dict:
        tasks = []
        keywords = description.lower().split()

        if any(k in keywords for k in ["site", "website", "web"]):
            tasks = ["Design UI/UX", "Frontend HTML/CSS/JS", "Backend API", "Banco de dados", "Deploy"]
        elif any(k in keywords for k in ["app", "aplicativo", "mobile"]):
            tasks = ["Design", "Frontend", "Backend", "Testes", "Publicação"]
        elif any(k in keywords for k in ["api", "backend"]):
            tasks = ["Design da API", "Models", "Controllers", "Auth", "Docs", "Testes"]
        else:
            tasks = ["Análise", "Design", "Implementação", "Testes", "Entrega"]

        return {
            "success": True,
            "subtasks": [{"id": i+1, "name": t, "status": "pending", "estimate": "2-4h"} for i, t in enumerate(tasks)]
        }

    def _execute_mission(self, mission_id: str) -> dict:
        mission = self.missions.get(mission_id)
        if not mission:
            return {"success": False, "error": "Missão não encontrada"}

        mission.status = "active"
        mission.updated_at = time.time()
        self._save_missions()

        results = []
        for step_data in mission.steps:
            step = PlanStep(**step_data)
            if self.on_status:
                self.on_status(f"Planejador executando: {step.agent} - {step.action}")

            agent = self.parent_orchestrator.agent_registry.get(step.agent)
            if agent:
                result = agent.receive_task({
                    "type": step.action,
                    "description": f"{step.action} para missão {mission.name}",
                    "params": step.params
                })
                step.status = "completed" if result.get("success") else "failed"
                step.result = result
                results.append({"step": step.step_id, "agent": step.agent, "result": result})
            else:
                step.status = "failed"
                step.result = {"error": f"Agente {step.agent} não encontrado"}

            mission.steps[mission.current_step] = step.__dict__
            mission.current_step += 1
            mission.updated_at = time.time()
            self._save_missions()

        mission.status = "completed" if all(s.get("status") == "completed" for s in mission.steps) else "failed"
        mission.completed_at = time.time()
        self._save_missions()

        return {"success": mission.status == "completed", "mission": mission.to_dict(), "results": results}

    def _get_missions(self, params: dict) -> dict:
        status_filter = params.get("status")
        missions = list(self.missions.values())
        if status_filter:
            missions = [m for m in missions if m.status == status_filter]
        return {"success": True, "missions": [m.to_dict() for m in missions]}

    def get_status(self) -> dict:
        base = super().get_status()
        base["active_missions"] = len([m for m in self.missions.values() if m.status == "active"])
        base["total_missions"] = len(self.missions)
        base["templates"] = list(self.templates.keys())
        return base