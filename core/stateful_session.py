"""
╔══════════════════════════════════════════════════════════════╗
║     STATEFUL SESSION MANAGER - Persistent AI Context        ║
╚══════════════════════════════════════════════════════════════╝

Gerenciador de sessões stateful inspirado no OpenAI Codex.

Características:
- Contexto persistente entre sessões (dias/semanas)
- O AI "lembra" do projeto, preferências e estilo do usuário
- Estado de workflow preservado (tarefas em andamento)
- Memória de decisões arquiteturais anteriores
- Histórico de ferramentas e comandos usados
- Adaptação incremental ao estilo do usuário

Diferencial:
Enquanto sistemas comuns resetam contexto a cada sessão,
este módulo mantém um "estado canônico" que persiste,
permitindo que a IA continue de onde parou.
"""

import os
import json
import time
import logging
import threading
import hashlib
from typing import Optional, Dict, List, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

try:
    from core import config
    DATA_DIR = config.DATA_DIR if hasattr(config, 'DATA_DIR') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


@dataclass
class ProjectContext:
    """Contexto de um projeto específico."""
    project_id: str = ""
    name: str = ""
    description: str = ""
    language: str = ""
    framework: str = ""
    last_active: float = field(default_factory=time.time)
    session_count: int = 0
    total_interactions: int = 0
    decisions: List[Dict] = field(default_factory=list)
    preferences: Dict[str, Any] = field(default_factory=dict)
    active_tasks: List[str] = field(default_factory=list)
    completed_tasks: List[str] = field(default_factory=list)
    known_patterns: List[str] = field(default_factory=list)
    recent_files: List[str] = field(default_factory=list)
    architecture_notes: str = ""


@dataclass
class UserPreferences:
    """Preferências aprendidas do usuário."""
    preferred_language: str = ""
    preferred_framework: str = ""
    coding_style: str = "default"  # concise, detailed, example-heavy
    response_style: str = "balanced"  # technical, explanatory, practical
    detail_level: str = "normal"  # low, normal, high
    show_examples: bool = True
    show_alternatives: bool = False
    auto_suggest: bool = True
    communication_tone: str = "professional"  # casual, professional, enthusiastic
    learned_patterns: List[str] = field(default_factory=list)
    frequently_used_tools: List[str] = field(default_factory=list)
    avoided_topics: List[str] = field(default_factory=list)


@dataclass
class WorkflowState:
    """Estado atual de um workflow em andamento."""
    workflow_id: str = ""
    description: str = ""
    current_step: int = 0
    total_steps: int = 0
    steps: List[Dict] = field(default_factory=list)
    results: List[Any] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    status: str = "active"  # active | paused | completed | failed
    metadata: Dict = field(default_factory=dict)


class StatefulSessionManager:
    """
    Gerenciador de sessões stateful.
    
    Mantém um "estado canônico" que:
    - Persiste entre sessões (salvo em disco)
    - Inclui contexto do projeto, preferências e workflows
    - Adapta o comportamento da IA incrementalmente
    - Permite continuidade real entre dias de uso
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        
        # Diretórios de estado
        self._state_dir = os.path.join(DATA_DIR, "stateful_state")
        self._projects_dir = os.path.join(self._state_dir, "projects")
        self._workflows_dir = os.path.join(self._state_dir, "workflows")
        self._user_file = os.path.join(self._state_dir, "user_preferences.json")
        self._state_file = os.path.join(self._state_dir, "canonical_state.json")
        os.makedirs(self._projects_dir, exist_ok=True)
        os.makedirs(self._workflows_dir, exist_ok=True)
        
        # Estado em memória
        self.current_project: Optional[ProjectContext] = None
        self.preferences: UserPreferences = UserPreferences()
        self.active_workflows: Dict[str, WorkflowState] = {}
        self.completed_workflows: List[WorkflowState] = []
        self._projects: Dict[str, ProjectContext] = {}
        self._interaction_history: deque = deque(maxlen=100)
        self._tool_history: deque = deque(maxlen=200)
        
        # Estatísticas
        self._stats = {
            "total_sessions": 0,
            "total_interactions": 0,
            "active_projects": 0,
            "completed_workflows": 0,
            "total_decisions": 0,
            "learned_patterns": 0,
        }
        
        self._load_all()
        logger.info("Stateful Session Manager inicializado")

    # ─── Gerenciamento de Projetos ─────────────────

    def set_project(self, name: str, language: str = "", framework: str = "",
                   description: str = "") -> ProjectContext:
        """
        Define ou cria um projeto atual.
        A IA "lembra" deste projeto entre sessões.
        """
        with self._lock:
            project_id = f"proj_{hashlib.md5(name.encode()).hexdigest()[:12]}"
            
            if project_id in self._projects:
                project = self._projects[project_id]
                project.last_active = time.time()
                project.session_count += 1
            else:
                project = ProjectContext(
                    project_id=project_id,
                    name=name,
                    description=description,
                    language=language,
                    framework=framework,
                    session_count=1,
                )
                self._projects[project_id] = project
                self._stats["active_projects"] = len(self._projects)
            
            self.current_project = project
            self._save_project(project)
            self._save_state()
            
            logger.info("Projeto definido: %s (%s/%s)", name, language, framework)
            return project

    def get_project(self, project_id: str = "") -> Optional[ProjectContext]:
        """Retorna contexto do projeto."""
        if not project_id:
            return self.current_project
        return self._projects.get(project_id)

    def list_projects(self) -> List[Dict]:
        """Lista todos os projetos."""
        return [
            {
                "id": p.project_id,
                "name": p.name,
                "language": p.language,
                "framework": p.framework,
                "last_active": p.last_active,
                "session_count": p.session_count,
                "total_interactions": p.total_interactions,
            }
            for p in sorted(
                self._projects.values(),
                key=lambda x: x.last_active,
                reverse=True,
            )
        ]

    def record_decision(self, title: str, description: str,
                       alternatives: List[str] = None) -> None:
        """Registra uma decisão arquitetural ou técnica."""
        if not self.current_project:
            return
        
        with self._lock:
            decision = {
                "title": title,
                "description": description,
                "alternatives": alternatives or [],
                "timestamp": time.time(),
                "session": self.current_project.session_count,
            }
            self.current_project.decisions.append(decision)
            self._stats["total_decisions"] += 1
            self._save_project(self.current_project)

    def get_project_decisions(self) -> List[Dict]:
        """Retorna decisões do projeto atual."""
        if not self.current_project:
            return []
        return self.current_project.decisions[-20:]  # Últimas 20

    def add_project_note(self, note: str) -> None:
        """Adiciona nota arquitetural ao projeto."""
        if not self.current_project:
            return
        with self._lock:
            existing = self.current_project.architecture_notes
            timestamp = time.strftime("%Y-%m-%d %H:%M")
            new_note = f"\n[{timestamp}] {note}"
            self.current_project.architecture_notes = (existing + new_note)[:5000]
            self._save_project(self.current_project)

    def track_file(self, filepath: str) -> None:
        """Registra que um arquivo foi trabalhado."""
        if not self.current_project:
            return
        with self._lock:
            if filepath not in self.current_project.recent_files:
                self.current_project.recent_files.append(filepath)
            if len(self.current_project.recent_files) > 50:
                self.current_project.recent_files = self.current_project.recent_files[-50:]
            self._save_project(self.current_project)

    # ─── Gerenciamento de Workflows ────────────────

    def start_workflow(self, description: str, steps: List[Dict]) -> str:
        """
        Inicia um workflow com estado persistente.
        
        Args:
            description: Descrição do workflow
            steps: Lista de passos (cada passo é um dict com "description" e "action")
            
        Returns:
            workflow_id
        """
        with self._lock:
            wf_id = f"wf_{int(time.time())}_{hashlib.md5(description.encode()).hexdigest()[:8]}"
            
            workflow = WorkflowState(
                workflow_id=wf_id,
                description=description,
                total_steps=len(steps),
                steps=steps,
            )
            
            self.active_workflows[wf_id] = workflow
            self._save_workflow(workflow)
            
            logger.info("Workflow iniciado: %s (%d passos)", description[:60], len(steps))
            return wf_id

    def advance_workflow(self, workflow_id: str, result: Any = None) -> Optional[Dict]:
        """
        Avança para o próximo passo do workflow.
        
        Returns:
            Próximo passo ou None se completo
        """
        with self._lock:
            workflow = self.active_workflows.get(workflow_id)
            if not workflow:
                logger.warning("Workflow não encontrado: %s", workflow_id)
                return None
            
            # Registrar resultado do passo atual
            if result is not None:
                workflow.results.append(result)
            
            # Avançar
            workflow.current_step += 1
            workflow.last_active = time.time()
            
            # Verificar se completou
            if workflow.current_step >= workflow.total_steps:
                workflow.status = "completed"
                self.completed_workflows.append(workflow)
                del self.active_workflows[workflow_id]
                self._stats["completed_workflows"] += 1
                self._save_state()
                logger.info("Workflow completo: %s", workflow.description[:60])
                return None
            
            # Salvar progresso
            self._save_workflow(workflow)
            
            next_step = workflow.steps[workflow.current_step]
            return next_step

    def pause_workflow(self, workflow_id: str) -> bool:
        """Pausa um workflow ativo."""
        with self._lock:
            workflow = self.active_workflows.get(workflow_id)
            if not workflow:
                return False
            workflow.status = "paused"
            self._save_workflow(workflow)
            return True

    def resume_workflow(self, workflow_id: str) -> Optional[Dict]:
        """Retoma um workflow pausado."""
        with self._lock:
            workflow = self.active_workflows.get(workflow_id)
            if not workflow or workflow.status != "paused":
                return None
            workflow.status = "active"
            self._save_workflow(workflow)
            
            if workflow.current_step < workflow.total_steps:
                return workflow.steps[workflow.current_step]
            return None

    def get_active_workflows(self) -> List[Dict]:
        """Retorna workflows ativos."""
        return [
            {
                "id": w.workflow_id,
                "description": w.description[:100],
                "progress": f"{w.current_step}/{w.total_steps}",
                "status": w.status,
                "elapsed": time.time() - w.started_at,
            }
            for w in self.active_workflows.values()
        ]

    # ─── Preferências do Usuário ──────────────────

    def update_preferences(self, key: str, value: Any) -> None:
        """Atualiza uma preferência do usuário."""
        with self._lock:
            if hasattr(self.preferences, key):
                setattr(self.preferences, key, value)
                self._save_user_preferences()
                logger.debug("Preferência atualizada: %s = %s", key, value)

    def learn_preference(self, interaction: str, response_style: str = "") -> None:
        """
        Aprende preferências do usuário observando interações.
        Chamado após cada interação para adaptação incremental.
        """
        with self._lock:
            text = interaction.lower()
            
            # Detectar preferência de linguagem
            languages = {
                "python": ["python", "django", "flask", "fastapi"],
                "javascript": ["javascript", "node", "react", "vue", "angular"],
                "typescript": ["typescript", "angular", "nestjs"],
                "go": ["golang", "go "],
                "rust": ["rust", "cargo"],
            }
            for lang, keywords in languages.items():
                if any(kw in text for kw in keywords):
                    self.preferences.preferred_language = lang
                    break
            
            # Detectar preferência de estilo
            if any(w in text for w in ["resumo", "curto", "direto", "rápido"]):
                self.preferences.coding_style = "concise"
            elif any(w in text for w in ["detalhe", "explica", "profundo"]):
                self.preferences.coding_style = "detailed"
            elif any(w in text for w in ["exemplo", "demo", "mostre"]):
                self.preferences.coding_style = "example-heavy"
            
            # Aprender padrões
            if "sempre" in text or "nunca" in text or "prefiro" in text:
                self.preferences.learned_patterns.append(interaction[:200])
                if len(self.preferences.learned_patterns) > 20:
                    self.preferences.learned_patterns = self.preferences.learned_patterns[-20:]
                self._stats["learned_patterns"] = len(self.preferences.learned_patterns)
            
            self._save_user_preferences()

    def get_preferences_context(self) -> str:
        """
        Retorna contexto formatado das preferências para o system prompt.
        """
        if not self.preferences.preferred_language and not self.preferences.learned_patterns:
            return ""
        
        lines = ["\n## Preferências Aprendidas (Stateful):\n"]
        
        if self.preferences.preferred_language:
            lines.append(f"  • Linguagem preferida: {self.preferences.preferred_language}")
        if self.preferences.preferred_framework:
            lines.append(f"  • Framework: {self.preferences.preferred_framework}")
        if self.preferences.coding_style != "default":
            lines.append(f"  • Estilo: {self.preferences.coding_style}")
        if self.preferences.response_style:
            lines.append(f"  • Estilo de resposta: {self.preferences.response_style}")
        
        if self.current_project:
            lines.append(f"\n📁 Projeto atual: {self.current_project.name}")
            if self.current_project.decisions:
                lines.append(f"   Decisões registradas: {len(self.current_project.decisions)}")
            if self.current_project.active_tasks:
                lines.append(f"   Tarefas ativas: {len(self.current_project.active_tasks)}")
        
        return "\n".join(lines)

    # ─── Interações e Histórico ────────────────────

    def record_interaction(self, role: str, content: str, metadata: Dict = None):
        """Registra uma interação para análise de padrões."""
        with self._lock:
            self._interaction_history.append({
                "role": role,
                "content": content[:500],
                "timestamp": time.time(),
                "metadata": metadata or {},
            })
            self._stats["total_interactions"] += 1
            
            if self.current_project:
                self.current_project.total_interactions += 1

    def record_tool_usage(self, tool_name: str, params: Dict = None, success: bool = True):
        """Registra uso de ferramenta."""
        with self._lock:
            self._tool_history.append({
                "tool": tool_name,
                "params": params,
                "success": success,
                "timestamp": time.time(),
            })
            
            # Atualizar frequência
            if tool_name not in self.preferences.frequently_used_tools:
                self.preferences.frequently_used_tools.append(tool_name)
            if len(self.preferences.frequently_used_tools) > 20:
                self.preferences.frequently_used_tools = self.preferences.frequently_used_tools[-20:]

    def get_recent_tools(self, n: int = 10) -> List[str]:
        """Retorna ferramentas mais usadas recentemente."""
        tool_counts = defaultdict(int)
        for entry in list(self._tool_history)[-50:]:
            tool_counts[entry["tool"]] += 1
        sorted_tools = sorted(tool_counts.items(), key=lambda x: x[1], reverse=True)
        return [t for t, _ in sorted_tools[:n]]

    # ─── Estado Canônico ──────────────────────────

    def get_canonical_state(self) -> Dict[str, Any]:
        """
        Retorna o "estado canônico" completo.
        Este estado é usado para restaurar o contexto da IA.
        """
        with self._lock:
            return {
                "current_project": {
                    "name": self.current_project.name if self.current_project else "",
                    "language": self.current_project.language if self.current_project else "",
                    "framework": self.current_project.framework if self.current_project else "",
                    "last_active": self.current_project.last_active if self.current_project else 0,
                    "decisions": self.get_project_decisions()[-5:],
                    "recent_files": self.current_project.recent_files[-10:] if self.current_project else [],
                } if self.current_project else {},
                "preferences": {
                    "language": self.preferences.preferred_language,
                    "style": self.preferences.coding_style,
                    "detail": self.preferences.detail_level,
                    "tone": self.preferences.communication_tone,
                },
                "active_workflows": self.get_active_workflows(),
                "stats": {
                    "total_interactions": self._stats["total_interactions"],
                    "tools_used": self.get_recent_tools(5),
                },
            }

    def get_canonical_context_block(self) -> str:
        """
        Retorna bloco de contexto canônico para o system prompt.
        Este é o "estado de espírito" da IA entre sessões.
        """
        state = self.get_canonical_state()
        if not state.get("current_project") and not state.get("preferences", {}).get("language"):
            return ""
        
        lines = ["\n🧠 **Estado Canônico (Stateful):**\n"]
        
        proj = state.get("current_project", {})
        if proj:
            lines.append(f"📁 Projeto: {proj.get('name', 'N/A')}")
            lines.append(f"   Stack: {proj.get('language', '?')} / {proj.get('framework', '?')}")
            
            decisions = proj.get("decisions", [])
            if decisions:
                lines.append(f"📝 Decisões recentes:")
                for d in decisions[-3:]:
                    lines.append(f"   • {d.get('title', '')[:100]}")
        
        prefs = state.get("preferences", {})
        if prefs.get("language"):
            lines.append(f"🎯 Preferências: {prefs.get('language', '')} | {prefs.get('style', '')}")
        
        workflows = state.get("active_workflows", [])
        if workflows:
            lines.append(f"🔄 Workflows ativos: {len(workflows)}")
            for wf in workflows[:2]:
                lines.append(f"   • {wf.get('description', '')[:80]} ({wf.get('progress', '')})")
        
        return "\n".join(lines)

    # ─── Persistência ───────────────────────────────

    def _save_project(self, project: ProjectContext):
        """Salva contexto do projeto."""
        try:
            path = os.path.join(self._projects_dir, f"{project.project_id}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "project_id": project.project_id,
                    "name": project.name,
                    "description": project.description,
                    "language": project.language,
                    "framework": project.framework,
                    "last_active": project.last_active,
                    "session_count": project.session_count,
                    "total_interactions": project.total_interactions,
                    "decisions": project.decisions[-30:],
                    "preferences": project.preferences,
                    "active_tasks": project.active_tasks,
                    "completed_tasks": project.completed_tasks[-20:],
                    "recent_files": project.recent_files,
                    "architecture_notes": project.architecture_notes,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar projeto: %s", e)

    def _save_workflow(self, workflow: WorkflowState):
        """Salva estado do workflow."""
        try:
            path = os.path.join(self._workflows_dir, f"{workflow.workflow_id}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "workflow_id": workflow.workflow_id,
                    "description": workflow.description,
                    "current_step": workflow.current_step,
                    "total_steps": workflow.total_steps,
                    "steps": workflow.steps,
                    "results": workflow.results,
                    "started_at": workflow.started_at,
                    "last_active": workflow.last_active,
                    "status": workflow.status,
                    "metadata": workflow.metadata,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar workflow: %s", e)

    def _save_user_preferences(self):
        """Salva preferências do usuário."""
        try:
            with open(self._user_file, "w", encoding="utf-8") as f:
                json.dump({
                    "preferred_language": self.preferences.preferred_language,
                    "preferred_framework": self.preferences.preferred_framework,
                    "coding_style": self.preferences.coding_style,
                    "response_style": self.preferences.response_style,
                    "detail_level": self.preferences.detail_level,
                    "show_examples": self.preferences.show_examples,
                    "communication_tone": self.preferences.communication_tone,
                    "learned_patterns": self.preferences.learned_patterns,
                    "frequently_used_tools": self.preferences.frequently_used_tools,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar preferências: %s", e)

    def _save_state(self):
        """Salva estado canônico."""
        try:
            state = {
                "current_project_id": self.current_project.project_id if self.current_project else "",
                "stats": self._stats,
                "last_update": time.time(),
            }
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar estado: %s", e)

    def _load_all(self):
        """Carrega todos os estados."""
        try:
            # Carregar estado canônico
            if os.path.exists(self._state_file):
                with open(self._state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                self._stats.update(state.get("stats", {}))
            # Carregar preferências
            if os.path.exists(self._user_file):
                with open(self._user_file, "r", encoding="utf-8") as f:
                    prefs = json.load(f)
                for key, value in prefs.items():
                    if hasattr(self.preferences, key):
                        setattr(self.preferences, key, value)
            # Carregar projetos
            if os.path.exists(self._projects_dir):
                for fname in os.listdir(self._projects_dir):
                    if fname.endswith(".json"):
                        try:
                            with open(os.path.join(self._projects_dir, fname), "r", encoding="utf-8") as f:
                                data = json.load(f)
                            project = ProjectContext(**data)
                            self._projects[project.project_id] = project
                        except Exception as e:
                            logger.warning("Erro ao carregar projeto %s: %s", fname, e)
            # Carregar workflows ativos
            if os.path.exists(self._workflows_dir):
                for fname in os.listdir(self._workflows_dir):
                    if fname.endswith(".json"):
                        try:
                            with open(os.path.join(self._workflows_dir, fname), "r", encoding="utf-8") as f:
                                data = json.load(f)
                            workflow = WorkflowState(**data)
                            if workflow.status == "active" or workflow.status == "paused":
                                self.active_workflows[workflow.workflow_id] = workflow
                        except Exception as e:
                            logger.warning("Erro ao carregar workflow %s: %s", fname, e)
            # Restaurar projeto atual
            current_id = state.get("current_project_id", "") if state else ""
            if current_id and current_id in self._projects:
                self.current_project = self._projects[current_id]
        except Exception as e:
            logger.warning("Erro ao carregar estado: %s", e)

    # ─── Estatísticas ─────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do gerenciador stateful."""
        with self._lock:
            return {
                **dict(self._stats),
                "active_projects": len(self._projects),
                "active_workflows": len(self.active_workflows),
                "current_project": self.current_project.name if self.current_project else None,
                "preferences_set": sum([
                    1 for v in [
                        self.preferences.preferred_language,
                        self.preferences.preferred_framework,
                        self.preferences.coding_style,
                    ] if v
                ]),
                "total_decisions": sum(
                    len(p.decisions) for p in self._projects.values()
                ),
                "total_interactions": len(self._interaction_history),
            }


# ─── Singleton ─────────────────────────────────────────────

stateful_session = StatefulSessionManager()
