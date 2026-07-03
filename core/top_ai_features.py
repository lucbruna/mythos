"""
╔══════════════════════════════════════════════════════════════╗
║  TOP AI FEATURES - Integration Hub for All Advanced Modules  ║
╚══════════════════════════════════════════════════════════════╝

Ponto de integracao para todas as features avançadas:
 1. Interleaved Reasoning (think->tool->think)
 2. Tool Discovery (on-demand loading)
 3. Adaptive Reasoning Effort
 4. CFG-Enforced Outputs
 5. Programmatic Tool Calling
 6. Deep Research Loop
 7. Claude Artifacts (interactive content)
 8. Claude Projects (persistent workspaces)
 9. Claude Auto Mode (smart approvals)
10. GPT Canvas (inline editing)
11. GPT Connectors (OAuth services)
12. GPT Memory (cross-session memory)
13. GPT Router (model selection)
14. Agent Checkpointing (save/resume)
"""

import time
import logging
from typing import Optional, Callable, Dict, List, Any

from core.interleaved_reasoning import InterleavedReasoningEngine, ReasoningTrace
from core.tool_discovery import tool_discovery
from core.adaptive_reasoning import adaptive_reasoning
from core.cfg_enforced import cfg_enforcer, OutputSchema
from core.programmatic_tools import programmatic_tools
from core.deep_research import DeepResearchEngine, ResearchReport
from core.artifacts import artifact_engine
from core.projects import project_workspace
from core.auto_mode import auto_mode
from core.canvas import canvas
from core.connectors import connectors, ConnectorType
from core.gpt_memory import gpt_memory
from core.router import router
from core.checkpointing import checkpoint_manager

logger = logging.getLogger("top_ai_features")


class TopAIFeatures:
    """Interface unificada para todas as features."""

    def __init__(self) -> None:
        self.interleaved = InterleavedReasoningEngine()
        self.discovery = tool_discovery
        self.adaptive = adaptive_reasoning
        self.cfg = cfg_enforcer
        self.programmatic = programmatic_tools
        self.deep_research = DeepResearchEngine()
        self.artifacts = artifact_engine
        self.projects = project_workspace
        self.auto_mode = auto_mode
        self.canvas = canvas
        self.connectors = connectors
        self.memory = gpt_memory
        self.router = router
        self.checkpoint = checkpoint_manager
        self.active = True

    # ─── 1. Interleaved Reasoning ────────────────────────

    def reason_interleaved(
        self,
        user_input: str,
        think_fn: Callable,
        tool_fn: Callable,
        available_tools: List[str],
        on_think: Callable = None,
        on_tool: Callable = None,
    ) -> ReasoningTrace:
        self.interleaved.on_think = on_think
        self.interleaved.on_tool_call = on_tool
        return self.interleaved.execute(user_input, think_fn, tool_fn, available_tools)

    # ─── 2. Tool Discovery ───────────────────────────────

    def discover_tools(self, user_input: str, task_type: str = "") -> List[str]:
        return self.discovery.discover(user_input, task_type)

    def register_tools(self, all_schemas: Dict):
        for schema in all_schemas.values():
            self.discovery.register_from_schema(schema.get("schema", {}))

    def get_discovery_stats(self) -> Dict:
        return self.discovery.get_stats()

    # ─── 3. Adaptive Reasoning ───────────────────────────

    def analyze_complexity(self, user_input: str) -> str:
        return self.adaptive.analyze_task(user_input)

    def get_reasoning_config(self) -> Dict:
        return self.adaptive.get_stats()

    # ─── 4. CFG-Enforced Outputs ─────────────────────────

    def enforce_schema(self, name: str, text: str, model_fn: Callable = None) -> Any:
        return self.cfg.enforce(name, text, model_fn)

    def register_output_schema(self, name: str, schema: OutputSchema):
        self.cfg.register_schema(name, schema)

    def register_json_output(self, name: str, json_schema: Dict):
        self.cfg.register_json_schema(name, json_schema)

    # ─── 5. Programmatic Tool Calling ────────────────────

    def register_python_tool(self, fn: Callable, name: str = None, description: str = None):
        self.programmatic.register(fn, name, description)

    def call_python_tool(self, name: str, **kwargs) -> Any:
        return self.programmatic.call(name, **kwargs)

    def generate_tool_from_code(self, code: str, name: str = "dynamic") -> Optional[str]:
        return self.programmatic.generate_tool_from_code(code, name)

    def list_python_tools(self) -> List[Dict]:
        return self.programmatic.list_tools()

    # ─── 6. Deep Research ────────────────────────────────

    def deep_research(
        self,
        topic: str,
        goal: str,
        search_fn: Callable,
        plan_fn: Callable,
        synthesize_fn: Callable,
    ) -> ResearchReport:
        return self.deep_research.research(topic, goal, search_fn, plan_fn, synthesize_fn)

    def format_research_report(self, report: ResearchReport) -> str:
        return self.deep_research.format_report(report)

    # ─── 7. Claude Artifacts ─────────────────────────────

    def create_artifact(
        self,
        title: str,
        content: str,
        atype: str = "code",
        language: str = "",
        session_id: str = "",
    ) -> Optional[Dict]:
        art = self.artifacts.create(title, content, atype, language, session_id)
        return art.to_dict() if art else None

    def update_artifact(self, artifact_id: str, content: str, description: str = "") -> Optional[Dict]:
        art = self.artifacts.update(artifact_id, content, description)
        return art.to_dict() if art else None

    def get_artifact(self, artifact_id: str) -> Optional[Dict]:
        art = self.artifacts.get(artifact_id)
        return art.to_dict() if art else None

    def list_artifacts(self, session_id: str = "") -> List[Dict]:
        if session_id:
            return [a.to_dict() for a in self.artifacts.list_by_session(session_id)]
        return self.artifacts.get_all_artifacts()

    def search_artifacts(self, query: str) -> List[Dict]:
        return [a.to_dict() for a in self.artifacts.search(query)]

    # ─── 8. Claude Projects ──────────────────────────────

    def create_project(self, name: str, description: str = "", instructions: str = "") -> Optional[Dict]:
        proj = self.projects.create(name, description, instructions)
        return proj.to_dict() if proj else None

    def get_project(self, project_id: str = "") -> Optional[Dict]:
        if project_id:
            proj = self.projects.get(project_id)
        else:
            proj = self.projects.get_current()
        return proj.to_dict() if proj else None

    def list_projects(self) -> List[Dict]:
        return self.projects.list_all()

    def set_current_project(self, project_id: str) -> bool:
        return self.projects.set_current(project_id)

    def add_knowledge(self, project_id: str, content: str, path: str = "") -> bool:
        return self.projects.add_knowledge(project_id, content, path) is not None

    def add_memory(self, project_id: str, key: str, value: str) -> bool:
        return self.projects.add_memory(project_id, key, value)

    # ─── 9. Claude Auto Mode ─────────────────────────────

    def evaluate_action(self, tool_name: str, params: Dict) -> str:
        return self.auto_mode.evaluate(tool_name, params).value

    def check_injection(self, user_input: str) -> Optional[str]:
        return self.auto_mode.check_injection(user_input)

    def get_auto_mode_stats(self) -> Dict:
        return self.auto_mode.get_stats()

    def set_auto_mode(self, enabled: bool):
        self.auto_mode.set_enabled(enabled)

    # ─── 10. GPT Canvas ──────────────────────────────────

    def create_document(self, title: str, content: str = "", language: str = "", session_id: str = "") -> Optional[Dict]:
        doc = self.canvas.create(title, content, language, session_id)
        return doc.to_dict() if doc else None

    def edit_document(self, doc_id: str, content: str, summary: str = "Edicao") -> Optional[Dict]:
        doc = self.canvas.edit(doc_id, content, summary)
        return doc.to_dict() if doc else None

    def get_document(self, doc_id: str) -> Optional[Dict]:
        doc = self.canvas.get(doc_id)
        return doc.to_dict() if doc else None

    def get_document_diff(self, doc_id: str, version: int = None) -> Optional[str]:
        return self.canvas.get_diff(doc_id, version)

    def accept_suggestion(self, doc_id: str, suggestion_id: str) -> Optional[Dict]:
        doc = self.canvas.accept_suggestion(doc_id, suggestion_id)
        return doc.to_dict() if doc else None

    # ─── 11. GPT Connectors ──────────────────────────────

    def add_connector(self, name: str, ctype: str, api_key: str = "", base_url: str = "") -> Optional[Dict]:
        try:
            ct = ConnectorType(ctype)
        except ValueError:
            return None
        conn = self.connectors.add(name, ct, api_key=api_key, base_url=base_url)
        return conn.to_dict() if conn else None

    def call_connector(self, connector_id: str, endpoint: str = "", method: str = "GET") -> Dict:
        return self.connectors.call(connector_id, endpoint, method)

    def list_connectors(self) -> List[Dict]:
        return self.connectors.list_all()

    # ─── 12. GPT Memory ──────────────────────────────────

    def remember(self, key: str, value: str, mem_type: str = "fact") -> bool:
        return self.memory.remember(key, value, mem_type) is not None

    def recall(self, key: str) -> Optional[str]:
        return self.memory.recall(key)

    def recall_similar(self, query: str, limit: int = 5) -> List[Dict]:
        return self.memory.recall_similar(query, limit)

    def forget(self, key: str) -> bool:
        return self.memory.forget(key)

    def extract_memories(self, text: str, session_id: str = "") -> int:
        return self.memory.extract_from_text(text, session_id)

    def get_memory_context(self) -> str:
        return self.memory.get_context_blob()

    # ─── 13. GPT Router ──────────────────────────────────

    def route_input(self, user_input: str, history: str = "") -> Dict:
        task_type, config = self.router.route_raw(user_input, history)
        return {
            "task_type": task_type.value,
            "model": config.model_id,
            "reasoning": config.reasoning_level.value,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
        }

    def get_router_stats(self) -> Dict:
        return self.router.get_stats()

    # ─── 14. Agent Checkpointing ─────────────────────────

    def create_mission(self, description: str, steps: List[Dict] = None) -> Optional[str]:
        return self.checkpoint.create_mission(description, steps)

    def save_checkpoint(self, mission_id: str, data: Dict) -> bool:
        return self.checkpoint.save_checkpoint(mission_id, data)

    def load_checkpoint(self, mission_id: str) -> Optional[Dict]:
        return self.checkpoint.load_checkpoint(mission_id)

    def list_missions(self, status: str = None) -> List[Dict]:
        return self.checkpoint.list_missions(status)

    def resume_mission(self, mission_id: str) -> Optional[Dict]:
        return self.checkpoint.resume_mission(mission_id)

    # ─── Status ──────────────────────────────────────────

    def get_status(self) -> Dict:
        return {
            "interleaved_reasoning": {
                "enabled": self.active,
                "max_cycles": self.interleaved.max_cycles,
            },
            "tool_discovery": self.discovery.get_stats(),
            "adaptive_reasoning": self.adaptive.get_stats(),
            "cfg_enforced": {"schemas": len(self.cfg._schemas)},
            "programmatic_tools": {"total": len(self.programmatic._tools)},
            "deep_research": {"max_iterations": self.deep_research.max_iterations},
            "artifacts": self.artifacts.get_stats(),
            "projects": {"total": len(self.projects.list_all())},
            "auto_mode": self.auto_mode.get_stats(),
            "canvas": {"total_docs": len(self.canvas.list_all())},
            "connectors": {"total": len(self.connectors.list_all())},
            "memory": self.memory.get_stats(),
            "router": self.router.get_stats(),
            "checkpoint": self.checkpoint.get_stats(),
        }


top_features = TopAIFeatures()