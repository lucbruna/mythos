"""
╔══════════════════════════════════════════════════════════════╗
║          CLAUDE PROJECTS - Persistent Workspaces            ║
╚══════════════════════════════════════════════════════════════╝

Persistent workspaces with custom instructions, knowledge base files,
isolated memory per project, and prompt overlays.
"""

import json
import os
import time
import hashlib
import logging
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field, asdict
from pathlib import Path

import core.config as config

logger = logging.getLogger("projects")


@dataclass
class ProjectKnowledgeItem:
    path: str
    content: str
    summary: str = ""
    added_at: float = 0.0
    size_bytes: int = 0


@dataclass
class ProjectMemory:
    key: str
    value: str
    type: str = "fact"
    timestamp: float = 0.0


@dataclass
class Project:
    project_id: str
    name: str
    description: str = ""
    instructions: str = ""
    system_prompt_overlay: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    active: bool = True
    knowledge_base: List[ProjectKnowledgeItem] = field(default_factory=list)
    memories: List[ProjectMemory] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    settings: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "description": self.description,
            "instructions": self.instructions,
            "system_prompt_overlay": self.system_prompt_overlay,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "active": self.active,
            "kb_count": len(self.knowledge_base),
            "memory_count": len(self.memories),
            "tags": self.tags,
        }

    def get_context_block(self) -> str:
        parts = []
        if self.instructions:
            parts.append(f"[Instrucoes do Projeto: {self.name}]\n{self.instructions}")
        if self.system_prompt_overlay:
            parts.append(f"[System Prompt Overlay]\n{self.system_prompt_overlay}")
        if self.memories:
            facts = "\n".join(f"- {m.key}: {m.value}" for m in self.memories[:20] if m.type == "fact")
            if facts:
                parts.append(f"[Memorias do Projeto]\n{facts}")
        return "\n\n".join(parts)


class ProjectWorkspace:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._projects: Dict[str, Project] = {}
        self._current_project_id: Optional[str] = None
        self._base_dir = Path(config.DATA_DIR) / "projects"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._kb_dir = self._base_dir / "knowledge"
        self._kb_dir.mkdir(exist_ok=True)
        self._load_all()

    def _project_path(self, pid: str) -> Path:
        return self._base_dir / f"{pid}.json"

    def _make_id(self, name: str) -> str:
        raw = f"{name}_{time.time()}"
        return f"proj_{hashlib.md5(raw.encode()).hexdigest()[:12]}"

    def create(
        self,
        name: str,
        description: str = "",
        instructions: str = "",
        tags: List[str] = None,
    ) -> Project:
        now = time.time()
        pid = self._make_id(name)
        project = Project(
            project_id=pid,
            name=name,
            description=description,
            instructions=instructions,
            created_at=now,
            updated_at=now,
            tags=tags or [],
        )
        self._projects[pid] = project
        self._save(project)
        if not self._current_project_id:
            self._current_project_id = pid
        logger.info("Projeto criado: %s", name)
        return project

    def get(self, project_id: str) -> Optional[Project]:
        return self._projects.get(project_id)

    def get_current(self) -> Optional[Project]:
        if self._current_project_id:
            return self._projects.get(self._current_project_id)
        return None

    def set_current(self, project_id: str) -> bool:
        if project_id in self._projects:
            self._current_project_id = project_id
            return True
        return False

    def update(self, project_id: str, **kwargs) -> Optional[Project]:
        project = self._projects.get(project_id)
        if not project:
            return None
        for key, value in kwargs.items():
            if hasattr(project, key) and key not in ("project_id", "created_at", "knowledge_base", "memories"):
                setattr(project, key, value)
        project.updated_at = time.time()
        self._save(project)
        return project

    def set_instructions(self, project_id: str, instructions: str) -> bool:
        return self.update(project_id, instructions=instructions) is not None

    def set_system_prompt_overlay(self, project_id: str, overlay: str) -> bool:
        return self.update(project_id, system_prompt_overlay=overlay) is not None

    def add_knowledge(
        self,
        project_id: str,
        content: str,
        path: str = "",
        summary: str = "",
    ) -> Optional[ProjectKnowledgeItem]:
        project = self._projects.get(project_id)
        if not project:
            return None
        if not path:
            path = f"kb_{hashlib.md5(content.encode()).hexdigest()[:8]}.md"
        item = ProjectKnowledgeItem(
            path=path,
            content=content,
            summary=summary or content[:120],
            added_at=time.time(),
            size_bytes=len(content.encode("utf-8")),
        )
        project.knowledge_base.append(item)
        project.updated_at = time.time()

        kb_file = self._kb_dir / f"{project_id}_{path}"
        kb_file.write_text(content, encoding="utf-8")

        self._save(project)
        return item

    def add_knowledge_file(self, project_id: str, file_path: str) -> Optional[ProjectKnowledgeItem]:
        fpath = Path(file_path)
        if not fpath.exists():
            logger.warning("Arquivo nao encontrado: %s", file_path)
            return None
        try:
            content = fpath.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning("Erro ao ler %s: %s", file_path, e)
            return None
        return self.add_knowledge(
            project_id=project_id,
            content=content,
            path=fpath.name,
            summary=fpath.name,
        )

    def get_knowledge_context(self, project_id: str, max_tokens: int = 3000) -> str:
        project = self._projects.get(project_id)
        if not project or not project.knowledge_base:
            return ""
        parts = []
        tokens = 0
        for item in project.knowledge_base:
            item_tokens = len(item.content) // 4
            if tokens + item_tokens > max_tokens:
                break
            tokens += item_tokens
            parts.append(f"# {item.path}\n{item.summary}\n\n{item.content[:1500]}")
        return "\n\n".join(parts)

    def add_memory(self, project_id: str, key: str, value: str, mem_type: str = "fact") -> bool:
        project = self._projects.get(project_id)
        if not project:
            return False
        existing = [m for m in project.memories if m.key == key]
        if existing:
            existing[0].value = value
            existing[0].timestamp = time.time()
        else:
            project.memories.append(ProjectMemory(key=key, value=value, type=mem_type, timestamp=time.time()))
        if len(project.memories) > 100:
            project.memories.sort(key=lambda m: m.timestamp, reverse=True)
            project.memories = project.memories[:100]
        project.updated_at = time.time()
        self._save(project)
        return True

    def get_memory(self, project_id: str, key: str) -> Optional[str]:
        project = self._projects.get(project_id)
        if not project:
            return None
        for m in project.memories:
            if m.key == key:
                return m.value
        return None

    def get_all_memories(self, project_id: str) -> List[Dict]:
        project = self._projects.get(project_id)
        if not project:
            return []
        return [{"key": m.key, "value": m.value, "type": m.type} for m in project.memories]

    def delete(self, project_id: str) -> bool:
        project = self._projects.pop(project_id, None)
        if not project:
            return False
        path = self._project_path(project_id)
        if path.exists():
            path.unlink()
        if self._current_project_id == project_id:
            self._current_project_id = next(iter(self._projects.keys()), None)
        return True

    def list_all(self) -> List[Dict]:
        return [p.to_dict() for p in self._projects.values()]

    def find(self, query: str) -> Optional[Project]:
        q = query.lower()
        for p in self._projects.values():
            if q in p.name.lower() or q in p.description.lower() or q in p.project_id:
                return p
        return None

    def _save(self, project: Project):
        data = {
            "project_id": project.project_id,
            "name": project.name,
            "description": project.description,
            "instructions": project.instructions,
            "system_prompt_overlay": project.system_prompt_overlay,
            "created_at": project.created_at,
            "updated_at": project.updated_at,
            "active": project.active,
            "tags": project.tags,
            "settings": project.settings,
            "memories": [
                {"key": m.key, "value": m.value, "type": m.type, "timestamp": m.timestamp}
                for m in project.memories
            ],
        }
        path = self._project_path(project.project_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_all(self):
        for path in self._base_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                memories = [ProjectMemory(**m) for m in data.pop("memories", [])]
                project = Project(memories=memories, **data)
                self._projects[project.project_id] = project
                if not self._current_project_id:
                    self._current_project_id = project.project_id
            except Exception as e:
                logger.warning("Erro ao carregar projeto %s: %s", path.name, e)

    def get_stats(self) -> Dict:
        return {
            "total_projects": len(self._projects),
            "current": self._current_project_id,
        }


project_workspace = ProjectWorkspace()