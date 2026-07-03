"""
╔══════════════════════════════════════════════════════════════╗
║          CLAUDE ARTIFACTS - Interactive Inline Content      ║
╚══════════════════════════════════════════════════════════════╝

Artifacts are self-contained, interactive content blocks (code, HTML, SVG,
Mermaid diagrams, tables, charts) that render inline in the chat UI.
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

logger = logging.getLogger("artifacts")

ARTIFACT_TYPES = {"code", "html", "svg", "mermaid", "table", "chart", "markdown", "diagram"}


@dataclass
class ArtifactRevision:
    version: int
    content: str
    timestamp: float
    description: str = ""


@dataclass
class Artifact:
    artifact_id: str
    title: str
    artifact_type: str
    content: str
    language: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    session_id: str = ""
    tags: List[str] = field(default_factory=list)
    revisions: List[ArtifactRevision] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> Dict:
        return {
            "artifact_id": self.artifact_id,
            "title": self.title,
            "type": self.artifact_type,
            "language": self.language,
            "content": self.content,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "session_id": self.session_id,
            "tags": self.tags,
            "version": self.version,
            "revision_count": len(self.revisions),
        }

    def to_render(self) -> Dict:
        return {
            "id": self.artifact_id,
            "title": self.title,
            "type": self.artifact_type,
            "language": self.language,
            "content": self.content,
            "version": self.version,
            "tags": self.tags,
        }


class ArtifactEngine:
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
        self._artifacts: Dict[str, Artifact] = {}
        self._base_dir = Path(config.DATA_DIR) / "artifacts"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._stats = {"created": 0, "updated": 0, "revisions": 0}

    def _make_id(self, title: str) -> str:
        raw = f"{title}_{time.time()}_{len(self._artifacts)}"
        return f"art_{hashlib.md5(raw.encode()).hexdigest()[:12]}"

    def create(
        self,
        title: str,
        content: str,
        artifact_type: str = "code",
        language: str = "",
        session_id: str = "",
        tags: List[str] = None,
    ) -> Optional[Artifact]:
        if artifact_type not in ARTIFACT_TYPES:
            logger.warning("Unknown artifact type: %s", artifact_type)
            artifact_type = "markdown"

        artifact_id = self._make_id(title)
        now = time.time()
        artifact = Artifact(
            artifact_id=artifact_id,
            title=title,
            artifact_type=artifact_type,
            content=content,
            language=language,
            created_at=now,
            updated_at=now,
            session_id=session_id,
            tags=tags or [],
            revisions=[ArtifactRevision(version=1, content=content, timestamp=now, description="Criacao inicial")],
        )
        self._artifacts[artifact_id] = artifact
        self._stats["created"] += 1
        self._stats["revisions"] += 1
        self._persist(artifact)
        logger.info("Artifato criado: %s (%s)", title, artifact_type)
        return artifact

    def update(self, artifact_id: str, content: str, description: str = "") -> Optional[Artifact]:
        artifact = self._artifacts.get(artifact_id)
        if not artifact:
            logger.warning("Artifato nao encontrado: %s", artifact_id)
            return None

        now = time.time()
        old_content = artifact.content
        artifact.content = content
        artifact.version += 1
        artifact.updated_at = now
        revision = ArtifactRevision(
            version=artifact.version,
            content=content,
            timestamp=now,
            description=description or f"Atualizacao v{artifact.version}",
        )
        artifact.revisions.append(revision)
        self._stats["updated"] += 1
        self._stats["revisions"] += 1
        self._persist(artifact)

        if len(old_content) > 100 and old_content != content:
            logger.info("Artifato %s atualizado v%d (%d chars)", artifact.title, artifact.version, len(content))

        return artifact

    def get(self, artifact_id: str) -> Optional[Artifact]:
        return self._artifacts.get(artifact_id)

    def get_revision(self, artifact_id: str, version: int) -> Optional[ArtifactRevision]:
        artifact = self._artifacts.get(artifact_id)
        if not artifact:
            return None
        for rev in artifact.revisions:
            if rev.version == version:
                return rev
        return None

    def list_by_session(self, session_id: str) -> List[Artifact]:
        return [a for a in self._artifacts.values() if a.session_id == session_id]

    def list_by_type(self, artifact_type: str) -> List[Artifact]:
        return [a for a in self._artifacts.values() if a.artifact_type == artifact_type]

    def search(self, query: str) -> List[Artifact]:
        q = query.lower()
        results = []
        for a in self._artifacts.values():
            if q in a.title.lower() or q in a.content.lower() or any(q in t.lower() for t in a.tags):
                results.append(a)
        return results

    def delete(self, artifact_id: str) -> bool:
        artifact = self._artifacts.pop(artifact_id, None)
        if artifact:
            path = self._base_dir / f"{artifact_id}.json"
            if path.exists():
                path.unlink()
            return True
        return False

    def diff(self, artifact_id: str, v1: int, v2: int) -> Optional[Dict]:
        rev1 = self.get_revision(artifact_id, v1)
        rev2 = self.get_revision(artifact_id, v2)
        if not rev1 or not rev2:
            return None

        lines1 = rev1.content.splitlines(keepends=True)
        lines2 = rev2.content.splitlines(keepends=True)
        added = []
        removed = []
        i = j = 0
        while i < len(lines1) or j < len(lines2):
            if i < len(lines1) and j < len(lines2) and lines1[i] == lines2[j]:
                i += 1
                j += 1
            elif j < len(lines2) and (i >= len(lines1) or lines2[j] != lines1[i]):
                added.append(j + 1)
                j += 1
            elif i < len(lines1):
                removed.append(i + 1)
                i += 1

        return {"from_version": v1, "to_version": v2, "added_lines": added, "removed_lines": removed}

    def _persist(self, artifact: Artifact):
        data = {
            "artifact_id": artifact.artifact_id,
            "title": artifact.title,
            "type": artifact.artifact_type,
            "language": artifact.language,
            "content": artifact.content,
            "created_at": artifact.created_at,
            "updated_at": artifact.updated_at,
            "session_id": artifact.session_id,
            "tags": artifact.tags,
            "version": artifact.version,
            "revisions": [
                {"version": r.version, "content": r.content, "timestamp": r.timestamp, "description": r.description}
                for r in artifact.revisions
            ],
        }
        path = self._base_dir / f"{artifact.artifact_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_all(self):
        for path in self._base_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                revisions = [
                    ArtifactRevision(**r)
                    for r in data.pop("revisions", [])
                ]
                artifact_type = data.pop("type", "markdown")
                artifact = Artifact(artifact_type=artifact_type, revisions=revisions, **data)
                self._artifacts[artifact.artifact_id] = artifact
            except Exception as e:
                logger.warning("Erro ao carregar artefato %s: %s", path.name, e)

    def get_stats(self) -> Dict:
        return dict(self._stats)

    def get_all_artifacts(self) -> List[Dict]:
        return [a.to_dict() for a in self._artifacts.values()]


artifact_engine = ArtifactEngine()
artifact_engine.load_all()