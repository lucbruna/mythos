"""
╔══════════════════════════════════════════════════════════════╗
║          GPT CANVAS - Side-by-Side Collaborative Editor      ║
╚══════════════════════════════════════════════════════════════╝

Inline editing with revision cycles, diff generation, suggestions,
and version history — a collaborative workspace for writing and code.
"""

import difflib
import json
import os
import time
import hashlib
import logging
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from pathlib import Path

import core.config as config

logger = logging.getLogger("canvas")


@dataclass
class CanvasRevision:
    version: int
    content_before: str
    content_after: str
    summary: str = ""
    timestamp: float = 0.0
    author: str = "user"

    @property
    def diff(self) -> str:
        lines_before = self.content_before.splitlines(keepends=True)
        lines_after = self.content_after.splitlines(keepends=True)
        result = list(difflib.unified_diff(
            lines_before, lines_after,
            fromfile="before", tofile="after",
            n=3,
        ))
        return "".join(result)


@dataclass
class CanvasSuggestion:
    suggestion_id: str
    original_text: str
    suggested_text: str
    explanation: str = ""
    start_line: int = 0
    end_line: int = 0
    accepted: bool = False
    timestamp: float = 0.0


@dataclass
class CanvasDocument:
    document_id: str
    title: str
    content: str
    language: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    session_id: str = ""
    revisions: List[CanvasRevision] = field(default_factory=list)
    suggestions: List[CanvasSuggestion] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> Dict:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "language": self.language,
            "content": self.content,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": self.version,
            "revision_count": len(self.revisions),
            "suggestion_count": len(self.suggestions),
        }


class Canvas:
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
        self._documents: Dict[str, CanvasDocument] = {}
        self._base_dir = Path(config.DATA_DIR) / "canvas"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._stats = {"created": 0, "edited": 0, "suggestions": 0}

    def _make_id(self, title: str) -> str:
        raw = f"{title}_{time.time()}_{len(self._documents)}"
        return f"doc_{hashlib.md5(raw.encode()).hexdigest()[:12]}"

    def create(self, title: str, content: str = "", language: str = "", session_id: str = "") -> CanvasDocument:
        now = time.time()
        doc_id = self._make_id(title)
        doc = CanvasDocument(
            document_id=doc_id,
            title=title,
            content=content,
            language=language or self._detect_language(title),
            created_at=now,
            updated_at=now,
            session_id=session_id,
            revisions=[CanvasRevision(
                version=1,
                content_before="",
                content_after=content,
                summary="Criacao",
                timestamp=now,
            )],
        )
        self._documents[doc_id] = doc
        self._stats["created"] += 1
        self._persist(doc)
        logger.info("Canvas criado: %s", title)
        return doc

    def edit(self, doc_id: str, new_content: str, summary: str = "Edicao", author: str = "user") -> Optional[CanvasDocument]:
        doc = self._documents.get(doc_id)
        if not doc:
            logger.warning("Documento nao encontrado: %s", doc_id)
            return None

        old_content = doc.content
        doc.content = new_content
        doc.version += 1
        doc.updated_at = time.time()

        revision = CanvasRevision(
            version=doc.version,
            content_before=old_content,
            content_after=new_content,
            summary=summary,
            timestamp=time.time(),
            author=author,
        )
        doc.revisions.append(revision)
        if len(doc.revisions) > 50:
            doc.revisions = doc.revisions[-50:]

        self._stats["edited"] += 1
        self._persist(doc)
        return doc

    def get(self, doc_id: str) -> Optional[CanvasDocument]:
        return self._documents.get(doc_id)

    def get_diff(self, doc_id: str, version: int = None) -> Optional[str]:
        doc = self._documents.get(doc_id)
        if not doc or not doc.revisions:
            return None
        if version:
            for rev in doc.revisions:
                if rev.version == version:
                    return rev.diff
            return None
        return doc.revisions[-1].diff

    def get_revision(self, doc_id: str, version: int) -> Optional[CanvasRevision]:
        doc = self._documents.get(doc_id)
        if not doc:
            return None
        for rev in doc.revisions:
            if rev.version == version:
                return rev
        return None

    def add_suggestion(
        self,
        doc_id: str,
        original_text: str,
        suggested_text: str,
        explanation: str = "",
    ) -> Optional[CanvasSuggestion]:
        doc = self._documents.get(doc_id)
        if not doc:
            return None

        start_line = 0
        end_line = 0
        lines = doc.content.split("\n")
        for i, line in enumerate(lines):
            if original_text in line:
                start_line = i + 1
                end_line = i + 1 + original_text.count("\n")
                break

        suggestion = CanvasSuggestion(
            suggestion_id=f"sug_{hashlib.md5(original_text.encode()).hexdigest()[:8]}",
            original_text=original_text,
            suggested_text=suggested_text,
            explanation=explanation,
            start_line=start_line,
            end_line=end_line,
            timestamp=time.time(),
        )
        doc.suggestions.append(suggestion)
        self._stats["suggestions"] += 1
        self._persist(doc)
        return suggestion

    def accept_suggestion(self, doc_id: str, suggestion_id: str) -> Optional[CanvasDocument]:
        doc = self._documents.get(doc_id)
        if not doc:
            return None
        for sug in doc.suggestions:
            if sug.suggestion_id == suggestion_id and not sug.accepted:
                new_content = doc.content.replace(sug.original_text, sug.suggested_text, 1)
                result = self.edit(doc_id, new_content, f"Sugestao aceita: {sug.explanation or sug.suggestion_id}")
                sug.accepted = True
                self._persist(doc)
                return result
        return doc

    def reject_suggestion(self, doc_id: str, suggestion_id: str) -> bool:
        doc = self._documents.get(doc_id)
        if not doc:
            return False
        for sug in doc.suggestions:
            if sug.suggestion_id == suggestion_id:
                doc.suggestions.remove(sug)
                return True
        return False

    def revert(self, doc_id: str, version: int) -> Optional[CanvasDocument]:
        doc = self._documents.get(doc_id)
        if not doc:
            return None
        for rev in doc.revisions:
            if rev.version == version:
                return self.edit(doc_id, rev.content_before, f"Revertido para v{version}")
        return None

    def list_by_session(self, session_id: str) -> List[CanvasDocument]:
        return [d for d in self._documents.values() if d.session_id == session_id]

    def list_all(self) -> List[Dict]:
        return [d.to_dict() for d in self._documents.values()]

    def search(self, query: str) -> List[Dict]:
        q = query.lower()
        results = []
        for d in self._documents.values():
            if q in d.title.lower() or q in d.content.lower():
                results.append(d.to_dict())
        return results

    def delete(self, doc_id: str) -> bool:
        doc = self._documents.pop(doc_id, None)
        if doc:
            path = self._base_dir / f"{doc_id}.json"
            if path.exists():
                path.unlink()
            return True
        return False

    def _detect_language(self, title: str) -> str:
        ext_map = {
            ".py": "python", ".js": "javascript", ".ts": "typescript",
            ".html": "html", ".css": "css", ".json": "json",
            ".md": "markdown", ".txt": "text", ".yaml": "yaml",
            ".sql": "sql", ".sh": "shell", ".rs": "rust", ".go": "go",
        }
        _, ext = os.path.splitext(title)
        return ext_map.get(ext.lower(), "")

    def _persist(self, doc: CanvasDocument):
        data = {
            "document_id": doc.document_id,
            "title": doc.title,
            "content": doc.content,
            "language": doc.language,
            "created_at": doc.created_at,
            "updated_at": doc.updated_at,
            "session_id": doc.session_id,
            "version": doc.version,
            "revisions": [
                {
                    "version": r.version, "content_before": r.content_before,
                    "content_after": r.content_after, "summary": r.summary,
                    "timestamp": r.timestamp, "author": r.author,
                }
                for r in doc.revisions
            ],
            "suggestions": [
                {
                    "suggestion_id": s.suggestion_id,
                    "original_text": s.original_text, "suggested_text": s.suggested_text,
                    "explanation": s.explanation, "start_line": s.start_line,
                    "end_line": s.end_line, "accepted": s.accepted, "timestamp": s.timestamp,
                }
                for s in doc.suggestions
            ],
        }
        path = self._base_dir / f"{doc.document_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_all(self):
        for path in self._base_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                revisions = [CanvasRevision(**r) for r in data.pop("revisions", [])]
                suggestions = [CanvasSuggestion(**s) for s in data.pop("suggestions", [])]
                doc = CanvasDocument(revisions=revisions, suggestions=suggestions, **data)
                self._documents[doc.document_id] = doc
            except Exception as e:
                logger.warning("Erro ao carregar canvas %s: %s", path.name, e)

    def get_stats(self) -> Dict:
        return dict(self._stats)


canvas = Canvas()
canvas.load_all()