"""Prompt versioning and registry."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.getenv("MYTHOS_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
PROMPT_REGISTRY_FILE = os.path.join(DATA_DIR, "prompt_registry.json")


class PromptVersion:
    """A single version of a prompt template."""

    def __init__(
        self,
        prompt_id: str,
        version: int,
        template: str,
        variables: list[str],
        author: str = "system",
        commit_message: str = "",
    ) -> None:
        self.prompt_id = prompt_id
        self.version = version
        self.template = template
        self.variables = variables
        self.author = author
        self.commit_message = commit_message
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.hash = hashlib.sha256(template.encode()).hexdigest()[:12]

    def render(self, **kwargs: Any) -> str:
        result = self.template
        for key, value in kwargs.items():
            result = result.replace(f"{{{{{key}}}}}", str(value))
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "version": self.version,
            "template": self.template,
            "variables": self.variables,
            "author": self.author,
            "commit_message": self.commit_message,
            "created_at": self.created_at,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptVersion:
        obj = cls(
            prompt_id=data["prompt_id"],
            version=data["version"],
            template=data["template"],
            variables=data.get("variables", []),
            author=data.get("author", "system"),
            commit_message=data.get("commit_message", ""),
        )
        obj.created_at = data.get("created_at", obj.created_at)
        obj.hash = data.get("hash", obj.hash)
        return obj


class PromptRegistry:
    """Registry for versioned prompt templates with rollback support."""

    def __init__(self) -> None:
        self._prompts: dict[str, list[PromptVersion]] = {}
        self._active: dict[str, int] = {}
        self._load()

    def register(
        self,
        prompt_id: str,
        template: str,
        variables: Optional[list[str]] = None,
        author: str = "system",
        commit_message: str = "",
    ) -> PromptVersion:
        if prompt_id not in self._prompts:
            self._prompts[prompt_id] = []
            version = 1
        else:
            latest = self._prompts[prompt_id][-1]
            if latest.template == template:
                return latest
            version = latest.version + 1

        pv = PromptVersion(prompt_id, version, template, variables or [], author, commit_message)
        self._prompts[prompt_id].append(pv)
        self._active[prompt_id] = version
        self._save()
        logger.info("Registered prompt %s v%d: %s", prompt_id, version, commit_message)
        return pv

    def get(self, prompt_id: str, version: Optional[int] = None) -> Optional[PromptVersion]:
        versions = self._prompts.get(prompt_id)
        if not versions:
            return None
        target = version or self._active.get(prompt_id)
        for v in versions:
            if v.version == target:
                return v
        return versions[-1]

    def list_versions(self, prompt_id: str) -> list[dict[str, Any]]:
        return [v.to_dict() for v in self._prompts.get(prompt_id, [])]

    def rollback(self, prompt_id: str, version: int) -> bool:
        versions = self._prompts.get(prompt_id)
        if not versions:
            return False
        if not any(v.version == version for v in versions):
            return False
        self._active[prompt_id] = version
        self._save()
        logger.info("Rolled back prompt %s to v%d", prompt_id, version)
        return True

    def render(self, prompt_id: str, version: Optional[int] = None, **kwargs: Any) -> Optional[str]:
        pv = self.get(prompt_id, version)
        if pv is None:
            return None
        return pv.render(**kwargs)

    def all_prompts(self) -> dict[str, dict[str, Any]]:
        return {
            pid: {
                "active_version": self._active.get(pid, 0),
                "versions": len(versions),
                "latest": versions[-1].to_dict() if versions else None,
            }
            for pid, versions in self._prompts.items()
        }

    def _load(self) -> None:
        try:
            with open(PROMPT_REGISTRY_FILE, encoding="utf-8") as f:
                data = json.load(f)
            self._prompts = {
                pid: [PromptVersion.from_dict(v) for v in versions]
                for pid, versions in data.get("prompts", {}).items()
            }
            self._active = data.get("active", {})
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as e:
            # Renomeia arquivo corrompido para debug
            try:
                corrupted = PROMPT_REGISTRY_FILE + ".corrupted"
                os.replace(PROMPT_REGISTRY_FILE, corrupted)
                logger.warning(
                    "Prompt registry corrompido em %s: %s. Renomeado para %s.",
                    PROMPT_REGISTRY_FILE, e, corrupted,
                )
            except OSError:
                pass
            self._seed_defaults()

    def _save(self) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        data = {
            "prompts": {
                pid: [v.to_dict() for v in versions]
                for pid, versions in self._prompts.items()
            },
            "active": self._active,
        }
        tmp = PROMPT_REGISTRY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, PROMPT_REGISTRY_FILE)

    def _seed_defaults(self) -> None:
        defaults = [
            ("system_default", "You are MYTHOS AI, an intelligent assistant.", [], "system", "Default system prompt"),
            ("chat_template", "User: {{message}}\nAssistant:", ["message"], "system", "Chat template"),
            ("summarize", "Summarize the following:\n\n{{content}}", ["content"], "system", "Summarization prompt"),
        ]
        for pid, template, variables, author, msg in defaults:
            self.register(pid, template, variables, author, msg)


prompt_registry = PromptRegistry()
