"""
╔══════════════════════════════════════════════════════════════╗
║    CODEX PLUGIN SYSTEM - Distributable Workflow Bundles     ║
╚══════════════════════════════════════════════════════════════╝

Clone do Plugin System do Codex CLI:
- Plugin = skills + MCP servers + app connectors + hooks
- Plugin manifest (JSON) define dependencias e ativacao
- Plugin registry com marketplace local
- Install/update/remove via CLI
"""

import json
import os
import time
import shutil
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

from core.codex_skills import skills_registry, Skill

logger = logging.getLogger("codex_plugins")


@dataclass
class PluginManifest:
    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    skills: List[str] = field(default_factory=list)
    mcp_servers: List[Dict] = field(default_factory=list)
    app_connectors: List[Dict] = field(default_factory=list)
    hooks: Dict[str, str] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    min_engine_version: str = "1.0.0"
    settings: Dict = field(default_factory=dict)


class Plugin:
    def __init__(self, manifest: PluginManifest, base_path: str = ""):
        self.manifest = manifest
        self.base_path = base_path
        self.installed_at = time.time()
        self.enabled = True
        self._loaded_skills = []

    def activate(self):
        if not self.enabled:
            return
        for skill_name in self.manifest.skills:
            skills_registry.activate(skill_name)
            self._loaded_skills.append(skill_name)

    def deactivate(self):
        for skill_name in self._loaded_skills:
            skills_registry.deactivate(skill_name)
        self._loaded_skills.clear()


class PluginRegistry:
    """
    Registry de plugins (clone Codex Plugin System).
    Gerencia instalacao, ativacao e dependencias.
    """

    PLUGINS_DIR = os.path.join(os.path.dirname(__file__), "plugins")

    def __init__(self) -> None:
        self._plugins: Dict[str, Plugin] = {}
        self._marketplace: Dict[str, PluginManifest] = {}
        os.makedirs(self.PLUGINS_DIR, exist_ok=True)

    def install(self, manifest: PluginManifest, source_path: str = "") -> bool:
        if manifest.name in self._plugins:
            logger.warning(f"Plugin '{manifest.name}' ja instalado")
            return False

        for dep in manifest.dependencies:
            if dep not in self._plugins:
                logger.warning(f"Dependencia '{dep}' nao encontrada para '{manifest.name}'")
                return False

        plugin = Plugin(manifest, source_path)
        self._plugins[manifest.name] = plugin

        manifest_path = os.path.join(self.PLUGINS_DIR, f"{manifest.name}.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({
                "name": manifest.name,
                "version": manifest.version,
                "description": manifest.description,
                "author": manifest.author,
                "skills": manifest.skills,
                "mcp_servers": manifest.mcp_servers,
                "app_connectors": manifest.app_connectors,
                "hooks": manifest.hooks,
                "dependencies": manifest.dependencies,
                "min_engine_version": manifest.min_engine_version,
                "settings": manifest.settings,
            }, f, indent=2, ensure_ascii=False)

        plugin.activate()
        logger.info(f"Plugin '{manifest.name}' v{manifest.version} instalado")
        return True

    def uninstall(self, name: str) -> bool:
        plugin = self._plugins.pop(name, None)
        if not plugin:
            return False
        plugin.deactivate()
        manifest_path = os.path.join(self.PLUGINS_DIR, f"{name}.json")
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        return True

    def enable(self, name: str):
        plugin = self._plugins.get(name)
        if plugin:
            plugin.enabled = True
            plugin.activate()

    def disable(self, name: str):
        plugin = self._plugins.get(name)
        if plugin:
            plugin.deactivate()
            plugin.enabled = False

    def get_plugin(self, name: str) -> Optional[Plugin]:
        return self._plugins.get(name)

    def list_plugins(self) -> List[Dict]:
        return [
            {
                "name": p.manifest.name,
                "version": p.manifest.version,
                "description": p.manifest.description,
                "author": p.manifest.author,
                "enabled": p.enabled,
                "skills": p.manifest.skills,
                "dependencies": p.manifest.dependencies,
            }
            for p in self._plugins.values()
        ]

    def get_active_plugin_skills(self) -> List[str]:
        skills = []
        for p in self._plugins.values():
            if p.enabled:
                skills.extend(p.manifest.skills)
        return skills

    def load_installed(self):
        if not os.path.isdir(self.PLUGINS_DIR):
            return
        for fname in os.listdir(self.PLUGINS_DIR):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(self.PLUGINS_DIR, fname), encoding="utf-8") as f:
                        data = json.load(f)
                    manifest = PluginManifest(**data)
                    self._plugins[manifest.name] = Plugin(manifest)
                except Exception as e:
                    logger.error(f"Erro ao carregar plugin {fname}: {e}")

    def add_to_marketplace(self, manifest: PluginManifest):
        self._marketplace[manifest.name] = manifest

    def search_marketplace(self, query: str = "") -> List[Dict]:
        results = []
        for name, m in self._marketplace.items():
            if query.lower() in name.lower() or query.lower() in m.description.lower():
                results.append({
                    "name": m.name, "version": m.version,
                    "description": m.description, "author": m.author,
                })
        return results


# ─── Plugins built-in ──────────────────────────────────

plugin_registry = PluginRegistry()

BUILTIN_PLUGINS = [
    PluginManifest(
        name="code-review",
        version="1.0.0",
        description="Revisao automatica de codigo com analise de seguranca e boas praticas",
        author="MYTHOS AI",
        skills=["code-review", "security"],
    ),
    PluginManifest(
        name="debug-assistant",
        version="1.0.0",
        description="Debug assistido com analise de causa raiz e logging automatico",
        author="MYTHOS AI",
        skills=["debug"],
        settings={"auto_retry": True, "max_attempts": 3},
    ),
    PluginManifest(
        name="documentation",
        version="1.0.0",
        description="Documentacao automatica de codigo com exemplos",
        author="MYTHOS AI",
        skills=["documentation"],
    ),
    PluginManifest(
        name="testing",
        version="1.0.0",
        description="Geracao e execucao automatica de testes",
        author="MYTHOS AI",
        skills=["tests"],
        dependencies=["debug-assistant"],
    ),
]

for pm in BUILTIN_PLUGINS:
    plugin_registry.install(pm)