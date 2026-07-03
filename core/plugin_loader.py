import os
import logging
logger = logging.getLogger(__name__)
import sys
import json
import importlib
import inspect
import time
from typing import Any, Callable

from core import config


class Plugin:
    def __init__(self, name: str, version: str, description: str, author: str = ""):
        self.name = name
        self.version = version
        self.description = description
        self.author = author
        self.enabled = True
        self.loaded_at = time.time()
        self.commands = {}
        self.tools = {}
        self.hooks = {}

    def add_command(self, name: str, handler: Callable, description: str = ""):
        self.commands[name] = {"handler": handler, "description": description}

    def add_tool(self, name: str, handler: Callable, params: list = None, description: str = ""):
        self.tools[name] = {"handler": handler, "params": params or [], "description": description}

    def add_hook(self, event: str, handler: Callable):
        if event not in self.hooks:
            self.hooks[event] = []
        self.hooks[event].append(handler)


class PluginLoader:
    def __init__(self) -> None:
        self.plugins_dir = config.PLUGINS_DIR
        self.plugins = {}
        self.tool_registry = {}
        self.hook_registry = {}
        os.makedirs(self.plugins_dir, exist_ok=True)

    def discover(self) -> list:
        available = []
        if not os.path.exists(self.plugins_dir):
            return available
        for item in os.listdir(self.plugins_dir):
            item_path = os.path.join(self.plugins_dir, item)
            if os.path.isdir(item_path):
                plugin_file = os.path.join(item_path, "plugin.py")
                meta_file = os.path.join(item_path, "plugin.json")
                if os.path.exists(plugin_file):
                    available.append({
                        "name": item,
                        "type": "directory",
                        "path": item_path,
                        "has_meta": os.path.exists(meta_file),
                    })
            elif item.endswith(".py") and item != "__init__.py":
                available.append({
                    "name": item[:-3],
                    "type": "file",
                    "path": item_path,
                    "has_meta": False,
                })
        return available

    def load(self, plugin_name: str) -> bool:
        plugin_path = os.path.join(self.plugins_dir, plugin_name)

        if os.path.isdir(plugin_path):
            loader_file = os.path.join(plugin_path, "plugin.py")
            if not os.path.exists(loader_file):
                return False
        elif os.path.isfile(plugin_path + ".py"):
            loader_file = plugin_path + ".py"
            plugin_path = loader_file
        else:
            loader_file = os.path.join(self.plugins_dir, f"{plugin_name}.py")
            if not os.path.exists(loader_file):
                return False

        try:
            if plugin_path not in sys.path:
                sys.path.insert(0, os.path.dirname(loader_file) if os.path.isdir(plugin_path) else plugin_path)

            spec = importlib.util.spec_from_file_location(
                f"plugin_{plugin_name}", loader_file
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[f"plugin_{plugin_name}"] = module
            spec.loader.exec_module(module)

            if hasattr(module, "setup"):
                plugin = module.setup()
                if isinstance(plugin, Plugin):
                    self.plugins[plugin_name] = plugin
                    self._register_plugin_tools(plugin)
                    self._register_plugin_hooks(plugin)
                    return True

            if hasattr(module, "Plugin"):
                plugin_cls = module.Plugin
                plugin = plugin_cls()
                if isinstance(plugin, Plugin):
                    self.plugins[plugin_name] = plugin
                    self._register_plugin_tools(plugin)
                    self._register_plugin_hooks(plugin)
                    return True

            return False
        except Exception as e:
            return False

    def load_all(self) -> dict:
        results = {}
        available = self.discover()
        for p in available:
            name = p["name"]
            success = self.load(name)
            results[name] = {"success": success}
        return results

    def _register_plugin_tools(self, plugin: Plugin):
        for name, tool in plugin.tools.items():
            tool_name = f"plugin_{plugin.name}_{name}"
            self.tool_registry[tool_name] = tool

    def _register_plugin_hooks(self, plugin: Plugin):
        for event, handlers in plugin.hooks.items():
            if event not in self.hook_registry:
                self.hook_registry[event] = []
            self.hook_registry[event].extend(handlers)

    def trigger_hook(self, event: str, *args, **kwargs) -> list:
        results = []
        handlers = self.hook_registry.get(event, [])
        for handler in handlers:
            try:
                result = handler(*args, **kwargs)
                results.append(result)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        return results

    def get_all_tools(self) -> dict:
        tools = {}
        for name, tool in self.tool_registry.items():
            tools[name] = {
                "name": name,
                "description": tool.get("description", ""),
                "params": tool.get("params", []),
            }
        return tools

    def call_tool(self, tool_name: str, **kwargs) -> Any:
        if tool_name not in self.tool_registry:
            return {"success": False, "error": f"Plugin tool '{tool_name}' não encontrada"}
        try:
            handler = self.tool_registry[tool_name]["handler"]
            result = handler(**kwargs)
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def create_plugin_template(self, name: str, description: str = "") -> str:
        plugin_dir = os.path.join(self.plugins_dir, name)
        os.makedirs(plugin_dir, exist_ok=True)

        content = '''import os
import json
from core.plugin_loader import Plugin


def setup():
    plugin = Plugin(
        name="''' + name + '''",
        version="1.0.0",
        description="''' + (description or "Plugin description") + '''",
        author="Mythos AI"
    )

    @plugin.add_command("hello", description="Say hello")
    def hello(name: str = "World"):
        return f"Hello, {name}!"

    @plugin.add_tool("greet", params=["name"], description="Greet someone")
    def greet(name: str = "World"):
        return {"message": f"Hello {name}!", "success": True}

    return plugin
'''
        plugin_file = os.path.join(plugin_dir, "plugin.py")
        with open(plugin_file, "w", encoding="utf-8") as f:
            f.write(content)

        meta = {
            "name": name,
            "version": "1.0.0",
            "description": description or "Plugin description",
            "author": "Mythos AI",
            "dependencies": [],
        }
        with open(os.path.join(plugin_dir, "plugin.json"), "w") as f:
            json.dump(meta, f, indent=2)

        return plugin_file

    def get_stats(self) -> dict:
        return {
            "plugins_loaded": len(self.plugins),
            "plugins_available": len(self.discover()),
            "total_tools": len(self.tool_registry),
            "total_hooks": sum(len(h) for h in self.hook_registry.values()),
            "plugins": {n: {"version": p.version, "enabled": p.enabled} for n, p in self.plugins.items()},
        }


plugin_loader = PluginLoader()