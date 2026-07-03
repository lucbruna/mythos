import time
from typing import Any, Optional, Callable


class ComponentRegistry:
    def __init__(self) -> None:
        self._agents = {}
        self._services = {}
        self._tools = {}
        self._plugins = {}
        self._hooks = {}
        self._startup_time = time.time()

    @property
    def agents(self) -> dict:
        return dict(self._agents)

    @property
    def services(self) -> dict:
        return dict(self._services)

    def register_agent(self, name: str, agent_instance) -> None:
        self._agents[name] = {
            "instance": agent_instance,
            "registered_at": time.time(),
            "status": "idle",
        }

    def unregister_agent(self, name: str) -> bool:
        return self._agents.pop(name, None) is not None

    def get_agent(self, name: str):
        entry = self._agents.get(name)
        return entry["instance"] if entry else None

    def find_agents_by_capability(self, capability: str) -> list:
        results = []
        for name, entry in self._agents.items():
            agent = entry["instance"]
            if hasattr(agent, "capabilities") and capability in agent.capabilities:
                results.append((name, agent))
        return results

    def find_best_agent(self, task_type: str) -> Optional[str]:
        for name, entry in self._agents.items():
            agent = entry["instance"]
            if hasattr(agent, "can_handle") and agent.can_handle(task_type):
                return name
        return None

    def register_service(self, name: str, service: Any, description: str = "") -> None:
        self._services[name] = {
            "instance": service,
            "description": description,
            "registered_at": time.time(),
        }

    def get_service(self, name: str):
        entry = self._services.get(name)
        return entry["instance"] if entry else None

    def register_tool(self, name: str, func: Callable, description: str = "") -> None:
        self._tools[name] = {"func": func, "description": description}

    def register_plugin(self, name: str, plugin: Any) -> None:
        self._plugins[name] = {"instance": plugin, "loaded_at": time.time()}

    def on(self, event: str, handler: Callable) -> None:
        if event not in self._hooks:
            self._hooks[event] = []
        self._hooks[event].append(handler)

    def emit(self, event: str, *args, **kwargs) -> list:
        results = []
        for handler in self._hooks.get(event, []):
            try:
                results.append(handler(*args, **kwargs))
            except Exception as e:
                results.append(None)
        return results

    def get_all_status(self) -> dict:
        return {
            "uptime": time.time() - self._startup_time,
            "agents": {
                name: {
                    "status": entry["status"],
                    "registered_at": entry["registered_at"],
                }
                for name, entry in self._agents.items()
            },
            "services": list(self._services.keys()),
            "tools": list(self._tools.keys()),
            "plugins": list(self._plugins.keys()),
        }


registry = ComponentRegistry()