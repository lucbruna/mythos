import json
import ast
import textwrap
import logging
import threading
import inspect
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("tool_creator")


@dataclass
class CreatedTool:
    name: str
    description: str
    source_code: str
    params: List[str]
    created_at: float = 0.0
    calls: int = 0
    last_error: str = ""
    active: bool = True


class ToolCreator:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._created_tools: Dict[str, CreatedTool] = {}
        self._stats = {
            "total_created": 0,
            "total_calls": 0,
            "total_errors": 0,
        }

    def create_tool(self, name: str, description: str, code: str, params: List[str] = None) -> Optional[str]:
        try:
            tree = ast.parse(code)
            has_function = any(
                isinstance(n, ast.FunctionDef) and n.name == name
                for n in ast.walk(tree)
            )
            if not has_function:
                code = f"def {name}({', '.join(params or ['**kwargs'])}):\n{textwrap.indent(code, '    ')}"

            compiled = compile(code, f"<tool_{name}>", "exec")
            local_ns = {}
            exec(compiled, {"__builtins__": __builtins__}, local_ns)

            if name not in local_ns:
                for n in local_ns:
                    if callable(local_ns[n]):
                        func_name = n
                        break
                else:
                    return f"Function '{name}' not found in compiled code"
                name = func_name

            func = local_ns[name]
            if not callable(func):
                return f"'{name}' is not callable"

            sig = inspect.signature(func)
            detected_params = list(sig.parameters.keys())

            tool = CreatedTool(
                name=name,
                description=description,
                source_code=code,
                params=detected_params or (params or []),
                created_at=__import__('time').time(),
            )

            with self._lock:
                self._created_tools[name] = tool
                self._stats["total_created"] += 1

            self._register_in_tools(name, tool, func)
            return None
        except Exception as e:
            logger.warning(f"Tool creation failed for '{name}': {e}")
            return str(e)

    def _register_in_tools(self, name: str, tool: CreatedTool, func):
        try:
            from tools.tools import TOOLS
            TOOLS[name] = {
                "name": name,
                "description": tool.description,
                "function": func,
                "params": tool.params,
            }
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def call_tool(self, name: str, **kwargs) -> Dict:
        with self._lock:
            tool = self._created_tools.get(name)
            if not tool or not tool.active:
                return {"success": False, "error": f"Tool '{name}' not found or inactive"}
            tool.calls += 1
            self._stats["total_calls"] += 1

        try:
            from tools.tools import TOOLS
            if name in TOOLS:
                result = TOOLS[name]["function"](**kwargs)
                return result if isinstance(result, dict) else {"success": True, "output": str(result)}
        except Exception as e:
            with self._lock:
                tool.last_error = str(e)
                self._stats["total_errors"] += 1
            return {"success": False, "error": str(e)}

        return {"success": False, "error": "Tool not registered in TOOLS registry"}

    def list_tools(self) -> List[Dict]:
        with self._lock:
            return [
                {
                    "name": t.name,
                    "description": t.description,
                    "params": t.params,
                    "calls": t.calls,
                    "active": t.active,
                    "last_error": t.last_error,
                }
                for t in self._created_tools.values()
            ]

    def deactivate_tool(self, name: str) -> bool:
        with self._lock:
            if name in self._created_tools:
                self._created_tools[name].active = False
                return True
            return False

    def get_tool_code(self, name: str) -> Optional[str]:
        with self._lock:
            tool = self._created_tools.get(name)
            return tool.source_code if tool else None

    def get_stats(self) -> Dict:
        with self._lock:
            stats = dict(self._stats)
            stats["active_tools"] = sum(1 for t in self._created_tools.values() if t.active)
            stats["total_tools"] = len(self._created_tools)
            return stats


tool_creator = ToolCreator()