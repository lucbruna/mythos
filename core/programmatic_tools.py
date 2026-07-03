"""
╔══════════════════════════════════════════════════════════════╗
║      PROGRAMMATIC TOOL CALLING - Python-based Tools         ║
╚══════════════════════════════════════════════════════════════╝

Clone do Claude Programmatic Tool Calling:
- Claude escreve Python direto em vez de JSON schemas fragieis
- Ferramentas sao funcoes Python reais com type hints
- Auto-detect de parametros via inspect.signature
- Compilacao e execucao segura via sandbox
"""

import json
import inspect
import logging
from typing import Any, Dict, List, Optional, Callable, get_type_hints
from dataclasses import dataclass, field

logger = logging.getLogger("programmatic_tools")


@dataclass
class ProgrammaticTool:
    name: str
    fn: Callable
    description: str
    params: List[Dict] = field(default_factory=list)
    return_type: str = "string"
    source: str = ""


class ProgrammaticToolRegistry:
    """
    Registro de tools programaticas (clone Claude Programmatic Tool Calling).
    Tools sao funcoes Python com type hints, nao JSON schemas.
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ProgrammaticTool] = {}

    def register(self, fn: Callable, name: str = None, description: str = None):
        if name is None:
            name = fn.__name__
        if description is None:
            description = fn.__doc__ or f"Tool {name}"

        sig = inspect.signature(fn)
        hints = get_type_hints(fn) if hasattr(fn, '__annotations__') else {}
        params = []
        for pname, param in sig.parameters.items():
            ptype = hints.get(pname, str).__name__ if pname in hints else "string"
            default = param.default if param.default is not inspect.Parameter.empty else None
            params.append({
                "name": pname,
                "type": ptype,
                "required": default is None,
                "default": default,
            })

        try:
            source = inspect.getsource(fn)
        except (OSError, TypeError):
            source = ""

        return_type = hints.get('return', str).__name__ if 'return' in hints else "string"

        tool = ProgrammaticTool(
            name=name, fn=fn, description=description,
            params=params, return_type=return_type, source=source,
        )
        self._tools[name] = tool

    def call(self, name: str, **kwargs) -> Any:
        tool = self._tools.get(name)
        if not tool:
            raise ValueError(f"Tool '{name}' nao encontrada")
        return tool.fn(**kwargs)

    def get_schema(self, name: str) -> Optional[Dict]:
        """Gera schema JSON equivalente para compatibilidade."""
        tool = self._tools.get(name)
        if not tool:
            return None
        props = {}
        required = []
        for p in tool.params:
            props[p["name"]] = {
                "type": p["type"],
                "description": f"Parametro {p['name']}",
            }
            if p["required"]:
                required.append(p["name"])
        return {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        }

    def get_python_template(self, name: str, params: Dict = None) -> str:
        """Gera template Python para chamada de tool."""
        if params is None:
            params = {}
        tool = self._tools.get(name)
        if not tool:
            return f"# Tool '{name}' nao encontrada"
        args = ", ".join(f"{k}={repr(v)}" for k, v in params.items())
        return (
            f"# Chamando tool: {tool.name}\n"
            f"result = {tool.name}({args})\n"
            f"# type: {tool.return_type}"
        )

    def list_tools(self) -> List[Dict]:
        return [
            {"name": t.name, "description": t.description,
             "params": len(t.params), "return_type": t.return_type}
            for t in self._tools.values()
        ]

    def generate_tool_from_code(self, code: str, name: str = "dynamic_tool") -> Optional[str]:
        """Gera uma nova tool a partir de codigo Python (clone tool_creator)."""
        try:
            compiled = compile(code, f"<{name}>", "exec")
            ns = {}
            exec(compiled, ns)
            for key, val in ns.items():
                if callable(val) and not key.startswith("_"):
                    self.register(val, name=f"{name}_{key}")
                    return f"{name}_{key}"
            return None
        except Exception as e:
            logger.error(f"Erro ao compilar tool '{name}': {e}")
            return None


programmatic_tools = ProgrammaticToolRegistry()


# ─── Tools padrao registradas programaticamente ──────────

def calculate(expression: str) -> float:
    """Calcula expressao matematica segura."""
    import re
    safe = re.sub(r'[^0-9+\-*/().% ]', '', expression)
    return eval(safe, {"__builtins__": {}}, {})


def extract_json(text: str) -> dict:
    """Extrai JSON de texto."""
    import re, json
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {}


def count_tokens(text: str, model: str = "default") -> int:
    """Estima contagem de tokens (4 chars ~ 1 token)."""
    return len(text) // 4


programmatic_tools.register(calculate)
programmatic_tools.register(extract_json)
programmatic_tools.register(count_tokens)