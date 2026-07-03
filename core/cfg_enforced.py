"""
╔══════════════════════════════════════════════════════════════╗
║           CFG-ENFORCED OUTPUTS - Grammar Constraints        ║
╚══════════════════════════════════════════════════════════════╝

Clone do OpenAI Strict Mode / CFG constraints:
- Gramatica forca JSON valido no nivel de tokens
- Validacao pos-generacao com retry automatico
- Schema compilation para constraints via regex e parsing
- Fallback: se CFG falha, usa validacao pos-hoc com retry
"""

import json
import re
import logging
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field

logger = logging.getLogger("cfg_enforced")


@dataclass
class OutputSchema:
    type: str = "json"  # json | json_array | text | number | boolean
    properties: Dict[str, Dict] = field(default_factory=dict)
    required: List[str] = field(default_factory=list)
    description: str = ""


class CFGEnforcer:
    """
    Forcador de output via grammar/constraints (clone OpenAI Strict Mode).
    Usa regex + validacao pos-hoc (em vez de logprobs-level CFG,
    que requer acesso ao backend).
    """

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries
        self._schemas: Dict[str, OutputSchema] = {}
        self._patterns: Dict[str, str] = {}

    def register_schema(self, name: str, schema: OutputSchema):
        self._schemas[name] = schema
        self._patterns[name] = self._compile_pattern(schema)

    def register_json_schema(self, name: str, json_schema: Dict):
        props = json_schema.get("properties", {})
        required = json_schema.get("required", [])
        schema = OutputSchema(
            type="json", properties=props, required=required,
            description=json_schema.get("description", ""),
        )
        self.register_schema(name, schema)

    def enforce(self, name: str, text: str, model_fn: Callable = None) -> Any:
        """Forca output conforme schema, com retry automatico."""
        schema = self._schemas.get(name)
        if not schema:
            return text

        for attempt in range(self.max_retries):
            parsed = self._parse_and_validate(text, schema)
            if parsed is not None:
                return parsed

            if model_fn and attempt < self.max_retries - 1:
                prompt = (
                    f"Seu output anterior nao seguiu o formato obrigatorio.\n"
                    f"Formato esperado: {schema.description or schema.type}\n"
                    f"Campos obrigatorios: {schema.required}\n"
                    f"Por favor, corrija sua resposta.\n"
                    f"Output invalido:\n{text[:500]}"
                )
                text = model_fn(prompt)

        logger.warning(f"CFG falhou apos {self.max_retries} tentativas para schema '{name}'")
        return self._fallback(schema)

    def _compile_pattern(self, schema: OutputSchema) -> str:
        if schema.type == "json":
            props = []
            for pname, pdef in schema.properties.items():
                ptype = pdef.get("type", "string")
                props.append(f'"{pname}"\\s*:\\s*{self._type_pattern(ptype)}')
            return r'\{' + r'\s*'.join(props) + r'\}'
        return ""

    def _type_pattern(self, ptype: str) -> str:
        return {
            "string": '"[^"]*"',
            "number": r'-?\d+\.?\d*',
            "integer": r'-?\d+',
            "boolean": r'true|false',
            "array": r'\[.*?\]',
        }.get(ptype, '"[^"]*"')

    def _parse_and_validate(self, text: str, schema: OutputSchema) -> Optional[Any]:
        if schema.type == "json":
            return self._validate_json(text, schema)
        elif schema.type == "json_array":
            return self._validate_json_array(text)
        elif schema.type == "number":
            return self._validate_number(text)
        elif schema.type == "boolean":
            return self._validate_boolean(text)
        return text

    def _validate_json(self, text: str, schema: OutputSchema) -> Optional[Dict]:
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if not json_match:
            return None
        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return None
        for field in schema.required:
            if field not in data:
                return None
        return data

    def _validate_json_array(self, text: str) -> Optional[List]:
        arr_match = re.search(r'\[.*\]', text, re.DOTALL)
        if not arr_match:
            return None
        try:
            return json.loads(arr_match.group())
        except json.JSONDecodeError:
            return None

    def _validate_number(self, text: str) -> Optional[float]:
        match = re.search(r'-?\d+\.?\d*', text)
        return float(match.group()) if match else None

    def _validate_boolean(self, text: str) -> Optional[bool]:
        if "true" in text.lower():
            return True
        if "false" in text.lower():
            return False
        return None

    def _fallback(self, schema: OutputSchema) -> Any:
        if schema.type == "json":
            return {k: "" for k in schema.required}
        elif schema.type == "json_array":
            return []
        elif schema.type == "number":
            return 0
        elif schema.type == "boolean":
            return False
        return ""

    def get_schemas_summary(self) -> List[Dict]:
        return [
            {"name": n, "type": s.type, "required": s.required}
            for n, s in self._schemas.items()
        ]


# Padroes de output pre-definidos (como no Strict Mode do OpenAI)
PREDEFINED_SCHEMAS = {
    "tool_call": OutputSchema(
        type="json",
        properties={
            "tool": {"type": "string"},
            "params": {"type": "object"},
        },
        required=["tool", "params"],
        description="JSON com tool e params",
    ),
    "code_block": OutputSchema(
        type="json",
        properties={
            "language": {"type": "string"},
            "code": {"type": "string"},
            "explanation": {"type": "string"},
        },
        required=["language", "code"],
        description="JSON com language, code e explanation opcional",
    ),
    "search_result": OutputSchema(
        type="json",
        properties={
            "query": {"type": "string"},
            "results": {"type": "array"},
            "summary": {"type": "string"},
        },
        required=["results", "summary"],
        description="JSON com array de results e summary",
    ),
}

cfg_enforcer = CFGEnforcer()
for name, schema in PREDEFINED_SCHEMAS.items():
    cfg_enforcer.register_schema(name, schema)