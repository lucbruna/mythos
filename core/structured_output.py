"""
Structured Output Engine - Grammar-based JSON Generation.

Gera saídas JSON 100% válidas usando constraints no nível de geração:
1. Grammar-based: Usa GBNF grammar do llama.cpp para forçar JSON válido
2. Schema validation: Valida contra JSON Schema após geração
3. Auto-retry: Se falhar, tenta novamente com schema explícito
4. Fallback: Regex-based JSON extraction para modelos sem suporte grammar
"""

import json
import logging
logger = logging.getLogger(__name__)
import re
import threading
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass, field, asdict


@dataclass
class StructuredResult:
    content: Any = None
    success: bool = False
    error: str = ""
    schema_used: str = ""
    method: str = "grammar"
    attempts: int = 1
    latency_ms: float = 0.0


class StructuredOutputEngine:
    """
    Garante que o LLM produza JSON válido.

    Métodos (em ordem de preferência):
    1. Grammar (GBNF) - mais rápido, 100% preciso
    2. response_format json_object - OpenAI compatível
    3. Regex extraction - fallback universal
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = {
            "total_calls": 0,
            "grammar_success": 0,
            "json_mode_success": 0,
            "regex_fallback": 0,
            "failures": 0,
        }

    def generate_grammar(self, schema: Dict) -> str:
        """Generate GBNF grammar from a JSON schema."""
        def _type_rule(name: str, schema_part: Dict) -> str:
            if "enum" in schema_part:
                vals = " | ".join(
                    f'"{v}"' if isinstance(v, str) else str(v)
                    for v in schema_part["enum"]
                )
                return f"{name} ::= {vals}"
            
            t = schema_part.get("type", "string")
            if t == "object":
                return _object_rule(name, schema_part)
            elif t == "array":
                items = schema_part.get("items", {})
                item_rule = _type_rule(f"{name}_item", items)
                return f"{name} ::= \"[\" \" \"? {name}_item (\",\" \" \"? {name}_item)* \" \"? \"]\""
            elif t == "string":
                return f'{name} ::= "\\"" ( [^"\\\\] | "\\\\" [\\\\/bfnrt] )* "\\""'
            elif t in ("number", "integer"):
                return f'{name} ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)?'
            elif t == "boolean":
                return f"{name} ::= \"true\" | \"false\""
            return f'{name} ::= "\\"" ( [^"\\\\] | "\\\\" [\\\\/bfnrt] )* "\\""'

        def _object_rule(name: str, schema_part: Dict):
            props = schema_part.get("properties", {})
            required = schema_part.get("required", list(props.keys()))
            if not props:
                return name + ' ::= "{" "}"'
            
            rules = []
            pairs = []
            for prop_name in required:
                prop_schema = props[prop_name]
                rule_name = f"{name}_{prop_name}"
                rules.append(_type_rule(rule_name, prop_schema))
                pairs.append(f'"{prop_name}" " "? ":" " "? {rule_name}')
            
            # Optional properties
            optional_props = [p for p in props if p not in required]
            optional_pairs = []
            for prop_name in optional_props:
                prop_schema = props[prop_name]
                rule_name = f"{name}_{prop_name}"
                rules.append(_type_rule(rule_name, prop_schema))
                optional_pairs.append(f'" "? "," " "? "{prop_name}" " "? ":" " "? {rule_name}')
            
            # Simple case: single required prop
            if len(pairs) == 1:
                obj_rule = name + ' ::= "{" " "? ' + pairs[0] + ' " "? "}"'
            elif len(pairs) > 1:
                first = pairs[0]
                rest = '", " "?'.join(pairs[1:])
                obj_rule = name + ' ::= "{" " "? ' + first + ' " "? (", " "?" ' + rest + ')* " "? "}"'
            else:
                obj_rule = name + ' ::= "{" " "? "}"'
            
            if optional_pairs:
                for op in optional_pairs:
                    obj_rule += '\n' + name + '_opt_' + str(optional_pairs.index(op)) + ' ::= ' + op
                all_str = "\n".join(rules) + "\n" + obj_rule
                return all_str
            
            return "\n".join(rules) + "\n" + obj_rule

        root_name = "root"
        grammar = _object_rule(root_name, schema)
        return f"root ::= {root_name}\n{grammar}"

    def extract_json_regex(self, text: str) -> Optional[Dict]:
        """Extract JSON from text using regex (fallback)."""
        # Try ```json ... ``` first
        pattern1 = r'```(?:json)?\s*\n?(.*?)\n?```'
        for match in re.finditer(pattern1, text, re.DOTALL):
            try:
                return json.loads(match.group(1).strip())
            except (json.JSONDecodeError, ValueError):
                continue
        
        # Try {...} or [...]
        for pattern in [r'(\{.*\})', r'(\[.*\])']:
            for match in re.finditer(pattern, text, re.DOTALL):
                try:
                    return json.loads(match.group(1).strip())
                except (json.JSONDecodeError, ValueError):
                    continue
        
        return None

    def validate_against_schema(self, data: Any, schema: Dict) -> bool:
        """Validate data against a JSON schema (basic validation)."""
        schema_type = schema.get("type")
        if schema_type == "object" and isinstance(data, dict):
            props = schema.get("properties", {})
            required = schema.get("required", [])
            for req in required:
                if req not in data:
                    return False
            for key, value in data.items():
                if key in props:
                    prop_schema = props[key]
                    prop_type = prop_schema.get("type")
                    if prop_type == "string" and not isinstance(value, str):
                        return False
                    elif prop_type in ("number", "integer") and not isinstance(value, (int, float)):
                        return False
                    elif prop_type == "boolean" and not isinstance(value, bool):
                        return False
                    elif prop_type == "array" and not isinstance(value, list):
                        return False
            return True
        elif schema_type == "array" and isinstance(data, list):
            return True
        elif schema_type == "string" and isinstance(data, str):
            return True
        elif schema_type in ("number", "integer") and isinstance(data, (int, float)):
            return True
        elif schema_type == "boolean" and isinstance(data, bool):
            return True
        return schema_type is None

    def generate(
        self,
        llm_chat_func,
        messages: list,
        schema: Dict,
        max_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> StructuredResult:
        """
        Generate structured JSON output using best available method.

        Args:
            llm_chat_func: Function that takes (messages, **kwargs) and returns str
            messages: Chat messages
            schema: JSON Schema dict
            max_tokens: Max tokens for generation
            temperature: Temperature (lower = more deterministic)

        Returns:
            StructuredResult with parsed JSON content
        """
        start = time.time()
        result = StructuredResult()
        result.schema_used = json.dumps(schema, ensure_ascii=False)

        with self._lock:
            self._stats["total_calls"] += 1

        # ─── Method 1: Grammar (GBNF) ───
        try:
            grammar = self.generate_grammar(schema)
            response = llm_chat_func(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                grammar=grammar,
            )
            if response:
                parsed = self.extract_json_regex(response)
                if parsed is not None:
                    if self.validate_against_schema(parsed, schema):
                        result.content = parsed
                        result.success = True
                        result.method = "grammar"
                        with self._lock:
                            self._stats["grammar_success"] += 1
                        result.latency_ms = (time.time() - start) * 1000
                        return result
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # ─── Method 2: JSON mode ───
        try:
            response = llm_chat_func(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                force_json=True,
            )
            if response:
                parsed = self.extract_json_regex(response)
                if parsed is not None:
                    if self.validate_against_schema(parsed, schema):
                        result.content = parsed
                        result.success = True
                        result.method = "json_mode"
                        with self._lock:
                            self._stats["json_mode_success"] += 1
                        result.latency_ms = (time.time() - start) * 1000
                        return result
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # ─── Method 3: Regex extraction (universal fallback) ───
        for attempt in range(2):
            try:
                response = llm_chat_func(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                if response:
                    parsed = self.extract_json_regex(response)
                    if parsed is not None:
                        if self.validate_against_schema(parsed, schema):
                            result.content = parsed
                            result.success = True
                            result.method = "regex"
                            with self._lock:
                                self._stats["regex_fallback"] += 1
                            result.latency_ms = (time.time() - start) * 1000
                            return result
                # Retry with more explicit instruction
                messages = messages + [{
                    "role": "user",
                    "content": "Responda APENAS com JSON válido seguindo este schema: " + json.dumps(schema, ensure_ascii=False)
                }]
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        # ─── All methods failed ───
        result.error = "All JSON generation methods failed"
        result.attempts = 3
        with self._lock:
            self._stats["failures"] += 1
        result.latency_ms = (time.time() - start) * 1000
        return result

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


structured_output = StructuredOutputEngine()