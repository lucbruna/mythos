"""
╔══════════════════════════════════════════════════════════════╗
║         INTERLEAVED REASONING - Think>Tool>Think Loop       ║
╚══════════════════════════════════════════════════════════════╝

Clone do Claude Agent interleaved thinking:
- Pensar → executar tool → ler resultado → pensar de novo
- Cada ciclo pode mudar a estrategia com base no resultado
- Tracking de raciocinio parcial entre ciclos
- Limite configurado de ciclos aninhados
"""

import time
import json
import logging
from typing import Optional, Callable, Dict, List, Any
from dataclasses import dataclass, field

logger = logging.getLogger("interleaved_reasoning")


@dataclass
class ReasoningStep:
    index: int
    thought: str
    tool_name: Optional[str] = None
    tool_params: Optional[Dict] = None
    tool_result: Any = None
    duration: float = 0.0
    tokens_used: int = 0


@dataclass
class ReasoningTrace:
    steps: List[ReasoningStep] = field(default_factory=list)
    final_answer: str = ""
    total_duration: float = 0.0
    total_tokens: int = 0
    completed: bool = False


class InterleavedReasoningEngine:
    """
    Motor de raciocinio intercalado (clone Claude Agent).
    Ciclo: think -> tool -> think -> tool -> final.
    """

    def __init__(self, max_cycles: int = 8, timeout: float = 120.0) -> None:
        self.max_cycles = max_cycles
        self.timeout = timeout
        self._trace = ReasoningTrace()
        self.on_think: Optional[Callable] = None
        self.on_tool_call: Optional[Callable] = None
        self.on_step: Optional[Callable] = None

    def execute(
        self,
        user_input: str,
        think_fn: Callable[[str, List[Dict]], str],
        tool_fn: Callable[[str, Dict], Any],
        available_tools: List[str],
        context: List[Dict] = None,
    ) -> ReasoningTrace:
        self._trace = ReasoningTrace()
        start = time.time()
        context = context or []
        context.append({"role": "user", "content": user_input})

        for cycle in range(self.max_cycles):
            if time.time() - start > self.timeout:
                self._trace.completed = False
                break

            prompt = self._build_prompt(cycle, available_tools, context)
            thought = think_fn(prompt, context)

            step = ReasoningStep(index=cycle, thought=thought)
            self._trace.steps.append(step)

            if self.on_think:
                self.on_think(thought)

            tool_call = self._parse_tool_call(thought)
            if not tool_call:
                step.tool_name = None
                step.tool_result = None
                self._trace.final_answer = self._extract_answer(thought)
                self._trace.completed = True
                break

            step.tool_name = tool_call["name"]
            step.tool_params = tool_call["params"]

            if self.on_tool_call:
                self.on_tool_call(step.tool_name, step.tool_params)

            result = tool_fn(step.tool_name, step.tool_params)
            step.tool_result = result
            step.duration = time.time() - (start + sum(s.duration for s in self._trace.steps[:-1]))

            context.append({"role": "assistant", "content": thought})
            context.append({"role": "tool", "content": json.dumps(result, default=str)[:3000]})

            if self.on_step:
                self.on_step(step)

        if not self._trace.completed and not self._trace.final_answer:
            self._trace.final_answer = self._extract_answer(
                self._trace.steps[-1].thought if self._trace.steps else ""
            ) or "Nao foi possivel completar o raciocinio."

        self._trace.total_duration = time.time() - start
        return self._trace

    def _build_prompt(self, cycle: int, tools: List[str], ctx: List[Dict]) -> str:
        lines = [
            "╔══════════════════════════════════════════════════╗",
            "║        RACIOCINIO INTERCALADO (Interleaved)      ║",
            "╚══════════════════════════════════════════════════╝",
            f"Ciclo {cycle + 1}/{self.max_cycles}",
            "",
            "PENSE em voz alta sobre o problema.",
            "Se precisar de mais informacoes, chame uma ferramenta no formato:",
            '  FERRAMENTA: nome_da_ferramenta | param1=valor1 | param2=valor2',
            "",
            "Se ja tiver a resposta final, escreva:",
            "  RESPOSTA: sua resposta aqui",
            "",
            "Ferramentas disponiveis: " + ", ".join(tools),
            "",
            "Pense passo a passo:",
        ]
        return "\n".join(lines)

    def _parse_tool_call(self, thought: str) -> Optional[Dict]:
        lines = thought.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line.upper().startswith("FERRAMENTA:"):
                parts = line[11:].strip().split("|")
                name = parts[0].strip()
                params = {}
                for p in parts[1:]:
                    if "=" in p:
                        k, v = p.split("=", 1)
                        params[k.strip()] = v.strip()
                return {"name": name, "params": params}
        return None

    def _extract_answer(self, thought: str) -> str:
        lines = thought.strip().split("\n")
        for line in lines:
            if line.upper().startswith("RESPOSTA:"):
                return line[9:].strip()
        return ""

    def get_trace_summary(self) -> Dict:
        return {
            "steps": len(self._trace.steps),
            "completed": self._trace.completed,
            "duration": round(self._trace.total_duration, 2),
            "final_answer": self._trace.final_answer[:200] if self._trace.final_answer else "",
            "tool_calls": sum(1 for s in self._trace.steps if s.tool_name),
        }

    def format_trace(self) -> str:
        lines = ["📋 **Trace de Raciocinio Intercalado:**", ""]
        for i, step in enumerate(self._trace.steps):
            lines.append(f"**Ciclo {i + 1}:**")
            lines.append(f"  💭 {step.thought[:200]}")
            if step.tool_name:
                lines.append(f"  🔧 Tool: {step.tool_name}")
                lines.append(f"  📥 Result: {str(step.tool_result)[:150]}")
            lines.append("")
        if self._trace.final_answer:
            lines.append(f"**Resposta Final:** {self._trace.final_answer[:500]}")
        lines.append(f"\n⏱ {self._trace.total_duration:.1f}s | {self._trace.total_tokens} tokens")
        return "\n".join(lines)