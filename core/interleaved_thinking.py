"""
╔══════════════════════════════════════════════════════════════╗
║     INTERLEAVED THINKING - Claude-style Think→Tool→Read Loop ║
║                                                              ║
║ Implements the Claude 4.7 Adaptive Reasoning pattern:        ║
║ 1. THINK: Analyze task, decide next action                   ║
║ 2. ACT: Execute a tool or delegate to an agent               ║
║ 3. READ: Observe the result                                  ║
║ 4. THINK again with new information                          ║
║ 5. Repeat until task is complete or max iterations reached   ║
║                                                              ║
║ Unlike simple tool calling, this loop:                       ║
║ - Maintains reasoning state across iterations                ║
║ - Dynamically adjusts strategy based on observations         ║
║ - Can spawn sub-agents mid-thought                           ║
║ - Self-corrects based on tool output                         ║
╚══════════════════════════════════════════════════════════════╝
"""

import json
import time
import logging
import threading
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class ThoughtPhase(Enum):
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ThoughtStep:
    """A single step in the interleaved thinking loop."""
    step_number: int
    phase: ThoughtPhase
    reasoning: str = ""
    action_taken: str = ""
    action_target: str = ""  # agent or tool name
    action_params: Dict = field(default_factory=dict)
    observation: str = ""
    elapsed_ms: float = 0.0
    success: bool = False


@dataclass
class ThinkingContext:
    """Accumulated state across the thinking loop."""
    original_task: str
    steps: List[ThoughtStep] = field(default_factory=list)
    gathered_facts: List[str] = field(default_factory=list)
    attempted_approaches: List[str] = field(default_factory=list)
    partial_results: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    final_answer: str = ""


class InterleavedThinking:
    """
    Claude-style interleaved thinking loop.
    
    The agent THINKs about what to do, ACTs by calling a tool or
    delegating to an agent, READs the result, and THINKs again
    with the new information.
    
    This is fundamentally different from simple tool calling because:
    1. The reasoning state accumulates across iterations
    2. The agent can dynamically change strategy
    3. Self-correction happens automatically
    4. Sub-agents can be spawned mid-thought
    """

    def __init__(self, max_iterations: int = 10,
                 min_confidence: float = 0.8,
                 timeout_seconds: float = 300):
        self._lock = threading.Lock()
        self._max_iterations = max_iterations
        self._min_confidence = min_confidence
        self._timeout = timeout_seconds
        self._llm_chat: Optional[Callable] = None
        self._tool_executor: Optional[Callable] = None
        self._agent_registry: Optional[Dict] = None
        self._stats = {
            "total_thinking_sessions": 0,
            "total_steps": 0,
            "successful_completions": 0,
            "timeout_exits": 0,
            "avg_steps_per_session": 0.0,
        }

    def set_llm(self, llm_chat_func: Callable):
        """Set the LLM chat function for reasoning."""
        self._llm_chat = llm_chat_func

    def set_tool_executor(self, tool_func: Callable):
        """Set the tool execution function."""
        self._tool_executor = tool_func

    def set_agent_registry(self, registry: Dict):
        """Set the agent registry for delegation."""
        self._agent_registry = registry

    def think(
        self,
        task: str,
        available_tools: List[Dict] = None,
        available_agents: List[str] = None,
        context: Dict = None,
        on_step: Callable = None,
    ) -> Dict:
        """
        Execute a task using interleaved thinking.
        
        Args:
            task: The task to accomplish
            available_tools: List of tool definitions
            available_agents: List of agent names
            context: Additional context
            on_step: Callback for each thinking step
            
        Returns:
            Dict with final_answer, steps, confidence, etc.
        """
        start_time = time.time()
        thinking_ctx = ThinkingContext(original_task=task)

        if available_tools is None:
            available_tools = []
        if available_agents is None:
            available_agents = list(
                (self._agent_registry or {}).keys()
            )

        for iteration in range(self._max_iterations):
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self._timeout:
                logger.warning("Interleaved thinking timed out after %.1fs", elapsed)
                with self._lock:
                    self._stats["timeout_exits"] += 1
                break

            step_num = iteration + 1

            # ═══ PHASE 1: THINK ═══
            _emit("🧠", f"Pensando (iteração {step_num})...", on_step)
            reasoning, action, target, params = self._think_phase(
                task, thinking_ctx, available_tools, available_agents
            )

            step = ThoughtStep(
                step_number=step_num,
                phase=ThoughtPhase.THINKING,
                reasoning=reasoning,
            )

            # Check if thinking concluded the task
            if action == "completed":
                step.phase = ThoughtPhase.COMPLETED
                step.observation = reasoning
                step.success = True
                thinking_ctx.steps.append(step)
                thinking_ctx.final_answer = reasoning
                thinking_ctx.confidence = 1.0
                break

            # Check if thinking detected failure
            if action == "failed":
                step.phase = ThoughtPhase.FAILED
                step.observation = reasoning
                step.success = False
                thinking_ctx.steps.append(step)
                thinking_ctx.final_answer = reasoning
                thinking_ctx.confidence = 0.0
                break

            step.action_taken = action
            step.action_target = target
            step.action_params = params

            # ═══ PHASE 2: ACT ═══
            _emit("⚡", f"Executando: {action}({target})...", on_step)
            step.phase = ThoughtPhase.ACTING
            action_start = time.time()

            try:
                result = self._act_phase(action, target, params)
                step.elapsed_ms = (time.time() - action_start) * 1000
                step.success = result.get("success", False)
            except Exception as e:
                result = {"success": False, "error": str(e)}
                step.elapsed_ms = (time.time() - action_start) * 1000
                step.success = False

            # ═══ PHASE 3: OBSERVE ═══
            _emit("👁️", "Observando resultado...", on_step)
            step.phase = ThoughtPhase.OBSERVING

            observation = self._observe_phase(result, action, target)
            step.observation = observation

            # Accumulate facts
            if step.success:
                thinking_ctx.gathered_facts.append(
                    f"{action}({target}) → {observation[:200]}"
                )
            else:
                thinking_ctx.attempted_approaches.append(
                    f"{action}({target}) FAILED: {observation[:200]}"
                )
                thinking_ctx.partial_results[f"failed_{step_num}"] = {
                    "action": action, "target": target,
                    "error": observation[:500],
                }

            thinking_ctx.steps.append(step)
            thinking_ctx.confidence = self._calculate_confidence(thinking_ctx)

            with self._lock:
                self._stats["total_steps"] += 1

            _emit("📊", f"Confiança: {thinking_ctx.confidence:.0%}", on_step)

            # Check if confidence is high enough
            if thinking_ctx.confidence >= self._min_confidence:
                thinking_ctx.final_answer = self._synthesize_answer(thinking_ctx)
                break

        # Final synthesis
        if not thinking_ctx.final_answer:
            thinking_ctx.final_answer = self._synthesize_answer(thinking_ctx)

        # Update stats
        with self._lock:
            self._stats["total_thinking_sessions"] += 1
            if thinking_ctx.confidence >= self._min_confidence:
                self._stats["successful_completions"] += 1
            total = self._stats["total_thinking_sessions"]
            self._stats["avg_steps_per_session"] = (
                (self._stats["avg_steps_per_session"] * (total - 1) +
                 len(thinking_ctx.steps)) / total
            )

        return {
            "success": thinking_ctx.confidence >= self._min_confidence,
            "final_answer": thinking_ctx.final_answer,
            "confidence": thinking_ctx.confidence,
            "iterations": len(thinking_ctx.steps),
            "steps": [
                {
                    "step": s.step_number,
                    "phase": s.phase.value,
                    "reasoning": s.reasoning[:300],
                    "action": f"{s.action_taken}({s.action_target})" if s.action_taken else "",
                    "observation": s.observation[:300],
                    "success": s.success,
                    "elapsed_ms": round(s.elapsed_ms, 1),
                }
                for s in thinking_ctx.steps
            ],
            "gathered_facts": thinking_ctx.gathered_facts,
            "attempted_approaches": thinking_ctx.attempted_approaches,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }

    # ─── Phase Implementations ──────────────────────────────

    def _think_phase(
        self,
        task: str,
        ctx: ThinkingContext,
        tools: List[Dict],
        agents: List[str],
    ) -> tuple:
        """
        THINK phase: Analyze the task and decide the next action.
        
        Returns: (reasoning, action, target, params)
        action can be: "delegate", "tool", "completed", "failed"
        """
        if not self._llm_chat:
            return self._think_rule_based(task, ctx, tools, agents)

        # Build the thinking prompt
        facts_text = "\n".join(f"  - {f}" for f in ctx.gathered_facts[-10:])
        failures_text = "\n".join(f"  - {f}" for f in ctx.attempted_approaches[-5:])
        
        tools_desc = "\n".join(
            f"  - {t.get('name', 'unknown')}: {t.get('description', '')}"
            for t in tools[:15]
        )
        agents_desc = ", ".join(agents[:10])

        thinking_prompt = f"""You are an AI agent performing interleaved thinking to solve a task.

TASK: {task}

WHAT YOU'VE LEARNED SO FAR:
{facts_text or '  (nothing yet)'}

WHAT HAS FAILED:
{failures_text or '  (nothing yet)'}

AVAILABLE TOOLS:
{tools_desc or '  (none)'}

AVAILABLE AGENTS:
{agents_desc or '  (none)'}

Think step by step. Decide your NEXT action.

Respond with a JSON object:
{{
  "reasoning": "Your analysis of the situation and what to do next",
  "action": "delegate" | "tool" | "completed" | "failed",
  "target": "agent_name or tool_name or empty if completed/failed",
  "params": {{}},
  "answer": "final answer if action is completed"
}}

Rules:
- If you have enough information to answer, use "completed"
- If you've tried everything and failed, use "failed"
- Prefer delegating to specialized agents for complex sub-tasks
- Use tools for specific actions (search, execute, read file)
- Each step should make progress toward the goal"""

        messages = [{"role": "user", "content": thinking_prompt}]
        
        try:
            response = self._llm_chat(messages, max_tokens=1000, temperature=0.3)
            if not response:
                return self._think_rule_based(task, ctx, tools, agents)
            
            # Parse JSON response
            response = response.strip()
            if response.startswith("```"):
                response = response.split("\n", 1)[1]
                if response.endswith("```"):
                    response = response[:-3]
            
            parsed = json.loads(response)
            action = parsed.get("action", "failed")
            target = parsed.get("target", "")
            params = parsed.get("params", {})
            reasoning = parsed.get("reasoning", "")
            
            if action == "completed":
                return (parsed.get("answer", reasoning), "completed", "", {})
            
            return (reasoning, action, target, params)
            
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to parse LLM thinking response: %s", e)
            return self._think_rule_based(task, ctx, tools, agents)

    def _think_rule_based(
        self,
        task: str,
        ctx: ThinkingContext,
        tools: List[Dict],
        agents: List[str],
    ) -> tuple:
        """Fallback rule-based thinking when LLM is not available."""
        # Deadlock guard: if no progress after 2 attempts, break
        total_attempts = len(ctx.gathered_facts) + len(ctx.attempted_approaches)
        if total_attempts > 0 and len(ctx.gathered_facts) == 0 and len(ctx.attempted_approaches) >= 2:
            return (
                "Nenhuma ação produziu resultado após múltiplas tentativas.",
                "failed", "", {},
            )

        # Simple heuristic: if no facts gathered yet, try to delegate
        if not ctx.gathered_facts and agents:
            primary_agent = agents[0]
            return (
                f"Nenhuma informação coletada ainda. Delegando para {primary_agent}.",
                "delegate",
                primary_agent,
                {"description": task, "type": "general"},
            )
        
        # If we have some facts but confidence is low, try a different agent
        if ctx.gathered_facts and len(ctx.attempted_approaches) < len(agents):
            next_idx = len(ctx.attempted_approaches)
            if next_idx < len(agents):
                agent = agents[next_idx]
                return (
                    f"Tentativa anterior insuficiente. Delegando para {agent}.",
                    "delegate",
                    agent,
                    {"description": task, "type": "general"},
                )
        
        # If all agents tried, synthesize what we have
        if ctx.gathered_facts:
            return (
                "Todos os agentes foram consultados. Sintetizando resultado.",
                "completed",
                "",
                {},
            )
        
        return (
            "Nenhuma ação possível disponível.",
            "failed",
            "",
            {},
        )

    def _act_phase(self, action: str, target: str, params: Dict) -> Dict:
        """ACT phase: Execute the decided action."""
        if action == "delegate":
            return self._delegate_to_agent(target, params)
        elif action == "tool":
            return self._execute_tool(target, params)
        else:
            return {"success": False, "error": f"Unknown action: {action}"}

    def _delegate_to_agent(self, agent_name: str, params: Dict) -> Dict:
        """Delegate to an agent and return the result."""
        if not self._agent_registry:
            return {"success": False, "error": "No agent registry"}
        
        agent = self._agent_registry.get(agent_name)
        if not agent:
            return {"success": False, "error": f"Agent '{agent_name}' not found"}
        
        try:
            task = params.copy()
            if "description" not in task:
                task["description"] = params.get("query", "")
            result = agent.receive_task(task)
            return result
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _execute_tool(self, tool_name: str, params: Dict) -> Dict:
        """Execute a tool and return the result."""
        if not self._tool_executor:
            return {"success": False, "error": "No tool executor"}
        
        try:
            result = self._tool_executor(tool_name, **params)
            return result if isinstance(result, dict) else {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _observe_phase(self, result: Dict, action: str, target: str) -> str:
        """OBSERVE phase: Extract meaningful observation from result."""
        if result.get("success"):
            # Extract key information
            output = result.get("output", result.get("result", ""))
            message = result.get("message", "")
            content = result.get("content", "")
            
            observation = output or message or content or json.dumps(result, ensure_ascii=False)
            if len(observation) > 500:
                observation = observation[:500] + "..."
            return f"✅ Sucesso: {observation}"
        else:
            error = result.get("error", "Unknown error")
            return f"❌ Falha: {error}"

    def _calculate_confidence(self, ctx: ThinkingContext) -> float:
        """Calculate overall confidence based on gathered information."""
        if not ctx.gathered_facts:
            return 0.0
        
        # Base confidence from successful actions
        success_ratio = len(ctx.gathered_facts) / max(
            1, len(ctx.gathered_facts) + len(ctx.attempted_approaches)
        )
        
        # Boost if we have substantial facts
        fact_boost = min(0.3, len(ctx.gathered_facts) * 0.1)
        
        # Penalty for failed attempts
        failure_penalty = min(0.4, len(ctx.attempted_approaches) * 0.15)
        
        confidence = 0.3 + (success_ratio * 0.4) + fact_boost - failure_penalty
        return max(0.0, min(1.0, confidence))

    def _synthesize_answer(self, ctx: ThinkingContext) -> str:
        """Synthesize a final answer from gathered facts."""
        if ctx.gathered_facts:
            parts = ["## Resultado do Raciocínio Interleaved\n"]
            parts.append(f"**Tarefa:** {ctx.original_task}\n")
            parts.append(f"**Iterações:** {len(ctx.steps)}\n")
            parts.append(f"**Confiança:** {ctx.confidence:.0%}\n")
            parts.append("\n### Informações Coletadas:")
            for fact in ctx.gathered_facts:
                parts.append(f"- {fact}")
            if ctx.attempted_approaches:
                parts.append("\n### Tentativas que Falharam:")
                for attempt in ctx.attempted_approaches:
                    parts.append(f"- {attempt}")
            return "\n".join(parts)
        
        return f"Tarefa não concluída: {ctx.original_task}"

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


def _emit(icon: str, message: str, callback: Optional[Callable] = None):
    """Emit a progress event."""
    if callback:
        try:
            callback({"icon": icon, "message": message})
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
    logger.info("[Thinking] %s %s", icon, message)


# Singleton
interleaved_thinking = InterleavedThinking()
