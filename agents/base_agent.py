import json
import time
import os
import threading
from typing import Optional, Callable, Dict, Any, List

from core import config
from tools.tools import call_tool
from core.learning import learning


class BaseAgent:
    def __init__(self, name: str, role: str, description: str) -> None:
        self.name = name
        self.role = role
        self.description = description
        self.memory = []
        self.capabilities = []
        self.skills = {}
        self.parent_orchestrator = None
        self.sub_agents = []
        self.is_busy = False
        self.task_queue = []
        self.confidence = 0.5
        self.total_tasks = 0
        self.successful_tasks = 0
        self.last_task_time = 0
        self._llm_intelligence = None  # Lazy-loaded
        self._delegation_history: List[Dict] = []

        self.on_thinking: Optional[Callable] = None
        self.on_tool_call: Optional[Callable] = None
        self.on_tool_result: Optional[Callable] = None
        self.on_status: Optional[Callable] = None

    def receive_task(self, task: dict) -> dict:
        self.total_tasks += 1
        self.is_busy = True
        self.last_task_time = time.time()

        if self.on_status:
            self.on_status(f"{self.name} recebeu tarefa: {task.get('type', 'unknown')}")

        result = self.execute_task(task)

        self.is_busy = False
        return result

    def execute_task(self, task: dict) -> dict:
        return {"success": False, "error": f"{self.name} não implementou execute_task"}

    # ─── LLM Intelligence ─────────────────────────────────────

    def _get_llm(self):
        """Lazy-load the LLM intelligence layer."""
        if self._llm_intelligence is None:
            try:
                from core.llm_intelligence import llm_intelligence
                self._llm_intelligence = llm_intelligence
            except ImportError:
                return None
        return self._llm_intelligence

    def think(self, prompt: str, context: str = "", task_type: str = "general",
              max_tokens: int = None, temperature: float = None) -> str:
        """Use LLM to reason about a problem. Returns the LLM response content."""
        llm = self._get_llm()
        if not llm:
            return ""
        response = llm.think(
            agent_name=self.name,
            prompt=prompt,
            context=context,
            task_type=task_type,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.content if response.success else ""

    def think_json(self, prompt: str, context: str = "") -> Optional[Dict]:
        """Use LLM to reason and return parsed JSON."""
        raw = self.think(prompt, context, max_tokens=4096)
        if not raw:
            return None
        try:
            text = raw.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
            return json.loads(text)
        except (json.JSONDecodeError, IndexError):
            return None

    # ─── Delegation ───────────────────────────────────────────

    def delegate_to(self, agent_name: str, task: dict) -> dict:
        """Delegate a sub-task to another agent via the orchestrator."""
        if self.parent_orchestrator:
            self._delegation_history.append({
                "from": self.name,
                "to": agent_name,
                "task_type": task.get("type", ""),
                "timestamp": time.time(),
            })
            return self.parent_orchestrator.delegate_task(agent_name, task)
        return {"success": False, "error": "Sem orquestrador"}

    def ask_agent(self, agent_name: str, question: str, context: str = "") -> Dict:
        """Ask another agent a question and get a response."""
        task = {
            "type": "query",
            "description": question,
            "params": {"query": question, "context": context, "from_agent": self.name},
        }
        return self.delegate_to(agent_name, task)

    def chain_delegation(self, chain: List[Dict]) -> List[Dict]:
        """Execute a chain of delegations where each agent passes results to the next."""
        results = []
        accumulated_context = ""
        for step in chain:
            agent_name = step.get("agent", "")
            task_desc = step.get("description", "")
            if accumulated_context:
                task_desc += f"\n\n[Context from previous agents]:\n{accumulated_context[:2000]}"
            result = self.delegate_to(agent_name, {
                "type": step.get("type", "general"),
                "description": task_desc,
                "params": step.get("params", {}),
            })
            results.append({"agent": agent_name, "result": result})
            if result.get("success"):
                accumulated_context += f"\n[{agent_name}]: {json.dumps(result, ensure_ascii=False)[:1000]}"
        return results

    def request_help(self, from_agent: str, task: dict) -> dict:
        """Handle an incoming delegation request from another agent."""
        task["delegated_by"] = from_agent
        return self.receive_task(task)

    def learn_from_result(self, task: dict, result: dict):
        if result.get("success"):
            self.successful_tasks += 1
            self.confidence = min(1.0, self.confidence + 0.02)

            entry = {
                "agent": self.name,
                "task_type": task.get("type", ""),
                "task_description": task.get("description", ""),
                "timestamp": time.time(),
                "success": True
            }
            self.memory.append(entry)

    def get_status(self) -> dict:
        return {
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "is_busy": self.is_busy,
            "queue_size": len(self.task_queue),
            "total_tasks": self.total_tasks,
            "successful_tasks": self.successful_tasks,
            "success_rate": f"{(self.successful_tasks / max(self.total_tasks, 1)) * 100:.0f}%",
            "confidence": f"{self.confidence:.0%}",
            "capabilities": self.capabilities,
            "skills": list(self.skills.keys()),
            "memory_size": len(self.memory)
        }

    def add_skill(self, name: str, function):
        self.skills[name] = function

    def can_handle(self, task_type: str) -> bool:
        return task_type in self.capabilities

    def receive_message(self, message) -> dict:
        from core.message_bus import AgentMessage
        action = message.action
        payload = message.payload

        if action == "ping":
            return {"status": "alive", "agent": self.name, "timestamp": time.time()}
        elif action == "status":
            return self.get_status()
        elif action == "execute_task":
            result = self.execute_task(payload)
            return result
        elif action == "get_capabilities":
            return {"capabilities": self.capabilities, "name": self.name}
        elif action == "learn":
            if "content" in payload:
                from memory.memory_vector import memory_store
                memory_store.add(
                    content=payload["content"],
                    entry_type=payload.get("type", "knowledge"),
                    tags=payload.get("tags", []),
                    importance=payload.get("importance", 0.5),
                )
            return {"success": True}
        elif action == "query":
            query = payload.get("query", "")
            if query:
                from memory.memory_vector import memory_store
                results = memory_store.search(query)
                return {"success": True, "results": results}
            return {"success": False, "error": "No query provided"}
        elif action == "self_improve":
            from core.self_modifier import self_modifier
            result = self_modifier.auto_improve_all()
            return {"success": True, "result": result}
        else:
            task = {
                "type": action,
                "description": payload.get("description", str(payload)),
                "params": payload,
            }
            result = self.execute_task(task)
            return result

    def get_delegation_history(self) -> List[Dict]:
        return list(self._delegation_history)

    def reset(self):
        self.memory = []
        self.task_queue = []
        self.is_busy = False
        self.total_tasks = 0
        self.successful_tasks = 0