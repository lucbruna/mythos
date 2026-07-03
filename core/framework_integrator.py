"""
MYTHOS AI - Framework Integrator
Integração dos 10 frameworks instalados: CrewAI, Mem0, DSPy, PydanticAI, SmolAgents, OpenAI-Agents, Agno, LangGraph, Letta, Google ADK
"""

import logging
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

_logger = logging.getLogger(__name__)


# ═══ Framework Availability ═════════════════════════════════════

class FrameworkID(str, Enum):
    CREWAI = "crewai"
    MEM0 = "mem0"
    DSPY = "dspy"
    PYDANTIC_AI = "pydantic_ai"
    SMOLAGENTS = "smolagents"
    OPENAI_AGENTS = "openai_agents"
    AGNO = "agno"
    LANGGRAPH = "langgraph"
    LETTA = "letta"
    GOOGLE_ADK = "google_adk"


@dataclass
class FrameworkStatus:
    name: str
    available: bool = False
    version: str = ""
    error: str = ""
    capabilities: List[str] = field(default_factory=list)


# ═══ Lazy Framework Detection ═══════════════════════════════════

_frameworks_cache: Dict[str, FrameworkStatus] = {}


def _detect_framework(fw_id: FrameworkID) -> FrameworkStatus:
    if fw_id.value in _frameworks_cache:
        return _frameworks_cache[fw_id.value]

    status = FrameworkStatus(name=fw_id.value)
    try:
        if fw_id == FrameworkID.CREWAI:
            import crewai
            status.available = True
            status.version = getattr(crewai, '__version__', 'unknown')
            status.capabilities = ["multi_agent", "tasks", "crews", "flows"]
        elif fw_id == FrameworkID.MEM0:
            import mem0
            status.available = True
            status.version = getattr(mem0, '__version__', 'unknown')
            status.capabilities = ["memory", "search", "add", "get_all"]
        elif fw_id == FrameworkID.DSPY:
            import dspy
            status.available = True
            status.version = getattr(dspy, '__version__', 'unknown')
            status.capabilities = ["signatures", "modules", "optimizers", "retrieve"]
        elif fw_id == FrameworkID.PYDANTIC_AI:
            import pydantic_ai
            status.available = True
            status.version = getattr(pydantic_ai, '__version__', 'unknown')
            status.capabilities = ["agents", "tools", "structured_output", "dependencies"]
        elif fw_id == FrameworkID.SMOLAGENTS:
            import smolagents
            status.available = True
            status.version = getattr(smolagents, '__version__', 'unknown')
            status.capabilities = ["code_agents", "tool_agents", "managed_agents"]
        elif fw_id == FrameworkID.OPENAI_AGENTS:
            import openai_agents
            status.available = True
            status.version = getattr(openai_agents, '__version__', 'unknown')
            status.capabilities = ["agents", "handoffs", "guardrails", "tracing"]
        elif fw_id == FrameworkID.AGNO:
            import agno
            status.available = True
            status.version = getattr(agno, '__version__', 'unknown')
            status.capabilities = ["agents", "teams", "workflows", "memory"]
        elif fw_id == FrameworkID.LANGGRAPH:
            import langgraph
            status.available = True
            status.version = getattr(langgraph, '__version__', 'unknown')
            status.capabilities = ["stategraphs", "checkpoints", "channels", "events"]
        elif fw_id == FrameworkID.LETTA:
            import letta
            status.available = True
            status.version = getattr(letta, '__version__', 'unknown')
            status.capabilities = ["stateful_agents", "memory_blocks", "archival_memory", "passages"]
        elif fw_id == FrameworkID.GOOGLE_ADK:
            import google_adk
            status.available = True
            status.version = getattr(google_adk, '__version__', 'unknown')
            status.capabilities = ["agents", "sessions", "events", "memory", "tools"]
    except ImportError as e:
        status.error = str(e)
    except Exception as e:
        status.error = str(e)

    _frameworks_cache[fw_id.value] = status
    return status


def get_framework_status() -> Dict[str, FrameworkStatus]:
    return {fw.value: _detect_framework(fw) for fw in FrameworkID}


# ═══ CrewAI Integration ═════════════════════════════════════════

class CrewAIWrapper:
    def __init__(self):
        self._crewai = None
        self._status = None

    def _ensure(self):
        if self._crewai is not None:
            return True
        self._status = _detect_framework(FrameworkID.CREWAI)
        if self._status.available:
            try:
                from crewai import Agent, Task, Crew, Process
                self._crewai = {"Agent": Agent, "Task": Task, "Crew": Crew, "Process": Process}
                return True
            except Exception as e:
                _logger.warning("CrewAI init failed: %s", e)
        return False

    def create_agent(self, role: str, goal: str, backstory: str, tools: list = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._crewai["Agent"](role=role, goal=goal, backstory=backstory, tools=tools or [], **kwargs)
        except Exception as e:
            _logger.warning("CrewAI Agent failed: %s", e)
            return None

    def create_task(self, description: str, agent: Any, expected_output: str = "", **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._crewai["Task"](description=description, agent=agent, expected_output=expected_output, **kwargs)
        except Exception as e:
            _logger.warning("CrewAI Task failed: %s", e)
            return None

    def create_crew(self, agents: list, tasks: list, process: str = "sequential", **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            proc = self._crewai["Process"].sequential if process == "sequential" else self._crewai["Process"].hierarchical
            return self._crewai["Crew"](agents=agents, tasks=tasks, process=proc, **kwargs)
        except Exception as e:
            _logger.warning("CrewAI Crew failed: %s", e)
            return None

    def kickoff(self, crew: Any, inputs: dict = None) -> str:
        if not crew:
            return ""
        try:
            result = crew.kickoff(inputs=inputs or {})
            return str(result)
        except Exception as e:
            _logger.warning("CrewAI kickoff failed: %s", e)
            return f"Erro CrewAI: {e}"

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ Mem0 Integration ═══════════════════════════════════════════

class Mem0Wrapper:
    def __init__(self):
        self._client = None
        self._status = None

    def _ensure(self):
        if self._client is not None:
            return True
        self._status = _detect_framework(FrameworkID.MEM0)
        if self._status.available:
            try:
                from mem0 import Memory
                self._client = Memory()
                return True
            except Exception as e:
                _logger.warning("Mem0 init failed: %s", e)
        return False

    def add(self, text: str, user_id: str = "default", metadata: dict = None) -> dict:
        if not self._ensure():
            return {"error": "Mem0 not available"}
        try:
            return self._client.add(text, user_id=user_id, metadata=metadata or {})
        except Exception as e:
            _logger.warning("Mem0 add failed: %s", e)
            return {"error": str(e)}

    def search(self, query: str, user_id: str = "default", limit: int = 5) -> list:
        if not self._ensure():
            return []
        try:
            return self._client.search(query, user_id=user_id, limit=limit)
        except Exception as e:
            _logger.warning("Mem0 search failed: %s", e)
            return []

    def get_all(self, user_id: str = "default") -> list:
        if not self._ensure():
            return []
        try:
            return self._client.get_all(user_id=user_id)
        except Exception as e:
            _logger.warning("Mem0 get_all failed: %s", e)
            return []

    def delete(self, memory_id: str) -> bool:
        if not self._ensure():
            return False
        try:
            self._client.delete(memory_id)
            return True
        except Exception as e:
            _logger.warning("Mem0 delete failed: %s", e)
            return False

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ DSPy Integration ═══════════════════════════════════════════

class DSPyWrapper:
    def __init__(self):
        self._dspy = None
        self._status = None

    def _ensure(self):
        if self._dspy is not None:
            return True
        self._status = _detect_framework(FrameworkID.DSPY)
        if self._status.available:
            try:
                import dspy
                self._dspy = dspy
                return True
            except Exception as e:
                _logger.warning("DSPy init failed: %s", e)
        return False

    def create_signature(self, fields: str) -> Any:
        if not self._ensure():
            return None
        try:
            return self._dspy.Signature(fields)
        except Exception as e:
            _logger.warning("DSPy Signature failed: %s", e)
            return None

    def create_module(self, signature: Any) -> Any:
        if not self._ensure():
            return None
        try:
            return self._dspy.ChainOfThought(signature)
        except Exception as e:
            _logger.warning("DSPy Module failed: %s", e)
            return None

    def optimize(self, module: Any, trainset: list, optimizer: str = "mipro") -> Any:
        if not self._ensure():
            return None
        try:
            if optimizer == "mipro":
                opt = self._dspy.MIPRO(module)
            elif optimizer == "bootstrap":
                opt = self._dspy.BootstrapFewShot()
            else:
                opt = self._dspy.MIPRO(module)
            return opt.compile(trainset=trainset)
        except Exception as e:
            _logger.warning("DSPy optimize failed: %s", e)
            return module

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ PydanticAI Integration ════════════════════════════════════

class PydanticAIWrapper:
    def __init__(self):
        self._pyai = None
        self._status = None

    def _ensure(self):
        if self._pyai is not None:
            return True
        self._status = _detect_framework(FrameworkID.PYDANTIC_AI)
        if self._status.available:
            try:
                from pydantic_ai import Agent
                self._pyai = {"Agent": Agent}
                return True
            except Exception as e:
                _logger.warning("PydanticAI init failed: %s", e)
        return False

    def create_agent(self, system_prompt: str, result_type: Any = str, tools: list = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._pyai["Agent"](system_prompt=system_prompt, result_type=result_type, tools=tools or [], **kwargs)
        except Exception as e:
            _logger.warning("PydanticAI Agent failed: %s", e)
            return None

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ SmolAgents Integration ════════════════════════════════════

class SmolAgentsWrapper:
    def __init__(self):
        self._smol = None
        self._status = None

    def _ensure(self):
        if self._smol is not None:
            return True
        self._status = _detect_framework(FrameworkID.SMOLAGENTS)
        if self._status.available:
            try:
                from smolagents import CodeAgent, ToolCallingAgent
                self._smol = {"CodeAgent": CodeAgent, "ToolCallingAgent": ToolCallingAgent}
                return True
            except Exception as e:
                _logger.warning("SmolAgents init failed: %s", e)
        return False

    def create_code_agent(self, tools: list, model: Any = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._smol["CodeAgent"](tools=tools, model=model, **kwargs)
        except Exception as e:
            _logger.warning("SmolAgents CodeAgent failed: %s", e)
            return None

    def create_tool_agent(self, tools: list, model: Any = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._smol["ToolCallingAgent"](tools=tools, model=model, **kwargs)
        except Exception as e:
            _logger.warning("SmolAgents ToolAgent failed: %s", e)
            return None

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ OpenAI-Agents Integration ═════════════════════════════════

class OpenAIAgentsWrapper:
    def __init__(self):
        self._oai = None
        self._status = None

    def _ensure(self):
        if self._oai is not None:
            return True
        self._status = _detect_framework(FrameworkID.OPENAI_AGENTS)
        if self._status.available:
            try:
                from openai_agents import Agent, Runner, handoff
                self._oai = {"Agent": Agent, "Runner": Runner, "handoff": handoff}
                return True
            except Exception as e:
                _logger.warning("OpenAI-Agents init failed: %s", e)
        return False

    def create_agent(self, name: str, instructions: str, tools: list = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._oai["Agent"](name=name, instructions=instructions, tools=tools or [], **kwargs)
        except Exception as e:
            _logger.warning("OpenAI-Agents Agent failed: %s", e)
            return None

    def run(self, agent: Any, input_text: str) -> str:
        if not self._ensure():
            return ""
        try:
            import asyncio
            result = asyncio.run(self._oai["Runner"].run(agent, input_text))
            return str(result)
        except Exception as e:
            _logger.warning("OpenAI-Agents run failed: %s", e)
            return f"Erro: {e}"

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ Agno Integration ═══════════════════════════════════════════

class AgnoWrapper:
    def __init__(self):
        self._agno = None
        self._status = None

    def _ensure(self):
        if self._agno is not None:
            return True
        self._status = _detect_framework(FrameworkID.AGNO)
        if self._status.available:
            try:
                from agno.agent import Agent
                from agno.team import Team
                self._agno = {"Agent": Agent, "Team": Team}
                return True
            except Exception as e:
                _logger.warning("Agno init failed: %s", e)
        return False

    def create_agent(self, name: str, model: Any = None, tools: list = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._agno["Agent"](name=name, model=model, tools=tools or [], **kwargs)
        except Exception as e:
            _logger.warning("Agno Agent failed: %s", e)
            return None

    def create_team(self, name: str, agents: list, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            return self._agno["Team"](name=name, agents=agents, **kwargs)
        except Exception as e:
            _logger.warning("Agno Team failed: %s", e)
            return None

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ LangGraph Integration ═════════════════════════════════════

class LangGraphWrapper:
    def __init__(self):
        self._langgraph = None
        self._status = None

    def _ensure(self):
        if self._langgraph is not None:
            return True
        self._status = _detect_framework(FrameworkID.LANGGRAPH)
        if self._status.available:
            try:
                import langgraph.graph as graph
                self._langgraph = {"graph": graph}
                return True
            except Exception as e:
                _logger.warning("LangGraph init failed: %s", e)
        return False

    def create_state_graph(self, name: str = "agent_graph") -> Any:
        if not self._ensure():
            return None
        try:
            from langgraph.graph import StateGraph, MessagesState
            builder = StateGraph(MessagesState)
            return builder
        except Exception as e:
            _logger.warning("LangGraph StateGraph failed: %s", e)
            return None

    def add_node(self, builder: Any, name: str, func: Any) -> Any:
        if not builder:
            return None
        try:
            builder.add_node(name, func)
            return builder
        except Exception as e:
            _logger.warning("LangGraph add_node failed: %s", e)
            return builder

    def add_edge(self, builder: Any, source: str, target: str) -> Any:
        if not builder:
            return None
        try:
            builder.add_edge(source, target)
            return builder
        except Exception as e:
            _logger.warning("LangGraph add_edge failed: %s", e)
            return builder

    def compile(self, builder: Any) -> Any:
        if not builder:
            return None
        try:
            return builder.compile()
        except Exception as e:
            _logger.warning("LangGraph compile failed: %s", e)
            return None

    def run(self, compiled_graph: Any, input_data: dict) -> dict:
        if not compiled_graph:
            return {"error": "Graph not compiled"}
        try:
            result = compiled_graph.invoke(input_data)
            return {"result": result, "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ Letta Integration ═════════════════════════════════════════

class LettaWrapper:
    def __init__(self):
        self._letta = None
        self._status = None

    def _ensure(self):
        if self._letta is not None:
            return True
        self._status = _detect_framework(FrameworkID.LETTA)
        if self._status.available:
            try:
                from letta import create_client
                self._letta = {"create_client": create_client}
                return True
            except Exception as e:
                _logger.warning("Letta init failed: %s", e)
        return False

    def create_agent(self, name: str, system_prompt: str = "", model: str = "gpt-4", **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            from letta import create_client
            client = create_client()
            agent = client.create_agent(
                name=name,
                system=system_prompt,
                model=model,
                **kwargs,
            )
            return agent
        except Exception as e:
            _logger.warning("Letta create_agent failed: %s", e)
            return None

    def send_message(self, agent: Any, message: str) -> str:
        if not agent:
            return "Agent not available"
        try:
            response = agent.send_message(message)
            return str(response)
        except Exception as e:
            _logger.warning("Letta send_message failed: %s", e)
            return f"Error: {e}"

    def add_memory_block(self, agent: Any, label: str, value: str) -> bool:
        if not agent:
            return False
        try:
            agent.memory.add_block(label=label, value=value)
            return True
        except Exception as e:
            _logger.warning("Letta add_memory_block failed: %s", e)
            return False

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ Google ADK Integration ════════════════════════════════════

class GoogleADKWrapper:
    def __init__(self):
        self._adk = None
        self._status = None

    def _ensure(self):
        if self._adk is not None:
            return True
        self._status = _detect_framework(FrameworkID.GOOGLE_ADK)
        if self._status.available:
            try:
                from google_adk import Agent
                self._adk = {"Agent": Agent}
                return True
            except Exception as e:
                _logger.warning("Google ADK init failed: %s", e)
        return False

    def create_agent(self, name: str, model: str = "gemini-pro", tools: list = None, **kwargs) -> Any:
        if not self._ensure():
            return None
        try:
            from google_adk import Agent
            agent = Agent(
                name=name,
                model=model,
                tools=tools or [],
                **kwargs,
            )
            return agent
        except Exception as e:
            _logger.warning("Google ADK create_agent failed: %s", e)
            return None

    def run_agent(self, agent: Any, input_text: str) -> str:
        if not agent:
            return "Agent not available"
        try:
            from google_adk import Runner
            runner = Runner(agent=agent)
            result = runner.run(input_text)
            return str(result)
        except Exception as e:
            _logger.warning("Google ADK run_agent failed: %s", e)
            return f"Error: {e}"

    def get_stats(self) -> dict:
        self._ensure()
        return {
            "available": self._status.available if self._status else False,
            "version": self._status.version if self._status else "",
            "capabilities": self._status.capabilities if self._status else [],
        }


# ═══ Master Integrator ══════════════════════════════════════════

class FrameworkIntegrator:
    def __init__(self):
        self.crewai = CrewAIWrapper()
        self.mem0 = Mem0Wrapper()
        self.dspy = DSPyWrapper()
        self.pydantic_ai = PydanticAIWrapper()
        self.smolagents = SmolAgentsWrapper()
        self.openai_agents = OpenAIAgentsWrapper()
        self.agno = AgnoWrapper()
        self.langgraph = LangGraphWrapper()
        self.letta = LettaWrapper()
        self.google_adk = GoogleADKWrapper()

    def get_all_status(self) -> Dict[str, dict]:
        return {
            "crewai": self.crewai.get_stats(),
            "mem0": self.mem0.get_stats(),
            "dspy": self.dspy.get_stats(),
            "pydantic_ai": self.pydantic_ai.get_stats(),
            "smolagents": self.smolagents.get_stats(),
            "openai_agents": self.openai_agents.get_stats(),
            "agno": self.agno.get_stats(),
            "langgraph": self.langgraph.get_stats(),
            "letta": self.letta.get_stats(),
            "google_adk": self.google_adk.get_stats(),
        }

    def get_available_frameworks(self) -> List[str]:
        status = self.get_all_status()
        return [name for name, info in status.items() if info.get("available")]

    def get_stats(self) -> dict:
        status = self.get_all_status()
        available = [name for name, info in status.items() if info.get("available")]
        return {
            "total_frameworks": len(FrameworkID),
            "available": len(available),
            "available_list": available,
            "frameworks": status,
        }

    def create_multi_agent_crew(self, task: str, agents_config: list, process: str = "sequential") -> str:
        """Cria e executa um Crew de múltiplos agentes usando CrewAI."""
        agents = []
        for cfg in agents_config:
            agent = self.crewai.create_agent(
                role=cfg.get("role", "Agent"),
                goal=cfg.get("goal", "Complete the task"),
                backstory=cfg.get("backstory", "Expert agent"),
                tools=cfg.get("tools", []),
            )
            if agent:
                agents.append(agent)

        if not agents:
            return "Nenhum agente CrewAI criado"

        task_obj = self.crewai.create_task(
            description=task,
            agent=agents[0],
            expected_output="Complete result",
        )

        crew = self.crewai.create_crew(agents=agents, tasks=[task_obj], process=process)
        return self.crewai.kickoff(crew)

    def memory_add(self, text: str, user_id: str = "default") -> dict:
        return self.mem0.add(text, user_id=user_id)

    def memory_search(self, query: str, user_id: str = "default", limit: int = 5) -> list:
        return self.mem0.search(query, user_id=user_id, limit=limit)


# ═══ Singleton ══════════════════════════════════════════════════

framework_integrator = FrameworkIntegrator()
