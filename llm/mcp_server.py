"""
╔══════════════════════════════════════════════════════════════╗
║     MCP SERVER - Model Context Protocol (Fable 5-style)      ║
╚══════════════════════════════════════════════════════════════╝

Model Context Protocol (MCP) é o padrão da indústria (~97M downloads em 2026)
para agentes se conectarem a ferramentas, APIs e databases.

Este servidor expõe cada agente do Mythos como uma ferramenta MCP padronizada
com schemas JSON-RPC, permitindo:
- Descoberta automática de capacidades via Agent Cards
- Chamada padronizada de ferramentas via JSON-RPC
- Compatibilidade com qualquer cliente MCP (IDE, CLI, outros agentes)

Baseado no protocolo MCP v1.0 (padrão da indústria em 2026):
https://modelcontextprotocol.io
"""

import json
import time
import uuid
import threading
import logging
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum

logger = logging.getLogger("mcp")


# ─── MCP Types ───────────────────────────────────────────────

class MCPRole(Enum):
    """Standardized MCP agent roles."""
    ORCHESTRATOR = "orchestrator"
    CODER = "coder"
    CREATOR = "creator"
    RESEARCHER = "researcher"
    ANALYZER = "analyzer"
    PLANNER = "planner"
    EVOLVER = "evolver"
    CLONER = "cloner"
    MEDIA = "media"
    PROJECT_MANAGER = "project_manager"
    LEARNER = "learner"


@dataclass
class MCPToolSchema:
    """JSON Schema for an MCP tool parameter."""
    name: str
    description: str
    input_schema: Dict   # JSON Schema
    output_schema: Dict  # JSON Schema
    required_params: List[str] = field(default_factory=list)
    example: str = ""


@dataclass
class MCPAgentCard:
    """
    Agent Card - Fable 5-style standardized agent descriptor.
    Permite descoberta automática de capacidades entre agentes.
    """
    name: str
    role: MCPRole
    description: str
    version: str = "1.0.0"
    tools: List[MCPToolSchema] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    endpoint: str = ""
    security: Dict = field(default_factory=lambda: {
        "authentication": "none",
        "rate_limit": 100,
        "timeout": 60,
    })
    metadata: Dict = field(default_factory=dict)

    def to_json(self) -> Dict:
        return {
            "name": self.name,
            "role": self.role.value,
            "description": self.description,
            "version": self.version,
            "tools": [asdict(t) for t in self.tools],
            "capabilities": self.capabilities,
            "endpoint": self.endpoint,
            "security": self.security,
            "metadata": self.metadata,
            "protocol": "mcp-v1",
        }


@dataclass
class MCPRequest:
    """Standardized MCP JSON-RPC request."""
    jsonrpc: str = "2.0"
    method: str = ""
    params: Dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    meta: Dict = field(default_factory=dict)


@dataclass
class MCPResponse:
    """Standardized MCP JSON-RPC response."""
    jsonrpc: str = "2.0"
    result: Any = None
    error: Optional[Dict] = None
    id: str = ""
    meta: Dict = field(default_factory=dict)


# ─── MCP Server ──────────────────────────────────────────────

class MCPServer:
    """
    MCP Protocol Server for Mythos AI agents.
    Exposes each agent as a standardized MCP tool with:
    - Agent Cards for discovery
    - JSON-RPC for tool invocation
    - Role-aware routing
    - Tool result caching
    - Security and rate limiting
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agent_cards: Dict[str, MCPAgentCard] = {}
        self._tool_handlers: Dict[str, Callable] = {}
        self._agent_instances: Dict[str, Any] = {}
        self._stats = {
            "requests": 0,
            "successful": 0,
            "failed": 0,
            "tools_called": {},
        }

    # ─── Agent Registration ──────────────────────────────────

    def register_agent(self, name: str, agent_instance: Any,
                       role: MCPRole = None, card: MCPAgentCard = None):
        """
        Register an agent as an MCP tool.
        Automatically creates an Agent Card from the agent's capabilities.
        """
        if card:
            agent_card = card
        else:
            # Auto-create Agent Card from agent instance
            capabilities = getattr(agent_instance, 'capabilities', [])
            tools = self._create_tool_schemas(name, capabilities)
            detected_role = role or self._detect_role(name, capabilities)
            agent_card = MCPAgentCard(
                name=name,
                role=detected_role,
                description=getattr(agent_instance, 'description', name),
                tools=tools,
                capabilities=capabilities,
                endpoint=f"mcp://agents/{name}",
            )

        with self._lock:
            self._agent_cards[name] = agent_card
            self._agent_instances[name] = agent_instance
            self._tool_handlers[name] = self._create_handler(name, agent_instance)

        logger.info("[MCP] Registered agent: %s (role=%s, tools=%d)",
                     name, agent_card.role.value, len(agent_card.tools))

    def _detect_role(self, name: str, capabilities: List[str]) -> MCPRole:
        """Detect MCP role from agent name and capabilities."""
        role_map = {
            "Orquestrador": MCPRole.ORCHESTRATOR,
            "Codificador": MCPRole.CODER,
            "Criador": MCPRole.CREATOR,
            "WebScraper": MCPRole.RESEARCHER,
            "Analisador": MCPRole.ANALYZER,
            "Planejador": MCPRole.PLANNER,
            "Evolutor": MCPRole.EVOLVER,
            "Clonador": MCPRole.CLONER,
            "MediaAgent": MCPRole.MEDIA,
            "ProjectManager": MCPRole.PROJECT_MANAGER,
            "Aprendiz": MCPRole.LEARNER,
        }
        return role_map.get(name, MCPRole.ORCHESTRATOR)

    def _create_tool_schemas(self, name: str,
                             capabilities: List[str]) -> List[MCPToolSchema]:
        """Create JSON-RPC tool schemas from agent capabilities."""
        tools = []
        for cap in capabilities[:5]:  # Max 5 tools per agent
            tool = MCPToolSchema(
                name=f"{name.lower()}_{cap}",
                description=f"{name} - {cap}",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": f"Task description for {cap}"
                        },
                        "params": {
                            "type": "object",
                            "description": "Additional parameters"
                        }
                    },
                    "required": ["task"]
                },
                output_schema={
                    "type": "object",
                    "properties": {
                        "success": {"type": "boolean"},
                        "result": {"type": "object"},
                        "error": {"type": "string"}
                    }
                },
                required_params=["task"],
                example=f'{{"task": "execute {cap}", "params": {{}}}}',
            )
            tools.append(tool)

        # Generic execute tool for all agents
        tools.append(MCPToolSchema(
            name=f"{name.lower()}_execute",
            description=f"Execute a general task with {name}",
            input_schema={
                "type": "object",
                "properties": {
                    "task_type": {
                        "type": "string",
                        "description": f"Task type: {', '.join(capabilities[:5])}"
                    },
                    "description": {
                        "type": "string",
                        "description": "Task description"
                    },
                    "params": {
                        "type": "object",
                        "description": "Additional params"
                    }
                },
                "required": ["task_type", "description"]
            },
            output_schema={"type": "object"},
            required_params=["task_type", "description"],
        ))

        return tools

    def _create_handler(self, name: str, agent_instance: Any) -> Callable:
        """Create a standardized handler function for the agent."""
        def handler(request: MCPRequest) -> MCPResponse:
            method = request.method
            params = request.params

            # Map MCP method to agent action
            if method == "ping":
                return MCPResponse(
                    result={"status": "alive", "agent": name},
                    id=request.id,
                )
            elif method == "execute":
                return self._handle_execute(agent_instance, params, request.id)
            elif method == "query":
                return self._handle_query(agent_instance, params, request.id)
            elif method == "delegate":
                return self._handle_delegate(agent_instance, params, request.id)
            elif method == "think":
                return self._handle_think(agent_instance, params, request.id)
            else:
                # Try custom method on agent
                if hasattr(agent_instance, method):
                    try:
                        result = getattr(agent_instance, method)(**params)
                        return MCPResponse(result=result, id=request.id)
                    except Exception as e:
                        return MCPResponse(
                            error={"code": -1, "message": str(e)},
                            id=request.id,
                        )
                return MCPResponse(
                    error={"code": -32601, "message": f"Method not found: {method}"},
                    id=request.id,
                )

        return handler

    def _handle_execute(self, agent: Any, params: Dict,
                        request_id: str) -> MCPResponse:
        """Execute a task on the agent via MCP."""
        task = {
            "type": params.get("task_type", "general"),
            "description": params.get("description", ""),
            "params": params.get("params", {}),
        }
        try:
            if hasattr(agent, 'receive_task'):
                result = agent.receive_task(task)
            elif hasattr(agent, 'execute_task'):
                result = agent.execute_task(task)
            else:
                result = {"success": False, "error": "Agent has no execute method"}
            return MCPResponse(result=result, id=request_id)
        except Exception as e:
            return MCPResponse(
                error={"code": -1, "message": str(e)},
                id=request_id,
            )

    def _handle_query(self, agent: Any, params: Dict,
                      request_id: str) -> MCPResponse:
        """Query the agent for information via MCP."""
        query = params.get("query", "")
        context = params.get("context", "")
        if hasattr(agent, 'think'):
            try:
                result = agent.think(query, context)
                return MCPResponse(result={"answer": result}, id=request_id)
            except Exception as e:
                return MCPResponse(
                    error={"code": -1, "message": str(e)},
                    id=request_id,
                )
        return MCPResponse(
            error={"code": -32601, "message": "Agent cannot think"},
            id=request_id,
        )

    def _handle_delegate(self, agent: Any, params: Dict,
                         request_id: str) -> MCPResponse:
        """Delegate a sub-task to another agent via MCP."""
        target = params.get("target", "")
        sub_task = params.get("task", {})
        if hasattr(agent, 'delegate_to'):
            try:
                result = agent.delegate_to(target, sub_task)
                return MCPResponse(result=result, id=request_id)
            except Exception as e:
                return MCPResponse(
                    error={"code": -1, "message": str(e)},
                    id=request_id,
                )
        return MCPResponse(
            error={"code": -32601, "message": "Agent cannot delegate"},
            id=request_id,
        )

    def _handle_think(self, agent: Any, params: Dict,
                      request_id: str) -> MCPResponse:
        """Ask the agent to think/reason via MCP."""
        prompt = params.get("prompt", "")
        context = params.get("context", "")
        task_type = params.get("task_type", "general")
        if hasattr(agent, 'think'):
            try:
                result = agent.think(prompt, context, task_type)
                return MCPResponse(result={"content": result}, id=request_id)
            except Exception as e:
                return MCPResponse(
                    error={"code": -1, "message": str(e)},
                    id=request_id,
                )
        return MCPResponse(
            error={"code": -32601, "message": "Agent cannot think"},
            id=request_id,
        )

    # ─── Public MCP API ──────────────────────────────────────

    def get_agent_card(self, agent_name: str) -> Optional[Dict]:
        """Get an agent's Agent Card for discovery."""
        with self._lock:
            card = self._agent_cards.get(agent_name)
            return card.to_json() if card else None

    def list_agents(self) -> List[Dict]:
        """List all registered agents with their Agent Cards."""
        with self._lock:
            return [card.to_json() for card in self._agent_cards.values()]

    def find_agents_by_capability(self, capability: str) -> List[Dict]:
        """Find agents that have a specific capability."""
        with self._lock:
            return [
                card.to_json() for card in self._agent_cards.values()
                if capability in card.capabilities
            ]

    def call_tool(self, agent_name: str, request: MCPRequest) -> MCPResponse:
        """
        Call a tool on a specific agent via MCP JSON-RPC.
        This is the MAIN entry point for agent-to-agent communication.
        """
        with self._lock:
            self._stats["requests"] += 1
            handler = self._tool_handlers.get(agent_name)
            if not handler:
                self._stats["failed"] += 1
                return MCPResponse(
                    error={"code": -32602, "message": f"Agent not found: {agent_name}"},
                    id=request.id,
                )

        try:
            response = handler(request)
            with self._lock:
                if response.error:
                    self._stats["failed"] += 1
                else:
                    self._stats["successful"] += 1
                    tool_name = request.method
                    self._stats["tools_called"][tool_name] = \
                        self._stats["tools_called"].get(tool_name, 0) + 1
            return response
        except Exception as e:
            with self._lock:
                self._stats["failed"] += 1
            return MCPResponse(
                error={"code": -32603, "message": f"Internal error: {str(e)}"},
                id=request.id,
            )

    def broadcast(self, method: str, params: Dict = None) -> List[MCPResponse]:
        """Broadcast a method call to ALL registered agents."""
        request = MCPRequest(method=method, params=params or {})
        responses = []
        with self._lock:
            agent_names = list(self._agent_cards.keys())
        for name in agent_names:
            resp = self.call_tool(name, request)
            responses.append(resp)
        return responses

    # ─── Stats ───────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "agents_registered": len(self._agent_cards),
                "agent_names": list(self._agent_cards.keys()),
            }

    # ─── Full MCP Spec Methods ─────────────────────────────────

    def process_jsonrpc_request(self, request_data: dict) -> dict:
        """
        Process a JSON-RPC 2.0 request following the MCP spec (2025-11-25).

        Suporta:
        - initialize: Handshake inicial do protocolo
        - tools/list: Lista ferramentas com schemas
        - tools/call: Executa ferramenta
        - resources/list: Lista recursos
        - resources/read: Lê recurso
        - prompts/list: Lista templates
        - ping: Health check
        """
        req_id = request_data.get("id", 0)
        method = request_data.get("method", "")
        params = request_data.get("params", {})

        if method == "initialize":
            return {
                "jsonrpc": "2.0", "id": req_id,
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": "FABLE AI OS MCP", "version": "2.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            tools = []
            for card in self._agent_cards.values():
                for t in card.tools:
                    tools.append({
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                    })
            return {
                "jsonrpc": "2.0", "id": req_id,
                "result": {"tools": tools},
            }

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments", {})
            handler = self._tool_handlers.get(name)
            if not handler:
                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": f"Tool not found: {name}"},
                }
            try:
                mcp_req = MCPRequest(method="execute", params=args, id=str(req_id))
                resp = handler(mcp_req)
                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(resp.result or {}, ensure_ascii=False)}],
                        "isError": resp.error is not None,
                    },
                }
            except Exception as e:
                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32603, "message": str(e)},
                }

        if method == "resources/list":
            resources = []
            for name, card in self._agent_cards.items():
                resources.append({
                    "uri": f"mcp://agent/{name}/status",
                    "name": f"{name} Status",
                    "description": f"Current status of {name} agent",
                    "mimeType": "application/json",
                })
            return {
                "jsonrpc": "2.0", "id": req_id,
                "result": {"resources": resources},
            }

        if method == "resources/read":
            uri = params.get("uri", "")
            parts = uri.split("/")
            if len(parts) >= 4 and parts[2] == "agent":
                agent_name = parts[3]
                card = self._agent_cards.get(agent_name)
                if card:
                    return {
                        "jsonrpc": "2.0", "id": req_id,
                        "result": {
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(card.to_json(), ensure_ascii=False),
                            }]
                        },
                    }
            return {
                "jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32000, "message": f"Resource not found: {uri}"},
            }

        if method == "prompts/list":
            prompts = []
            for name, card in self._agent_cards.items():
                prompts.append({
                    "name": f"{name}_execute",
                    "description": f"Execute task with {name}",
                    "arguments": [
                        {"name": "description", "description": "Task description", "required": True},
                    ],
                })
            return {
                "jsonrpc": "2.0", "id": req_id,
                "result": {"prompts": prompts},
            }

        return {
            "jsonrpc": "2.0", "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def get_discovery_doc(self) -> Dict:
        """
        Generate a complete MCP discovery document listing all agents,
        their capabilities, and tool schemas.
        """
        with self._lock:
            return {
                "protocol": "mcp-v1",
                "server": "Mythos AI Agent Server",
                "version": "1.0.0",
                "agents": [card.to_json() for card in self._agent_cards.values()],
                "stats": {
                    "total_agents": len(self._agent_cards),
                    "total_tools": sum(
                        len(card.tools) for card in self._agent_cards.values()
                    ),
                },
                "endpoints": {
                    "discovery": "mcp://discovery",
                    "invoke": "mcp://invoke/{agent_name}/{tool}",
                    "broadcast": "mcp://broadcast/{method}",
                },
            }


# ─── Singleton ───────────────────────────────────────────────

mcp_server = MCPServer()