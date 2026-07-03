"""
╔══════════════════════════════════════════════════════════════╗
║         A2A PROTOCOL V2 - Agent-to-Agent Communication       ║
╚══════════════════════════════════════════════════════════════╝

Enhanced Agent-to-Agent (A2A) Protocol v2 with:
- Agent Card Discovery (Google ADK style)
- JSON-RPC 2.0 messaging
- SSE streaming for real-time events
- Task delegation and coordination
- Capability-based agent discovery
- Health monitoring and heartbeats

Baseado no Google A2A Protocol para interoperabilidade entre agentes.
"""

import json
import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("a2a_protocol_v2")


# ─── Enums ────────────────────────────────────────────────────


class AgentStatus(Enum):
    """Status of an agent in the network."""
    ACTIVE = "active"
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


class TaskStatus(Enum):
    """Status of an A2A task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Priority level for task scheduling."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


# ─── Data Classes ─────────────────────────────────────────────


@dataclass
class AgentCapability:
    """A specific capability an agent can perform.

    Attributes:
        name: Unique identifier for the capability.
        description: Human-readable description.
        parameters: JSON schema for capability parameters.
        required_tools: List of tools needed for this capability.
        estimated_cost: Cost estimation (low/medium/high).
    """
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    required_tools: List[str] = field(default_factory=list)
    estimated_cost: str = "medium"


@dataclass
class AgentCard:
    """Full A2A Agent Card compatible with Google ADK.

    Exposed via /.well-known/agent-card.json endpoint.
    Contains all metadata for agent discovery and communication.

    Attributes:
        agent_id: Unique identifier for the agent.
        name: Display name of the agent.
        description: Human-readable description of capabilities.
        version: Version of the agent software.
        status: Current operational status.
        capabilities: List of capabilities the agent provides.
        endpoint: Network endpoint for communication.
        authentication: Supported authentication methods.
        supported_protocols: Protocols supported (a2a, mcp).
        max_concurrent_tasks: Maximum parallel task capacity.
        current_tasks: Currently executing tasks.
        avg_response_time_ms: Average response latency.
        started_at: Timestamp when agent started.
        last_heartbeat: Timestamp of last heartbeat.
        metadata: Additional custom metadata.
    """
    agent_id: str
    name: str
    description: str
    version: str = "1.0.0"
    status: AgentStatus = AgentStatus.IDLE
    capabilities: List[AgentCapability] = field(default_factory=list)
    endpoint: str = ""
    authentication: List[str] = field(default_factory=list)
    supported_protocols: List[str] = field(default_factory=lambda: ["a2a", "mcp"])
    max_concurrent_tasks: int = 5
    current_tasks: int = 0
    avg_response_time_ms: float = 0.0
    started_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Serialize agent card to dictionary for JSON-RPC."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "status": self.status.value,
            "capabilities": [
                {
                    "name": c.name,
                    "description": c.description,
                    "parameters": c.parameters,
                    "required_tools": c.required_tools,
                    "estimated_cost": c.estimated_cost,
                }
                for c in self.capabilities
            ],
            "endpoint": self.endpoint,
            "authentication": self.authentication,
            "supported_protocols": self.supported_protocols,
            "max_concurrent_tasks": self.max_concurrent_tasks,
            "current_tasks": self.current_tasks,
            "avg_response_time_ms": self.avg_response_time_ms,
            "uptime": time.time() - self.started_at,
            "last_heartbeat": self.last_heartbeat,
            "metadata": self.metadata,
        }


@dataclass
class A2ATask:
    """A task to be executed by an agent in the A2A network.

    Attributes:
        task_id: Unique identifier for the task.
        sender_id: ID of the agent that created the task.
        receiver_id: ID of the agent that should execute it.
        action: The action/handler to invoke.
        params: Parameters for the action.
        status: Current task status.
        priority: Task priority level.
        context: Additional context for execution.
        result: Execution result (set on completion).
        error: Error message if failed.
        created_at: Timestamp of creation.
        started_at: Timestamp when execution began.
        completed_at: Timestamp when execution finished.
        timeout_seconds: Maximum execution time.
        max_retries: Maximum retry attempts on failure.
        retry_count: Current retry attempt number.
        streaming: Whether to use SSE streaming.
    """
    task_id: str
    sender_id: str
    receiver_id: str
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    context: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_count: int = 0
    streaming: bool = False
    subtasks: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Serialize task to dictionary for JSON-RPC transport."""
        return {
            "task_id": self.task_id,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "action": self.action,
            "params": self.params,
            "status": self.status.value,
            "priority": self.priority.value,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
            "streaming": self.streaming,
        }


@dataclass
class A2AResponse:
    """Standard A2A JSON-RPC response.

    Attributes:
        success: Whether the task completed successfully.
        task_id: ID of the task being responded to.
        result: Execution result data.
        error: Error message on failure.
        agent_id: ID of the responding agent.
        latency_ms: Execution time in milliseconds.
        jsonrpc: JSON-RPC version (default "2.0").
    """
    success: bool
    task_id: str = ""
    result: Any = None
    error: str = ""
    agent_id: str = ""
    latency_ms: float = 0.0
    jsonrpc: str = "2.0"

    def to_dict(self) -> Dict:
        """Serialize response to JSON-RPC compatible dictionary."""
        return {
            "jsonrpc": self.jsonrpc,
            "result": {
                "success": self.success,
                "task_id": self.task_id,
                "result": self.result,
                "agent_id": self.agent_id,
                "latency_ms": self.latency_ms,
            } if self.success else None,
            "error": {
                "code": -1,
                "message": self.error,
                "data": {"task_id": self.task_id},
            } if not self.success else None,
        }


# ─── SSE Stream ───────────────────────────────────────────────


class SSEStream:
    """Server-Sent Events stream for real-time A2A updates.

    Permite streaming de resultados parciais e eventos de progresso
    entre agentes durante a execução de tarefas longas.

    Attributes:
        _streams: Dict mapping stream IDs to event lists.
        _subscribers: Dict tracking stream subscribers.
        _max_history: Maximum events kept per stream.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._streams: Dict[str, List[Dict]] = {}
        self._subscribers: Dict[str, Dict[str, bool]] = {}
        self._max_history: int = 100

    def create_stream(self, stream_id: str = "") -> str:
        """Create a new SSE event stream.

        Args:
            stream_id: Optional custom stream ID. Auto-generated if empty.

        Returns:
            The stream ID for publishing and subscribing.
        """
        sid = stream_id or f"sse_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._streams[sid] = []
        return sid

    def publish(self, stream_id: str, event: str, data: Any) -> None:
        """Publish an event to a stream.

        Args:
            stream_id: Target stream ID.
            event: Event type name (e.g., "task.started").
            data: Event payload (must be JSON-serializable).
        """
        event_data = {
            "event": event,
            "data": data,
            "timestamp": time.time(),
            "id": uuid.uuid4().hex[:8],
        }
        with self._lock:
            if stream_id in self._streams:
                self._streams[stream_id].append(event_data)
                if len(self._streams[stream_id]) > self._max_history:
                    self._streams[stream_id] = self._streams[stream_id][-self._max_history:]

    def subscribe(self, stream_id: str, subscriber_id: str) -> None:
        """Subscribe an agent to a stream.

        Args:
            stream_id: Stream to subscribe to.
            subscriber_id: ID of the subscribing agent.
        """
        with self._lock:
            if stream_id not in self._subscribers:
                self._subscribers[stream_id] = {}
            self._subscribers[stream_id][subscriber_id] = True

    def unsubscribe(self, stream_id: str, subscriber_id: str) -> None:
        """Unsubscribe an agent from a stream.

        Args:
            stream_id: Stream to unsubscribe from.
            subscriber_id: ID of the unsubscribing agent.
        """
        with self._lock:
            if stream_id in self._subscribers:
                self._subscribers[stream_id].pop(subscriber_id, None)

    def get_events(self, stream_id: str, since: float = 0.0) -> List[Dict]:
        """Get events from a stream since a given timestamp.

        Args:
            stream_id: Stream to fetch events from.
            since: Only return events after this timestamp.

        Returns:
            List of event dicts matching the criteria.
        """
        with self._lock:
            events = self._streams.get(stream_id, [])
            return [e for e in events if e["timestamp"] > since]

    @property
    def stream_count(self) -> int:
        """Number of active streams."""
        with self._lock:
            return len(self._streams)

    def format_sse(self, event: Dict) -> str:
        """Format an event as SSE text for HTTP transport.

        Args:
            event: Event dict with id, event, and data keys.

        Returns:
            Properly formatted SSE text chunk.
        """
        lines = [
            f"id: {event['id']}",
            f"event: {event['event']}",
            f"data: {json.dumps(event['data'])}",
        ]
        return "\n".join(lines) + "\n\n"


# ─── Agent Registry ───────────────────────────────────────────


class AgentRegistry:
    """Decentralized agent registry with capability-based discovery.

    Mantém um registro de todos os agentes conhecidos e suas
    capacidades. Suporta descoberta por nome de capacidade e
    seleção do melhor agente para uma tarefa.

    Attributes:
        _agents: Map of agent_id to AgentCard.
        _cap_index: Index of capabilities to agent IDs.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._agents: Dict[str, AgentCard] = {}
        self._cap_index: Dict[str, List[str]] = {}

    def register(self, card: AgentCard) -> bool:
        """Register or update an agent in the registry.

        Args:
            card: Complete AgentCard with all metadata.

        Returns:
            True if registration was successful.
        """
        with self._lock:
            self._agents[card.agent_id] = card
            for capability in card.capabilities:
                if capability.name not in self._cap_index:
                    self._cap_index[capability.name] = []
                if card.agent_id not in self._cap_index[capability.name]:
                    self._cap_index[capability.name].append(card.agent_id)
            logger.info("Agent registered: %s (%s)", card.name, card.agent_id[:8])
            return True

    def unregister(self, agent_id: str) -> bool:
        """Remove an agent from the registry.

        Args:
            agent_id: ID of the agent to remove.

        Returns:
            True if the agent was found and removed.
        """
        with self._lock:
            if agent_id not in self._agents:
                return False
            card = self._agents.pop(agent_id)
            for capability in card.capabilities:
                if capability.name in self._cap_index:
                    self._cap_index[capability.name] = [
                        aid for aid in self._cap_index[capability.name]
                        if aid != agent_id
                    ]
            return True

    def discover(self, capability: Optional[str] = None) -> List[AgentCard]:
        """Discover agents by capability.

        Args:
            capability: Optional capability name to filter by.
                       If None, returns all registered agents.

        Returns:
            List of matching AgentCards.
        """
        with self._lock:
            if not capability:
                return list(self._agents.values())

            capability_lower = capability.lower()
            matching_ids: set = set()
            for cap_name, agent_ids in self._cap_index.items():
                if capability_lower in cap_name.lower():
                    matching_ids.update(agent_ids)

            return [
                agent
                for agent in self._agents.values()
                if agent.agent_id in matching_ids
            ]

    def find_best_agent(self, task_description: str) -> Optional[AgentCard]:
        """Find the best agent for a task description.

        Scores agents by capability match relevance and current load.

        Args:
            task_description: Natural language description of the task.

        Returns:
            The best matching AgentCard, or None if no agent is available.
        """
        with self._lock:
            available = [
                agent
                for agent in self._agents.values()
                if agent.status in (AgentStatus.ACTIVE, AgentStatus.IDLE)
                and agent.current_tasks < agent.max_concurrent_tasks
            ]
            if not available:
                return None

            task_lower = task_description.lower()
            scored = []
            for agent in available:
                # Score by capability name matching
                cap_score = sum(
                    2 for cap in agent.capabilities
                    if any(word in cap.name.lower() for word in task_lower.split())
                )
                # Score by load balancing
                load_score = 1.0 - (
                    agent.current_tasks / max(agent.max_concurrent_tasks, 1)
                )
                total = cap_score + load_score * 3
                scored.append((total, agent))

            scored.sort(key=lambda x: x[0], reverse=True)
            return scored[0][1] if scored else available[0]

    def get_card(self, agent_id: str) -> Optional[AgentCard]:
        """Get an agent's card by ID.

        Args:
            agent_id: The agent to look up.

        Returns:
            The AgentCard if found, None otherwise.
        """
        return self._agents.get(agent_id)

    def get_all_agents(self) -> List[AgentCard]:
        """Get all registered agents.

        Returns:
            List of all registered AgentCards.
        """
        return list(self._agents.values())

    def get_statistics(self) -> Dict:
        """Get registry statistics.

        Returns:
            Dict with total agents, active count, and capability count.
        """
        with self._lock:
            return {
                "total_agents": len(self._agents),
                "active_agents": sum(
                    1 for a in self._agents.values()
                    if a.status in (AgentStatus.ACTIVE, AgentStatus.IDLE)
                ),
                "total_capabilities": len(self._cap_index),
            }


# ─── JSON-RPC Handler ─────────────────────────────────────────


class JSONRPCHandler:
    """JSON-RPC 2.0 handler for A2A protocol messages.

    Registra métodos padrão do A2A (agent.card, agent.discover,
    task.send, etc.) e permite extensão com métodos customizados.

    Attributes:
        protocol: Reference to the parent A2AProtocolV2 instance.
        _methods: Registered method name to handler mapping.
    """

    def __init__(self, protocol: 'A2AProtocolV2') -> None:
        self.protocol = protocol
        self._methods: Dict[str, Callable] = {}
        self._register_default_methods()

    def _register_default_methods(self) -> None:
        """Register standard A2A JSON-RPC methods."""
        default_methods = [
            ("a2a.agent.card", self._handle_get_card),
            ("a2a.agent.discover", self._handle_discover),
            ("a2a.agent.heartbeat", self._handle_heartbeat),
            ("a2a.task.send", self._handle_send_task),
            ("a2a.task.status", self._handle_task_status),
            ("a2a.task.cancel", self._handle_cancel_task),
            ("a2a.task.result", self._handle_task_result),
            ("a2a.list.capabilities", self._handle_list_capabilities),
        ]
        for name, handler in default_methods:
            self._methods[name] = handler

    def register_method(self, name: str, handler: Callable) -> None:
        """Register a custom JSON-RPC method.

        Args:
            name: Method name (e.g., "myagent.custom.action").
            handler: Function that receives params dict and returns result.
        """
        self._methods[name] = handler

    def handle(self, message: Dict) -> Optional[Dict]:
        """Handle an incoming JSON-RPC 2.0 message.

        Args:
            message: Parsed JSON-RPC request/notification dict.

        Returns:
            Response dict for requests, None for notifications.
        """
        # Validate JSON-RPC structure
        if not isinstance(message, dict):
            return {
                "jsonrpc": "2.0",
                "error": {"code": -32600, "message": "Invalid Request: must be JSON object"},
                "id": None,
            }

        method = message.get("method")
        if not method:
            return {
                "jsonrpc": "2.0",
                "error": {"code": -32600, "message": "Method is required"},
                "id": message.get("id"),
            }

        params = message.get("params", {})
        request_id = message.get("id")

        # Find handler
        handler = self._methods.get(method)
        if not handler:
            error_response = {
                "jsonrpc": "2.0",
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
            if request_id is not None:
                error_response["id"] = request_id
                return error_response
            return None  # Notification without matching method

        try:
            result = handler(params)
            if request_id is None:
                return None  # Notification, no response expected
            return {
                "jsonrpc": "2.0",
                "result": result,
                "id": request_id,
            }
        except Exception as e:
            logger.error("JSON-RPC method %s failed: %s", method, e)
            if request_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "error": {"code": -32603, "message": f"Internal error: {e}"},
                "id": request_id,
            }

    def _handle_get_card(self, params: Dict) -> Dict:
        """Handle a2a.agent.card: get agent card by ID."""
        agent_id = params.get("agent_id", self.protocol.agent_id)
        card = self.protocol.registry.get_card(agent_id)
        if card:
            return card.to_dict()
        return {"error": f"Agent not found: {agent_id}"}

    def _handle_discover(self, params: Dict) -> List[Dict]:
        """Handle a2a.agent.discover: discover agents by capability."""
        agents = self.protocol.registry.discover(
            capability=params.get("capability")
        )
        return [agent.to_dict() for agent in agents]

    def _handle_heartbeat(self, params: Dict) -> Dict:
        """Handle a2a.agent.heartbeat: update agent heartbeat."""
        agent_id = params.get("agent_id")
        if agent_id:
            card = self.protocol.registry.get_card(agent_id)
            if card:
                card.last_heartbeat = time.time()
                return {"ok": True, "timestamp": time.time()}
        return {"ok": False, "error": "Agent not found"}

    def _handle_send_task(self, params: Dict) -> Dict:
        """Handle a2a.task.send: send and optionally execute a task."""
        receiver_id = params.get("receiver_id")
        if not receiver_id:
            return {"error": "receiver_id is required"}

        task = self.protocol.send_task(
            receiver_id=receiver_id,
            action=params.get("action", "process"),
            params=params.get("params", {}),
            priority=params.get("priority", "normal"),
        )

        # Execute immediately if target is local
        if receiver_id == self.protocol.agent_id:
            response = self.protocol.execute_task(task)
            return {
                "task": task.to_dict(),
                "result": response.to_dict() if response else None,
            }

        return {"task": task.to_dict()}

    def _handle_task_status(self, params: Dict) -> Dict:
        """Handle a2a.task.status: get task execution status."""
        task = self.protocol.get_task(params.get("task_id"))
        if task:
            return task.to_dict()
        return {"error": "Task not found"}

    def _handle_cancel_task(self, params: Dict) -> Dict:
        """Handle a2a.task.cancel: cancel a running task."""
        return {"ok": self.protocol.cancel_task(params.get("task_id"))}

    def _handle_task_result(self, params: Dict) -> Dict:
        """Handle a2a.task.result: get task execution result."""
        task = self.protocol.get_task(params.get("task_id"))
        if task:
            return {
                "task_id": task.task_id,
                "status": task.status.value,
                "result": task.result,
                "error": task.error,
            }
        return {"error": "Task not found"}

    def _handle_list_capabilities(self, params: Dict) -> Dict:
        """Handle a2a.list.capabilities: list all capabilities."""
        return {
            "capabilities": list(self.protocol.registry._cap_index.keys()),
            "agent_count": len(self.protocol.registry.get_all_agents()),
        }


# ─── A2A Protocol V2 ──────────────────────────────────────────


class A2AProtocolV2:
    """Enhanced A2A Protocol with SSE, JSON-RPC, and Agent Card Discovery.

    Características principais:
    - Agent Card Discovery via /.well-known/agent-card.json
    - JSON-RPC 2.0 para mensagens estruturadas
    - SSE streaming para resultados parciais
    - Task management com prioridades e retry
    - Capability-based agent discovery
    - Health monitoring com heartbeats

    Uso:
        protocol = A2AProtocolV2()
        protocol.register_handler("process", my_handler)
        result = protocol.delegate_task("Analyze this data")
    """

    def __init__(self) -> None:
        self.registry = AgentRegistry()
        self.sse = SSEStream()
        self.jsonrpc = JSONRPCHandler(self)
        self._lock = threading.RLock()
        self._tasks: Dict[str, A2ATask] = {}
        self._handlers: Dict[str, Callable] = {}
        self._task_history: List[Dict] = []
        self._max_history: int = 1000
        self._local_agent_id: str = f"agent_{uuid.uuid4().hex[:8]}"
        self._started_at: float = time.time()
        self._stats: Dict[str, int] = {
            "tasks_sent": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "tasks_cancelled": 0,
            "messages_received": 0,
        }
        self._register_local_agent()

    @property
    def agent_id(self) -> str:
        """Get the unique ID of this local agent instance."""
        return self._local_agent_id

    def _register_local_agent(self) -> None:
        """Register the local agent with default capabilities."""
        local_card = AgentCard(
            agent_id=self._local_agent_id,
            name="Mythos AI Agent",
            description="Local Mythos AI agent with full autonomous capabilities",
            version="4.0.0",
            status=AgentStatus.ACTIVE,
            capabilities=[
                AgentCapability(
                    name="reasoning",
                    description="Multi-pattern reasoning (CoT, ToT, MCTS, Reflexion)",
                ),
                AgentCapability(
                    name="code_execution",
                    description="Safe sandboxed code execution in isolated environments",
                ),
                AgentCapability(
                    name="memory",
                    description="Long-term memory with semantic search and consolidation",
                ),
                AgentCapability(
                    name="knowledge_graph",
                    description="GraphRAG knowledge graph traversal and query",
                ),
                AgentCapability(
                    name="web_search",
                    description="Web search and information retrieval",
                ),
                AgentCapability(
                    name="tool_use",
                    description="Programmatic tool calling with Python functions",
                ),
            ],
            endpoint="local:agent",
            supported_protocols=["a2a", "mcp"],
            max_concurrent_tasks=10,
        )
        self.registry.register(local_card)

    def register_agent(self, card: AgentCard) -> bool:
        """Register an external agent with the registry.

        Args:
            card: Complete AgentCard for the agent.

        Returns:
            True if registration was successful.
        """
        return self.registry.register(card)

    def unregister_agent(self, agent_id: str) -> bool:
        """Remove an agent from the registry.

        Args:
            agent_id: ID of the agent to remove.

        Returns:
            True if the agent was found and removed.
        """
        return self.registry.unregister(agent_id)

    def discover_agents(self, capability: Optional[str] = None) -> List[AgentCard]:
        """Discover registered agents by capability.

        Args:
            capability: Optional capability to filter by.

        Returns:
            List of matching AgentCards.
        """
        return self.registry.discover(capability=capability)

    def get_agent_card(self, agent_id: Optional[str] = None) -> Optional[Dict]:
        """Get an agent's card as a dictionary.

        Args:
            agent_id: Agent ID. Defaults to local agent.

        Returns:
            Dict representation of the AgentCard, or None if not found.
        """
        card = self.registry.get_card(agent_id or self._local_agent_id)
        return card.to_dict() if card else None

    def register_handler(self, action: str, handler: Callable) -> None:
        """Register a handler for a specific action.

        Args:
            action: Action name (e.g., "process", "analyze").
            handler: Function that receives (params, context) and returns result.
        """
        self._handlers[action] = handler
        logger.info("Handler registered for action: %s", action)

    def send_task(
        self,
        receiver_id: str,
        action: str,
        params: Optional[Dict] = None,
        priority: str = "normal",
        context: Optional[Dict] = None,
        streaming: bool = False,
    ) -> A2ATask:
        """Send a task to an agent for execution.

        Args:
            receiver_id: Target agent ID.
            action: Action to invoke.
            params: Parameters for the action.
            priority: Task priority (low/normal/high/critical).
            context: Additional execution context.
            streaming: Whether to enable SSE streaming.

        Returns:
            The created A2ATask with a unique task_id.
        """
        priority_enum = (
            TaskPriority(priority)
            if isinstance(priority, str)
            else TaskPriority.NORMAL
        )

        task = A2ATask(
            task_id=f"task_{uuid.uuid4().hex[:12]}",
            sender_id=self._local_agent_id,
            receiver_id=receiver_id,
            action=action,
            params=params or {},
            priority=priority_enum,
            context=context or {},
            streaming=streaming,
        )

        with self._lock:
            self._tasks[task.task_id] = task
            self._stats["tasks_sent"] += 1

        # Create SSE stream for real-time updates
        if streaming:
            stream_id = self.sse.create_stream(task.task_id)
            self.sse.publish(stream_id, "task.created", task.to_dict())

        logger.debug("Task %s sent: %s -> %s (%s)",
                     task.task_id[:8], task.sender_id[:8],
                     task.receiver_id[:8], task.action)
        return task

    def execute_task(self, task: A2ATask) -> A2AResponse:
        """Execute a task using registered handlers.

        Args:
            task: The task to execute. Must have action matching a handler.

        Returns:
            A2AResponse with success/failure, result, and timing.
        """
        start = time.time()

        # Find handler for this action
        handler = self._handlers.get(task.action)
        if not handler:
            task.status = TaskStatus.FAILED
            task.error = f"No handler registered for action: {task.action}"
            task.completed_at = time.time()
            with self._lock:
                self._stats["tasks_failed"] += 1
            return A2AResponse(
                success=False,
                task_id=task.task_id,
                error=task.error,
                agent_id=self._local_agent_id,
            )

        # Update agent card load tracking
        agent_card = self.registry.get_card(self._local_agent_id)
        if agent_card:
            agent_card.current_tasks += 1

        try:
            # Execute
            task.status = TaskStatus.RUNNING
            task.started_at = time.time()

            if task.streaming:
                self.sse.publish(
                    task.task_id, "task.started",
                    {"task_id": task.task_id},
                )

            result = handler(task.params, task.context)

            # Complete
            task.status = TaskStatus.COMPLETED
            task.result = result
            task.completed_at = time.time()
            latency = (time.time() - start) * 1000

            with self._lock:
                self._stats["tasks_completed"] += 1

            # Update agent card stats
            if agent_card:
                agent_card.current_tasks -= 1
                total_completed = self._stats["tasks_completed"]
                agent_card.avg_response_time_ms += (
                    latency - agent_card.avg_response_time_ms
                ) / total_completed

            # Stream completion
            if task.streaming:
                self.sse.publish(
                    task.task_id, "task.completed",
                    {"latency_ms": latency},
                )

            # Record history
            self._task_history.append({
                "task_id": task.task_id,
                "action": task.action,
                "latency_ms": latency,
                "success": True,
                "timestamp": time.time(),
            })
            if len(self._task_history) > self._max_history:
                self._task_history = self._task_history[-self._max_history:]

            return A2AResponse(
                success=True,
                task_id=task.task_id,
                result=result,
                agent_id=self._local_agent_id,
                latency_ms=latency,
            )

        except Exception as e:
            # Handle failure
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = time.time()

            with self._lock:
                self._stats["tasks_failed"] += 1

            if agent_card:
                agent_card.current_tasks -= 1

            if task.streaming:
                self.sse.publish(
                    task.task_id, "task.failed",
                    {"error": str(e)},
                )

            self._task_history.append({
                "task_id": task.task_id,
                "action": task.action,
                "success": False,
                "error": str(e),
                "timestamp": time.time(),
            })

            return A2AResponse(
                success=False,
                task_id=task.task_id,
                error=str(e),
                agent_id=self._local_agent_id,
            )

    def delegate_task(
        self,
        task_description: str,
        params: Optional[Dict] = None,
        context: Optional[Dict] = None,
    ) -> A2AResponse:
        """Delegate a task to the best available agent.

        First tries local handler, then discovers remote agents.

        Args:
            task_description: Natural language description.
            params: Optional parameters for the task.
            context: Optional execution context.

        Returns:
            A2AResponse with execution result.
        """
        # Try local execution first
        if self._handlers.get("process"):
            task = self.send_task(
                receiver_id=self._local_agent_id,
                action="process",
                params=params or {},
                context=context or {},
            )
            task.context["description"] = task_description
            return self.execute_task(task)

        # Find best remote agent
        best = self.registry.find_best_agent(task_description)
        if not best:
            return A2AResponse(
                success=False,
                error="No suitable agent found for task delegation",
            )

        task = self.send_task(
            receiver_id=best.agent_id,
            action="process",
            params=params or {},
            context={"description": task_description, **(context or {})},
        )
        return self.execute_task(task)

    def get_task(self, task_id: str) -> Optional[A2ATask]:
        """Get a task by its ID.

        Args:
            task_id: The task identifier.

        Returns:
            The A2ATask if found, None otherwise.
        """
        return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task.

        Args:
            task_id: The task to cancel.

        Returns:
            True if the task was successfully cancelled.
        """
        task = self._tasks.get(task_id)
        if not task or task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            return False

        task.status = TaskStatus.CANCELLED
        task.completed_at = time.time()

        with self._lock:
            self._stats["tasks_cancelled"] += 1

        logger.info("Task %s cancelled", task_id[:8])
        return True

    def handle_jsonrpc(self, message: Dict) -> Optional[Dict]:
        """Handle an incoming JSON-RPC message.

        Args:
            message: Parsed JSON-RPC request dict.

        Returns:
            Response dict, or None for notifications.
        """
        with self._lock:
            self._stats["messages_received"] += 1
        return self.jsonrpc.handle(message)

    def get_agent_card_json(self) -> Dict:
        """Get the local agent card for the /.well-known/ endpoint.

        Returns:
            Dict with AgentCard data plus ADK schema reference.
        """
        card = self.registry.get_card(self._local_agent_id)
        if card:
            card_dict = card.to_dict()
            card_dict["$schema"] = "https://schemas.adk.dev/agent-card.json"
            return card_dict
        return {"error": "Local agent not registered"}

    def get_statistics(self) -> Dict:
        """Get protocol statistics.

        Returns:
            Dict with task counts, uptime, active tasks, handlers, and registry stats.
        """
        with self._lock:
            active_tasks = [
                t for t in self._tasks.values()
                if t.status == TaskStatus.RUNNING
            ]
            pending_tasks = [
                t for t in self._tasks.values()
                if t.status == TaskStatus.PENDING
            ]

            return {
                **dict(self._stats),
                "uptime_seconds": time.time() - self._started_at,
                "active_tasks": len(active_tasks),
                "pending_tasks": len(pending_tasks),
                "task_history_size": len(self._task_history),
                "registered_handlers": len(self._handlers),
                "sse_streams": self.sse.stream_count,
                "registry": self.registry.get_statistics(),
            }


# ─── Singleton ────────────────────────────────────────────────

# V2 instance with full SSE + JSON-RPC + Agent Card Discovery
a2a_protocol_v2 = A2AProtocolV2()

# Maintain backward compatibility with existing code
a2a_protocol = a2a_protocol_v2
