import json
import time
import uuid
from typing import Any, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class AgentMessage:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    sender: str = ""
    recipient: str = ""
    msg_type: str = "request"
    action: str = ""
    payload: dict = field(default_factory=dict)
    priority: int = 5
    timestamp: float = field(default_factory=time.time)
    ttl: float = 30.0
    response_to: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**data)


class AgentBus:
    def __init__(self) -> None:
        self.agents = {}
        self.channels = {}
        self.message_log = []
        self.max_log = 1000
        self.handlers = {}

    def register(self, agent_name: str, agent_instance):
        self.agents[agent_name] = agent_instance
        self.channels[agent_name] = []

    def send(self, message: AgentMessage) -> Optional[AgentMessage]:
        self.message_log.append(message)
        if len(self.message_log) > self.max_log:
            self.message_log = self.message_log[-self.max_log:]

        if message.recipient == "*":
            responses = []
            for name in self.agents:
                if name != message.sender:
                    resp = self._deliver(AgentMessage(
                        sender=name,
                        recipient=message.sender,
                        msg_type="response",
                        action=message.action,
                        payload={"forwarded": True, "original": message.payload},
                        response_to=message.id,
                    ))
                    if resp:
                        responses.append(resp)
            return responses[0] if responses else None

        if message.recipient in self.agents:
            return self._deliver(message)

        return None

    def _deliver(self, message: AgentMessage) -> Optional[AgentMessage]:
        agent = self.agents.get(message.recipient)
        if not agent:
            return None

        if hasattr(agent, 'receive_message'):
            try:
                result = agent.receive_message(message)
                return result
            except Exception as e:
                return AgentMessage(
                    sender=message.recipient,
                    recipient=message.sender,
                    msg_type="error",
                    action=message.action,
                    payload={"error": str(e)},
                    response_to=message.id,
                )
        return None

    def broadcast(self, message: AgentMessage) -> list:
        responses = []
        for name in self.agents:
            if name != message.sender:
                msg = AgentMessage(
                    sender=message.sender,
                    recipient=name,
                    msg_type=message.msg_type,
                    action=message.action,
                    payload=message.payload,
                )
                resp = self._deliver(msg)
                if resp:
                    responses.append(resp)
        return responses

    def request(self, recipient: str, action: str, payload: dict,
                sender: str = "system", timeout: float = 10.0) -> Optional[AgentMessage]:
        msg = AgentMessage(
            sender=sender,
            recipient=recipient,
            action=action,
            payload=payload,
            ttl=timeout,
        )
        return self.send(msg)

    def get_log(self, limit: int = 50) -> list:
        return [m.to_dict() for m in self.message_log[-limit:]]

    def get_agents_status(self) -> dict:
        status = {}
        for name, agent in self.agents.items():
            try:
                if hasattr(agent, 'get_status'):
                    status[name] = agent.get_status()
                else:
                    status[name] = {"name": name, "status": "unknown"}
            except Exception:
                status[name] = {"name": name, "status": "error"}
        return status

    def subscribe(self, agent_name: str, handler):
        self.handlers[agent_name] = handler


agent_bus = AgentBus()