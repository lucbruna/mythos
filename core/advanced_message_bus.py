"""
╔══════════════════════════════════════════════════════════════╗
║            ADVANCED MESSAGE BUS - Inter-Agent Comm            ║
╚══════════════════════════════════════════════════════════════╝

Sistema avançado de comunicação entre agentes com:
- Pub/Sub patterns
- Request/Reply com timeout
- Broadcast e multicast
- Prioridades de mensagem
- Dead letter queue
- Message persistence
- Rate limiting por agente
- Circuit breaker
"""

import json
import time
import uuid
import threading
import queue
from typing import Any, Optional, Callable, Dict, List
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict
import heapq


class MessagePriority(Enum):
    LOW = 1
    NORMAL = 5
    HIGH = 8
    CRITICAL = 10


class MessageType(Enum):
    REQUEST = "request"
    RESPONSE = "response"
    EVENT = "event"
    BROADCAST = "broadcast"
    COMMAND = "command"
    QUERY = "query"
    HEARTBEAT = "heartbeat"
    ERROR = "error"


@dataclass
class AdvancedMessage:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    type: str = MessageType.REQUEST.value
    priority: int = MessagePriority.NORMAL.value
    sender: str = ""
    recipient: str = ""  # "" = broadcast, "*" = all
    subject: str = ""
    payload: Dict = field(default_factory=dict)
    headers: Dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    ttl: float = 30.0
    reply_to: str = ""
    correlation_id: str = ""
    retry_count: int = 0
    max_retries: int = 3
    trace: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)

    def is_expired(self) -> bool:
        return time.time() - self.timestamp > self.ttl


class DeadLetterQueue:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.messages: List[AdvancedMessage] = []
        self.lock = threading.Lock()

    def add(self, message: AdvancedMessage, reason: str):
        with self.lock:
            message.headers["dlq_reason"] = reason
            message.headers["dlq_timestamp"] = time.time()
            self.messages.append(message)
            if len(self.messages) > self.max_size:
                self.messages = self.messages[-self.max_size:]

    def get_all(self) -> List[AdvancedMessage]:
        with self.lock:
            return self.messages.copy()

    def clear(self):
        with self.lock:
            self.messages.clear()


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failures = 0
        self.last_failure = 0
        self.state = "closed"  # closed, open, half-open
        self.lock = threading.Lock()

    def record_success(self):
        with self.lock:
            self.failures = 0
            self.state = "closed"

    def record_failure(self):
        with self.lock:
            self.failures += 1
            self.last_failure = time.time()
            if self.failures >= self.failure_threshold:
                self.state = "open"

    def can_execute(self) -> bool:
        with self.lock:
            if self.state == "closed":
                return True
            if self.state == "open":
                if time.time() - self.last_failure > self.timeout:
                    self.state = "half-open"
                    return True
                return False
            if self.state == "half-open":
                return True
            return False


class RateLimiter:
    def __init__(self, max_requests: int = 100, window: float = 60.0):
        self.max_requests = max_requests
        self.window = window
        self.requests: Dict[str, List[float]] = defaultdict(list)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self.lock:
            now = time.time()
            cutoff = now - self.window
            self.requests[key] = [t for t in self.requests[key] if t > cutoff]
            if len(self.requests[key]) < self.max_requests:
                self.requests[key].append(now)
                return True
            return False

    def get_remaining(self, key: str) -> int:
        with self.lock:
            now = time.time()
            cutoff = now - self.window
            self.requests[key] = [t for t in self.requests[key] if t > cutoff]
            return max(0, self.max_requests - len(self.requests[key]))


class AdvancedAgentBus:
    def __init__(self) -> None:
        self.agents: Dict[str, Any] = {}
        self.subscriptions: Dict[str, List[str]] = defaultdict(list)  # subject -> [agent_names]
        self.message_queue: List[tuple] = []  # priority queue (neg_priority, timestamp, message)
        self.queue_lock = threading.Lock()
        self.message_log: List[AdvancedMessage] = []
        self.max_log = 5000
        self.handlers: Dict[str, Callable] = {}
        self.running = False
        self.worker_thread: Optional[threading.Thread] = None
        self.dlq = DeadLetterQueue()
        self.circuit_breakers: Dict[str, CircuitBreaker] = defaultdict(CircuitBreaker)
        self.rate_limiters: Dict[str, RateLimiter] = defaultdict(lambda: RateLimiter(100, 60))
        self.metrics = {
            "sent": 0, "delivered": 0, "failed": 0, "dlq": 0,
            "by_type": defaultdict(int), "by_agent": defaultdict(int)
        }
        self.metrics_lock = threading.Lock()

    def register(self, agent_name: str, agent_instance: Any):
        self.agents[agent_name] = agent_instance
        if hasattr(agent_instance, 'on_message'):
            self.handlers[agent_name] = agent_instance.on_message

    def subscribe(self, agent_name: str, subject: str):
        if agent_name not in self.subscriptions[subject]:
            self.subscriptions[subject].append(agent_name)

    def unsubscribe(self, agent_name: str, subject: str):
        if agent_name in self.subscriptions[subject]:
            self.subscriptions[subject].remove(agent_name)

    def send(self, message: AdvancedMessage) -> Optional[AdvancedMessage]:
        # Rate limiting
        if not self.rate_limiters[message.sender].allow(message.sender):
            self.dlq.add(message, "rate_limited")
            self._record_metric("failed")
            return None

        # Circuit breaker
        if not self.circuit_breakers[message.recipient].can_execute():
            self.dlq.add(message, "circuit_breaker_open")
            self._record_metric("failed")
            return None

        # Add to priority queue
        with self.queue_lock:
            heapq.heappush(self.message_queue, (-message.priority, message.timestamp, message))

        self._record_metric("sent", message.type, message.sender)
        return self._process_queue()

    def _process_queue(self) -> Optional[AdvancedMessage]:
        with self.queue_lock:
            if not self.message_queue:
                return None
            _, _, message = heapq.heappop(self.message_queue)

        if message.is_expired():
            self.dlq.add(message, "ttl_expired")
            self._record_metric("failed")
            return None

        return self._deliver(message)

    def _deliver(self, message: AdvancedMessage) -> Optional[AdvancedMessage]:
        message.trace.append(f"{message.sender}->{message.recipient}")

        if message.recipient == "*" or message.recipient == "":
            # Broadcast to all subscribers of subject
            return self._broadcast(message)

        if message.recipient in self.agents:
            return self._deliver_to_agent(message)

        self.dlq.add(message, f"recipient_not_found: {message.recipient}")
        self._record_metric("failed")
        return None

    def _broadcast(self, message: AdvancedMessage) -> Optional[AdvancedMessage]:
        recipients = self.subscriptions.get(message.subject, [])
        if not recipients:
            recipients = list(self.agents.keys())

        responses = []
        for recipient in recipients:
            if recipient != message.sender:
                msg = AdvancedMessage(
                    sender=message.sender,
                    recipient=recipient,
                    type=message.type,
                    subject=message.subject,
                    payload=message.payload,
                    priority=message.priority,
                    correlation_id=message.correlation_id or message.id,
                    reply_to=message.reply_to
                )
                resp = self._deliver_to_agent(msg)
                if resp:
                    responses.append(resp)

        self._record_metric("delivered")
        return responses[0] if responses else None

    def _deliver_to_agent(self, message: AdvancedMessage) -> Optional[AdvancedMessage]:
        agent = self.agents.get(message.recipient)
        if not agent:
            self.dlq.add(message, "agent_not_found")
            self._record_metric("failed")
            return None

        try:
            if hasattr(agent, 'receive_message'):
                result = agent.receive_message(message)
                if isinstance(result, dict):
                    resp = AdvancedMessage(
                        sender=message.recipient,
                        recipient=message.sender,
                        type=MessageType.RESPONSE.value,
                        subject=message.subject,
                        payload=result,
                        correlation_id=message.correlation_id or message.id,
                        reply_to=message.id
                    )
                else:
                    resp = AdvancedMessage(
                        sender=message.recipient,
                        recipient=message.sender,
                        type=MessageType.RESPONSE.value,
                        subject=message.subject,
                        payload={"result": str(result)},
                        correlation_id=message.correlation_id or message.id,
                        reply_to=message.id
                    )
                self.circuit_breakers[message.recipient].record_success()
                self._record_metric("delivered")
                return resp
        except Exception as e:
            self.circuit_breakers[message.recipient].record_failure()
            self.dlq.add(message, f"agent_error: {str(e)}")
            self._record_metric("failed")
            return AdvancedMessage(
                sender=message.recipient,
                recipient=message.sender,
                type=MessageType.ERROR.value,
                subject=message.subject,
                payload={"error": str(e)},
                correlation_id=message.correlation_id or message.id,
                reply_to=message.id
            )

    def request(self, sender: str, recipient: str, subject: str, payload: Dict,
                priority: int = MessagePriority.NORMAL.value,
                timeout: float = 30.0) -> Optional[AdvancedMessage]:
        message = AdvancedMessage(
            sender=sender,
            recipient=recipient,
            type=MessageType.REQUEST.value,
            subject=subject,
            payload=payload,
            priority=priority,
            ttl=timeout,
            correlation_id=str(uuid.uuid4())[:12]
        )
        return self.send(message)

    def publish(self, sender: str, subject: str, payload: Dict,
                priority: int = MessagePriority.NORMAL.value) -> List[AdvancedMessage]:
        message = AdvancedMessage(
            sender=sender,
            recipient="*",
            type=MessageType.EVENT.value,
            subject=subject,
            payload=payload,
            priority=priority
        )
        return self.send(message) or []

    def start_worker(self):
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def stop_worker(self):
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)

    def _worker_loop(self):
        while self.running:
            self._process_queue()
            time.sleep(0.01)

    def _record_metric(self, metric: str, msg_type: str = "", agent: str = ""):
        with self.metrics_lock:
            self.metrics[metric] += 1
            if msg_type:
                self.metrics["by_type"][msg_type] += 1
            if agent:
                self.metrics["by_agent"][agent] += 1

    def get_metrics(self) -> Dict:
        with self.metrics_lock:
            return dict(self.metrics)

    def get_dlq(self) -> List[AdvancedMessage]:
        return self.dlq.get_all()

    def get_agent_status(self) -> Dict:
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


# Global instance
advanced_agent_bus = AdvancedAgentBus()