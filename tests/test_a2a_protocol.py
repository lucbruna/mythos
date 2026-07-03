"""Tests for A2A Protocol V2 - Agent-to-Agent Communication."""

import json
import pytest
from core.a2a_protocol import (
    a2a_protocol_v2, a2a_protocol, A2AProtocolV2,
    AgentCard, AgentCapability, AgentStatus, AgentRegistry,
    A2ATask, A2AResponse, TaskStatus, TaskPriority, SSEStream,
    JSONRPCHandler,
)


class TestEnumsAndDataClasses:
    """Tests for A2A enums and data classes."""

    def test_agent_status_values(self):
        """AgentStatus enum should have all states."""
        assert AgentStatus.ACTIVE.value == "active"
        assert AgentStatus.IDLE.value == "idle"
        assert AgentStatus.BUSY.value == "busy"
        assert AgentStatus.ERROR.value == "error"
        assert AgentStatus.OFFLINE.value == "offline"

    def test_task_status_values(self):
        """TaskStatus enum should have all states."""
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.RUNNING.value == "running"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"

    def test_task_priority_values(self):
        """TaskPriority enum should have all states."""
        assert TaskPriority.LOW.value == "low"
        assert TaskPriority.NORMAL.value == "normal"
        assert TaskPriority.HIGH.value == "high"
        assert TaskPriority.CRITICAL.value == "critical"

    def test_agent_capability_creation(self):
        """Creating an AgentCapability should work."""
        cap = AgentCapability(
            name="test_cap",
            description="A test capability",
            parameters={"param1": "value1"},
        )
        assert cap.name == "test_cap"
        assert cap.description == "A test capability"
        assert cap.parameters["param1"] == "value1"
        assert cap.estimated_cost == "medium"

    def test_agent_card_creation(self):
        """Creating an AgentCard should set all fields."""
        card = AgentCard(
            agent_id="agent_1",
            name="Test Agent",
            description="A test agent",
            capabilities=[
                AgentCapability("cap1", "First capability"),
            ],
        )
        assert card.agent_id == "agent_1"
        assert card.name == "Test Agent"
        assert card.version == "1.0.0"
        assert card.status == AgentStatus.IDLE
        assert len(card.capabilities) == 1

    def test_agent_card_to_dict(self):
        """AgentCard.to_dict should return serializable dict."""
        card = AgentCard(
            agent_id="agent_2",
            name="Test Agent",
            description="Testing",
            status=AgentStatus.ACTIVE,
        )
        d = card.to_dict()
        assert d["agent_id"] == "agent_2"
        assert d["name"] == "Test Agent"
        assert d["status"] == "active"
        assert "uptime" in d
        assert "capabilities" in d

    def test_a2a_task_creation(self):
        """Creating an A2ATask should work."""
        task = A2ATask(
            task_id="task_1",
            sender_id="sender_1",
            receiver_id="receiver_1",
            action="process",
            params={"key": "value"},
            priority=TaskPriority.HIGH,
        )
        assert task.task_id == "task_1"
        assert task.action == "process"
        assert task.priority == TaskPriority.HIGH
        assert task.status == TaskStatus.PENDING
        assert task.params["key"] == "value"

    def test_a2a_task_to_dict(self):
        """A2ATask.to_dict should return serializable dict."""
        task = A2ATask(
            task_id="t1", sender_id="s1", receiver_id="r1", action="test",
            streaming=True,
        )
        d = task.to_dict()
        assert d["task_id"] == "t1"
        assert d["streaming"] is True
        assert d["status"] == "pending"

    def test_a2a_response_creation(self):
        """Creating an A2AResponse should work."""
        resp = A2AResponse(
            success=True,
            task_id="t1",
            result={"data": "ok"},
            agent_id="a1",
            latency_ms=42.5,
        )
        assert resp.success is True
        assert resp.result["data"] == "ok"
        assert resp.latency_ms == 42.5

    def test_a2a_response_to_dict_success(self):
        """A2AResponse.to_dict should format success correctly."""
        resp = A2AResponse(success=True, task_id="t1", result="done")
        d = resp.to_dict()
        assert d["jsonrpc"] == "2.0"
        assert d["result"]["success"] is True
        assert d["error"] is None

    def test_a2a_response_to_dict_failure(self):
        """A2AResponse.to_dict should format failure correctly."""
        resp = A2AResponse(success=False, task_id="t1", error="Failed")
        d = resp.to_dict()
        assert d["result"] is None
        assert d["error"]["message"] == "Failed"


class TestSSEStream:
    """Tests for the SSE streaming system."""

    def test_create_stream(self):
        """Creating a stream should return an ID."""
        sse = SSEStream()
        sid = sse.create_stream()
        assert isinstance(sid, str)
        assert len(sid) > 0

    def test_create_stream_with_id(self):
        """Creating a stream with custom ID should use it."""
        sse = SSEStream()
        sid = sse.create_stream("my_stream")
        assert sid == "my_stream"

    def test_publish_and_get_events(self):
        """Publishing events should make them retrievable."""
        sse = SSEStream()
        sid = sse.create_stream("test_stream")
        sse.publish(sid, "task.started", {"task_id": "t1"})
        sse.publish(sid, "task.completed", {"task_id": "t1"})

        events = sse.get_events(sid)
        assert len(events) == 2
        assert events[0]["event"] == "task.started"
        assert events[1]["event"] == "task.completed"

    def test_get_events_since_timestamp(self):
        """Getting events since a timestamp should filter correctly."""
        import time
        sse = SSEStream()
        sid = sse.create_stream("time_test")
        sse.publish(sid, "event1", {"data": 1})
        time.sleep(0.01)
        mark = time.time()
        time.sleep(0.01)
        sse.publish(sid, "event2", {"data": 2})

        events = sse.get_events(sid, since=mark)
        assert len(events) == 1
        assert events[0]["event"] == "event2"

    def test_subscribe(self):
        """Subscribing should not raise errors."""
        sse = SSEStream()
        sse.create_stream("sub_test")
        sse.subscribe("sub_test", "agent_1")  # Should not crash

    def test_stream_count(self):
        """Stream count should reflect active streams."""
        sse = SSEStream()
        sse.create_stream("s1")
        sse.create_stream("s2")
        assert sse.stream_count >= 2

    def test_max_history(self):
        """Stream should respect max history limit."""
        sse = SSEStream()
        sid = sse.create_stream("history_test")
        for i in range(200):
            sse.publish(sid, "evt", {"i": i})
        events = sse.get_events(sid)
        assert len(events) <= 100

    def test_format_sse(self):
        """Formatting an event as SSE should produce proper format."""
        sse = SSEStream()
        formatted = sse.format_sse({
            "id": "123", "event": "test", "data": {"key": "val"},
        })
        assert "id: 123" in formatted
        assert "event: test" in formatted
        assert "data:" in formatted


class TestAgentRegistry:
    """Tests for the A2A Agent Registry."""

    def test_register_agent(self):
        """Registering an agent should add it to the registry."""
        registry = AgentRegistry()
        card = AgentCard(agent_id="reg_1", name="Reg Agent", description="Test")
        assert registry.register(card) is True

    def test_unregister_agent(self):
        """Unregistering an agent should remove it."""
        registry = AgentRegistry()
        card = AgentCard(agent_id="unreg_1", name="Unreg Agent", description="Test")
        registry.register(card)
        assert registry.unregister("unreg_1") is True
        assert registry.get_card("unreg_1") is None

    def test_unregister_nonexistent(self):
        """Unregistering a nonexistent agent should return False."""
        registry = AgentRegistry()
        assert registry.unregister("nonexistent") is False

    def test_discover_all(self):
        """Discovering without filter should return all agents."""
        registry = AgentRegistry()
        registry.register(AgentCard("a1", "Agent 1", "First"))
        registry.register(AgentCard("a2", "Agent 2", "Second"))
        agents = registry.discover()
        assert len(agents) == 2

    def test_discover_by_capability(self):
        """Discovering by capability should filter correctly."""
        registry = AgentRegistry()
        card1 = AgentCard("cap_a1", "Agent A", "Has coding",
                          capabilities=[AgentCapability("code", "Can code")])
        card2 = AgentCard("cap_a2", "Agent B", "Has writing",
                          capabilities=[AgentCapability("write", "Can write")])
        registry.register(card1)
        registry.register(card2)

        coders = registry.discover("code")
        assert len(coders) == 1
        assert coders[0].agent_id == "cap_a1"

    def test_find_best_agent(self):
        """Finding best agent should return the most capable."""
        registry = AgentRegistry()
        registry.register(AgentCard(
            "best_1", "Code Expert", "Expert coder",
            status=AgentStatus.ACTIVE,
            capabilities=[AgentCapability("code", "Can code")],
            max_concurrent_tasks=5,
        ))
        registry.register(AgentCard(
            "best_2", "Data Expert", "Expert analyst",
            status=AgentStatus.ACTIVE,
            capabilities=[AgentCapability("data", "Can analyze")],
            max_concurrent_tasks=5,
        ))

        best = registry.find_best_agent("I need coding help")
        assert best is not None
        assert "code" in best.name.lower() or "code" in str(best.capabilities).lower()

    def test_find_best_no_agents(self):
        """Finding best with no agents should return None."""
        registry = AgentRegistry()
        assert registry.find_best_agent("anything") is None

    def test_get_card(self):
        """Getting an agent card should return the correct card."""
        registry = AgentRegistry()
        card = AgentCard("get1", "Get Agent", "Test")
        registry.register(card)
        assert registry.get_card("get1") is card
        assert registry.get_card("unknown") is None

    def test_get_all_agents(self):
        """Getting all agents should return list."""
        registry = AgentRegistry()
        registry.register(AgentCard("all1", "A1", ""))
        registry.register(AgentCard("all2", "A2", ""))
        assert len(registry.get_all_agents()) == 2

    def test_get_statistics(self):
        """Registry statistics should be available."""
        registry = AgentRegistry()
        registry.register(AgentCard("stat1", "Stats Agent", "", status=AgentStatus.ACTIVE))
        stats = registry.get_statistics()
        assert stats["total_agents"] >= 1
        assert stats["active_agents"] >= 1


class TestJSONRPCHandler:
    """Tests for the JSON-RPC handler."""

    def test_handle_get_card(self):
        """a2a.agent.card should return agent card."""
        protocol = A2AProtocolV2()
        response = protocol.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "a2a.agent.card",
            "params": {},
            "id": 1,
        })
        assert response is not None
        assert response["jsonrpc"] == "2.0"
        assert "result" in response
        assert response["id"] == 1

    def test_handle_discover(self):
        """a2a.agent.discover should return agents list."""
        protocol = A2AProtocolV2()
        response = protocol.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "a2a.agent.discover",
            "params": {},
            "id": 2,
        })
        assert response is not None
        assert "result" in response
        assert len(response["result"]) >= 1

    def test_handle_unknown_method(self):
        """Unknown method should return error."""
        protocol = A2AProtocolV2()
        response = protocol.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "unknown.method",
            "params": {},
            "id": 3,
        })
        assert "error" in response
        assert response["error"]["code"] == -32601

    def test_handle_notification(self):
        """Notification without ID should return None."""
        protocol = A2AProtocolV2()
        response = protocol.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "a2a.agent.heartbeat",
            "params": {},
        })
        assert response is None


class TestA2AProtocolV2:
    """Tests for the main A2A Protocol V2."""

    def test_protocol_initialization(self):
        """Protocol should initialize with registered local agent."""
        protocol = A2AProtocolV2()
        assert protocol.agent_id is not None
        assert protocol.agent_id.startswith("agent_")

    def test_get_agent_card(self):
        """Getting local agent card should return dict."""
        card = a2a_protocol_v2.get_agent_card()
        assert card is not None
        assert card["name"] == "Mythos AI Agent"
        assert card["version"] == "4.0.0"
        assert len(card["capabilities"]) >= 6

    def test_get_agent_card_by_id(self):
        """Getting agent card by ID should return correct card."""
        card = a2a_protocol_v2.get_agent_card(a2a_protocol_v2.agent_id)
        assert card is not None
        assert card["agent_id"] == a2a_protocol_v2.agent_id

    def test_register_and_unregister_external_agent(self):
        """Registering and unregistering external agents should work."""
        card = AgentCard(
            agent_id="ext_agent",
            name="External Agent",
            description="An external agent",
            capabilities=[AgentCapability("search", "Can search")],
        )
        assert a2a_protocol_v2.register_agent(card) is True
        assert a2a_protocol_v2.unregister_agent("ext_agent") is True

    def test_discover_agents(self):
        """Discovering agents should include local agent."""
        agents = a2a_protocol_v2.discover_agents()
        assert len(agents) >= 1

    def test_register_handler(self):
        """Registering a handler should work."""
        protocol = A2AProtocolV2()
        def my_handler(params, context):
            return {"processed": True}
        protocol.register_handler("my_action", my_handler)
        stats = protocol.get_statistics()
        assert stats["registered_handlers"] >= 1

    def test_send_task(self):
        """Sending a task should create it correctly."""
        protocol = A2AProtocolV2()
        task = protocol.send_task(
            receiver_id=protocol.agent_id,
            action="process",
            params={"data": "test"},
            priority="high",
        )
        assert task.task_id.startswith("task_")
        assert task.receiver_id == protocol.agent_id
        assert task.params["data"] == "test"
        assert task.priority == TaskPriority.HIGH

    def test_send_task_with_streaming(self):
        """Sending a task with streaming should create SSE stream."""
        protocol = A2AProtocolV2()
        task = protocol.send_task(
            receiver_id=protocol.agent_id,
            action="process",
            streaming=True,
        )
        assert task.streaming is True

    def test_execute_task_success(self):
        """Executing a task with a handler should succeed."""
        protocol = A2AProtocolV2()
        def echo_handler(params, context):
            return params.get("message", "ok")

        protocol.register_handler("echo", echo_handler)
        task = protocol.send_task(protocol.agent_id, "echo", {"message": "hello"})
        response = protocol.execute_task(task)
        assert response.success is True
        assert response.result == "hello"
        assert response.latency_ms >= 0

    def test_execute_task_no_handler(self):
        """Executing a task without handler should fail."""
        protocol = A2AProtocolV2()
        task = protocol.send_task(protocol.agent_id, "no_such_handler")
        response = protocol.execute_task(task)
        assert response.success is False
        assert "handler" in response.error.lower()

    def test_execute_task_handler_error(self):
        """Handler raising exception should result in failure."""
        protocol = A2AProtocolV2()
        def failing_handler(params, context):
            raise ValueError("Handler error")

        protocol.register_handler("failing", failing_handler)
        task = protocol.send_task(protocol.agent_id, "failing")
        response = protocol.execute_task(task)
        assert response.success is False
        assert "Handler error" in response.error

    def test_delegate_task_local(self):
        """Delegating a task locally should execute it."""
        protocol = A2AProtocolV2()
        def process_handler(params, context):
            return f"Processed: {params.get('data', 'none')}"

        protocol.register_handler("process", process_handler)
        response = protocol.delegate_task("Test task", {"data": "hello"})
        assert response.success is True
        assert "Processed" in response.result

    def test_get_task(self):
        """Getting a task by ID should work."""
        protocol = A2AProtocolV2()
        task = protocol.send_task(protocol.agent_id, "process")
        retrieved = protocol.get_task(task.task_id)
        assert retrieved is not None
        assert retrieved.task_id == task.task_id

    def test_cancel_task(self):
        """Cancelling a pending task should succeed."""
        protocol = A2AProtocolV2()
        task = protocol.send_task(protocol.agent_id, "process")
        assert protocol.cancel_task(task.task_id) is True
        assert task.status == TaskStatus.CANCELLED

    def test_cancel_nonexistent_task(self):
        """Cancelling a nonexistent task should return False."""
        protocol = A2AProtocolV2()
        assert protocol.cancel_task("nonexistent") is False

    def test_get_agent_card_json(self):
        """Getting agent card JSON should include schema."""
        card_json = a2a_protocol_v2.get_agent_card_json()
        assert "$schema" in card_json
        assert card_json["$schema"] == "https://schemas.adk.dev/agent-card.json"

    def test_get_statistics(self):
        """Protocol statistics should be available."""
        stats = a2a_protocol_v2.get_statistics()
        assert "tasks_sent" in stats
        assert "uptime_seconds" in stats
        assert "registry" in stats

    def test_singleton_consistency(self):
        """a2a_protocol should reference the v2 instance."""
        assert a2a_protocol is a2a_protocol_v2

    def test_thread_safety(self):
        """Concurrent protocol operations should not crash."""
        import threading
        protocol = A2AProtocolV2()
        errors = []

        def run_ops():
            try:
                for i in range(20):
                    protocol.send_task(protocol.agent_id, "process")
                    protocol.delegate_task(f"Task {i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run_ops) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestBackwardCompatibility:
    """Tests for backward compatibility with old A2A code."""

    def test_old_interface_register_agent(self):
        """Old-style register_agent should still work."""
        card = AgentCard(
            agent_id="old_agent",
            name="Old Agent",
            description="Old style",
            capabilities=[AgentCapability("old", "Old capability")],
        )
        assert a2a_protocol.register_agent(card) is True
        assert a2a_protocol.unregister_agent("old_agent") is True

    def test_old_interface_discover(self):
        """Old-style discover should work via v2."""
        agents = a2a_protocol.discover_agents()
        assert isinstance(agents, list)

    def test_old_interface_register_handler(self):
        """Old-style register_handler should work."""
        def handler(p, c):
            return "old_style"
        a2a_protocol.register_handler("old_test", handler)
        # Verify it's accessible via v2
        assert "old_test" in a2a_protocol_v2._handlers
