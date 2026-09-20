"""
REST API Blueprint for external integration.
Prefix: /api/v1
"""

import os
import json
import asyncio

from core import config
from core.cache_manager import cache
from core.message_bus import agent_bus
from core.performance_metrics import performance_metrics
from core.safe_response_cache import is_cacheable_query, session_response_cache
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from llm.model_manager import manager as model_manager
from llm.model_router import router as model_router
from tools.tools import TOOLS, call_tool
from web.chat_service import ChatService, QueueFullError

# Alias for backward compatibility
jsonify = JSONResponse

api_bp = APIRouter(prefix="/api/v1")

_agent = None
_chat_service = None


def init_routes(agent_instance):
    global _agent, _chat_service
    _agent = agent_instance
    _chat_service = ChatService(agent_instance)


def _get_admin_key():
    return os.environ.get("FABLE_ADMIN_KEY", "") or getattr(config, "FABLE_ADMIN_KEY", "")


def _chat_priority(data: dict) -> int:
    """Return a bounded caller-supplied priority for the admission queue."""
    try:
        return min(10, max(0, int(data.get("priority", 5))))
    except (TypeError, ValueError):
        return 5


def _cache_scope(data: dict) -> str:
    """Return an explicit opaque session scope, never a shared fallback."""
    scope = str(data.get("session_id", "")).strip()
    return scope if 8 <= len(scope) <= 128 else ""


def _chat_timeout(data: dict) -> float | None:
    """Return a bounded caller-supplied deadline in seconds, if any."""
    try:
        value = float(data.get("timeout", 0))
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return min(600.0, max(1.0, value))


@api_bp.post("/chat")
async def chat(request: Request):
    data = await request.json()
    message = data.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    try:
        scope = _cache_scope(data)
        if scope and is_cacheable_query(message):
            cached = session_response_cache.get(scope, message)
            if cached is not None:
                performance_metrics.increment("chat_response_cache_hits_total")
                return JSONResponse({
                    "response": cached,
                    "backend_used": "response_cache",
                    "model_used": "cached",
                    "cached": True,
                })
            performance_metrics.increment("chat_response_cache_misses_total")
        response = await _chat_service.complete(
            message, priority=_chat_priority(data), scope=scope, timeout=_chat_timeout(data)
        )
        if scope:
            session_response_cache.put(scope, message, response)
        status = _agent.get_status()
        backend_used = "local" if status.get("model_loaded") else (
            next(
                (
                    b["backend"]
                    for b in status.get("llm_backends", [])
                    if b.get("available") and b.get("key_configured") and b["backend"] != "local"
                ),
                "none",
            )
        )
        model_used = status.get("model_name") or "Unknown"
        return JSONResponse({
            "response": response,
            "backend_used": backend_used,
            "model_used": model_used,
            "cached": False,
        })
    except QueueFullError:
        return JSONResponse({"error": "Servidor ocupado. Tente novamente."}, status_code=429)
    except asyncio.TimeoutError:
        return JSONResponse({"error": "Tempo limite excedido aguardando o modelo."}, status_code=504)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.post("/chat/stream")
async def chat_stream(request: Request):
    data = await request.json()
    message = data.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    scope = _cache_scope(data)
    timeout = _chat_timeout(data)

    async def generate():
        try:
            async for event in _chat_service.stream(
                message, priority=_chat_priority(data), scope=scope, timeout=timeout
            ):
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        except QueueFullError:
            payload = {"type": "error", "error": "Servidor ocupado. Tente novamente."}
            yield f"event: error\ndata: {json.dumps(payload)}\n\n"
        except asyncio.TimeoutError:
            payload = {"type": "error", "error": "Tempo limite excedido aguardando o modelo."}
            yield f"event: error\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@api_bp.get("/agents")
async def list_agents():
    agents_info = []
    for name, instance in agent_bus.agents.items():
        agents_info.append({
            "name": name,
            "role": getattr(instance, "role", ""),
            "description": getattr(instance, "description", ""),
            "capabilities": getattr(instance, "capabilities", []),
            "is_busy": getattr(instance, "is_busy", False),
        })
    return JSONResponse({"agents": agents_info})


@api_bp.post("/agents/{name}/execute")
async def execute_agent(name: str, request: Request):
    data = await request.json()
    task = data.get("task", "")
    params = data.get("params", {})

    instance = agent_bus.agents.get(name)
    if not instance:
        return JSONResponse({"error": f"Agent '{name}' not found"}, status_code=404)

    try:
        task_payload = {"type": task, **params}
        if hasattr(instance, "receive_task"):
            result = instance.receive_task(task_payload)
        else:
            result = {"error": "Agent does not support task execution"}
        return JSONResponse({"success": True, "result": result})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.get("/tools")
async def list_tools():
    tools_info = []
    for name, tool in TOOLS.items():
        tools_info.append({
            "name": name,
            "description": tool.get("description", ""),
            "params": tool.get("params", []),
        })
    return JSONResponse({"tools": tools_info})


@api_bp.post("/tools/{name}/call")
async def call_tool_endpoint(name: str, request: Request):
    data = await request.json()
    params = data.get("params", {})

    if name not in TOOLS:
        return JSONResponse({"error": f"Tool '{name}' not found"}, status_code=404)

    try:
        result = call_tool(name, **params)
        return JSONResponse({"success": True, "result": result})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.get("/status")
async def system_status():
    try:
        return JSONResponse(_agent.get_status())
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.get("/metrics/performance")
async def performance_status():
    """Return bounded operational metrics for an authenticated operator."""
    snapshot = performance_metrics.snapshot()
    snapshot["chat_admission"] = _chat_service.status() if _chat_service else {}
    snapshot["response_cache"] = session_response_cache.stats()
    return JSONResponse(snapshot)


@api_bp.get("/models")
async def list_models():
    try:
        models = model_manager.list_available()
        router_status = model_router.get_status()
        return JSONResponse({
            "models": models,
            "router_status": router_status,
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.post("/models/load")
async def load_model(request: Request):
    data = await request.json()
    model_id = data.get("model", "")
    if not model_id:
        return JSONResponse({"error": "model field is required"}, status_code=400)

    try:
        success = _agent.load_model(model_id)
        if success:
            return JSONResponse({"success": True, "model": model_id})
        return JSONResponse({"success": False, "error": "Failed to load model"}, status_code=500)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.post("/cache/clear")
async def clear_cache():
    try:
        cache.response_cache.clear()
        cache.file_cache.clear()
        cache.code_index_cache.clear()
        cache.file_index_cache.clear()
        return JSONResponse({"success": True, "message": "All caches cleared"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
