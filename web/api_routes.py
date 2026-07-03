"""
REST API Blueprint for external integration.
Prefix: /api/v1
"""

import os
import json

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

# Alias for backward compatibility
jsonify = JSONResponse

from core import config
from llm.llm_router import router as llm_router
from llm.model_router import router as model_router
from llm.model_manager import manager as model_manager
from core.cache_manager import cache
from core.message_bus import agent_bus
from tools.tools import TOOLS, call_tool

api_bp = APIRouter(prefix="/api/v1")

_agent = None


def init_routes(agent_instance):
    global _agent
    _agent = agent_instance


def _get_admin_key():
    return os.environ.get("FABLE_ADMIN_KEY", "") or getattr(config, "FABLE_ADMIN_KEY", "")


@api_bp.post("/chat")
async def chat(request: Request):
    data = await request.json()
    message = data.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    try:
        response = _agent.process_message(message)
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
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@api_bp.post("/chat/stream")
async def chat_stream(request: Request):
    data = await request.json()
    message = data.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    def generate():
        messages = [{"role": "user", "content": message}]
        if _agent.llm.loaded:
            for token in _agent.llm.chat_stream(messages):
                yield f"data: {json.dumps({'token': token})}\n\n"
        else:
            resp = _agent.process_message(message)
            for chunk in [resp[i:i + 50] for i in range(0, len(resp), 50)]:
                yield f"data: {json.dumps({'token': chunk})}\n\n"
        yield "data: [DONE]\n\n"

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
