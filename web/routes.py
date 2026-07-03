"""Auth, feedback, data-export API routes."""
from __future__ import annotations

import logging
import secrets
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from core.auth_v2 import auth_manager, Role
from core.data_exporter import export_user_data, delete_user_data
from core.sso import sso_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


# ─── Auth ──────────────────────────────────────────────────────────

@router.post("/auth/login")
async def login(body: dict):
    email = body.get("email", "")
    password = body.get("password", "")
    # Support simple password-only login (mythos2024)
    if not email:
        from core.auth import auth_manager as simple_auth
        success, result = simple_auth.login(password)
        if success:
            return {"success": True, "token": result, "user": {"role": "admin"}}
        raise HTTPException(401, result or "Invalid credentials")
    token = auth_manager.authenticate(email, password)
    if token is None:
        raise HTTPException(401, "Invalid credentials")
    user = auth_manager.validate_token(token)
    return {"token": token, "user": user.to_dict() if user else {}}


@router.post("/auth/register")
async def register(body: dict):
    email = body.get("email", "")
    password = body.get("password", "")
    name = body.get("name", "")
    user = auth_manager.register(email, password, name)
    if user is None:
        raise HTTPException(409, "Email already registered")
    token = auth_manager.authenticate(email, password)
    return {"token": token, "user": user.to_dict()}


@router.get("/auth/me")
async def get_current_user(request: Request):
    token = _extract_token(request)
    if not token:
        raise HTTPException(401, "Not authenticated")
    user = auth_manager.validate_token(token)
    if user is None:
        raise HTTPException(401, "Invalid token")
    return {"user": user.to_dict()}


@router.post("/auth/api-key")
async def create_api_key(request: Request):
    token = _extract_token(request)
    user = auth_manager.validate_token(token or "")
    if user is None:
        raise HTTPException(401, "Not authenticated")
    key = auth_manager.create_api_key(user.id)
    return {"api_key": key}


# ─── Feedback ──────────────────────────────────────────────────────

@router.post("/feedback")
async def submit_feedback(body: dict):
    from core.learning import record_feedback
    message_id = body.get("message_id", "")
    session_id = body.get("session_id", "")
    rating = body.get("rating", "")
    record_feedback(message_id, session_id, rating)
    return {"status": "ok"}


# ─── Data Export / GDPR ────────────────────────────────────────────

@router.get("/data/export")
async def export_data(request: Request):
    token = _extract_token(request)
    user = auth_manager.validate_token(token or "") if token else None
    user_id = user.id if user else "anonymous"
    buf = export_user_data(user_id)
    if buf is None:
        raise HTTPException(404, "No data to export")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=mythos-data-{user_id}.zip"},
    )


@router.delete("/data/account")
async def delete_account(request: Request):
    token = _extract_token(request)
    user = auth_manager.validate_token(token or "") if token else None
    user_id = user.id if user else "anonymous"
    delete_user_data(user_id)
    return {"status": "deleted"}


# ─── SSO / OAuth ──────────────────────────────────────────────────

@router.get("/auth/oauth/providers")
async def oauth_providers():
    return {
        "providers": sso_manager.get_providers(),
        "enabled": sso_manager.is_enabled(),
    }


@router.get("/auth/oauth/login/{provider}")
async def oauth_login(provider: str):
    if provider not in sso_manager.get_providers():
        raise HTTPException(400, f"Unsupported provider: {provider}")
    result = sso_manager.get_authorize_url(provider)
    if result is None:
        raise HTTPException(500, "Failed to generate authorize URL")
    state, url = result
    return {"authorize_url": url, "state": state}


@router.get("/auth/oauth/callback")
async def oauth_callback(state: str, code: str):
    user_info = sso_manager.handle_callback(state, code)
    if user_info is None:
        raise HTTPException(401, "OAuth authentication failed")
    email = user_info.get("email", "")
    if not email:
        email = f"{user_info.get('id', 'unknown')}@{user_info['provider']}.oauth"
    user = auth_manager.get_user_by_email(email)
    if user is None:
        user = auth_manager.register(email, secrets.token_urlsafe(16), user_info.get("name", email))
        if user is None:
            raise HTTPException(409, "Registration failed")
    token = auth_manager.authenticate(email, "")
    if token is None:
        token = auth_manager._create_token(user.id)
    return {"token": token, "user": user.to_dict() if hasattr(user, 'to_dict') else {"id": user.id, "email": email}}


# ─── Helpers ───────────────────────────────────────────────────────

def _extract_token(request: Request) -> Optional[str]:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:]
    return request.headers.get("X-API-Key", None)
