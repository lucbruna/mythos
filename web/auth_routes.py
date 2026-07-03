import os
import logging
logger = logging.getLogger(__name__)
import json
import base64

from fastapi import Request
from fastapi.responses import JSONResponse, HTMLResponse, RedirectResponse

from core import config
from core.auth import auth_manager, AUTH_ENABLED


ADMIN_PREFIXES = ('/api/admin/', '/api/security/', '/api/backups/')


async def auth_middleware(request: Request, call_next):
    """Global auth check + admin key for sensitive routes."""
    path = request.url.path
    public_routes = ('/api/auth/login', '/api/auth/status', '/login', '/static/')
    if any(path.startswith(r) for r in public_routes):
        return await call_next(request)

    if AUTH_ENABLED:
        token = request.headers.get("X-Auth-Token") or request.query_params.get("token", "")
        session_cookie = request.cookies.get("session", "")
        if session_cookie:
            try:
                try:
                    decoded = base64.b64decode(session_cookie).decode()
                except Exception:
                    decoded = session_cookie
                session_data = json.loads(decoded)
                token = token or session_data.get("auth_token", "")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        if not auth_manager.verify(token):
            if path.startswith('/api/'):
                return JSONResponse({"error": "Não autenticado", "auth_required": True}, status_code=401)
            return RedirectResponse("/login")

    if any(path.startswith(p) for p in ADMIN_PREFIXES):
        if request.method == 'GET':
            return await call_next(request)
        admin_key = request.headers.get('X-Admin-Key', '')
        expected = os.environ.get('FABLE_ADMIN_KEY', '') or getattr(config, 'FABLE_ADMIN_KEY', '')
        if expected and admin_key != expected:
            return JSONResponse({'error': 'Admin authentication required'}, status_code=401)

    return await call_next(request)


def register_auth_routes(app):
    @app.post("/api/auth/login")
    async def api_auth_login(request: Request):
        data = await request.json()
        password = data.get("password", "")
        success, result = auth_manager.login(password)
        if success:
            response = JSONResponse({"success": True, "token": result})
            cookie_val = base64.b64encode(json.dumps({"auth_token": result}).encode()).decode()
            response.set_cookie("session", cookie_val, max_age=86400)
            return response
        return JSONResponse({"success": False, "error": result}, status_code=401)

    @app.post("/api/auth/logout")
    async def api_auth_logout(request: Request):
        token = ""
        session_cookie = request.cookies.get("session", "")
        if session_cookie:
            try:
                try:
                    decoded = base64.b64decode(session_cookie).decode()
                except Exception:
                    decoded = session_cookie
                session_data = json.loads(decoded)
                token = session_data.get("auth_token", "")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        if token:
            auth_manager.logout(token)
        response = JSONResponse({"success": True})
        response.delete_cookie("session")
        return response

    @app.get("/api/auth/status")
    async def api_auth_status():
        return JSONResponse({
            "enabled": auth_manager.get_stats()["enabled"],
            "authenticated": auth_manager.get_stats()["enabled"] is False or True,
        })
