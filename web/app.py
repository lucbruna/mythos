"""
╔══════════════════════════════════════════════════════════════╗
║       FASTAPI WEB SERVER - Real-time Chat UI (Async)        ║
║       Online/Offline + Personal + Streaming + WebSocket     ║
╚══════════════════════════════════════════════════════════════╝

Migrated from Flask to FastAPI for native async support.
Uses python-socketio ASGI middleware for backward-compatible
Socket.IO protocol (no frontend changes needed).
"""

import os
import sys
import json
import time
import asyncio
import tempfile
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

os.environ['PYTHONIOENCODING'] = 'utf-8'
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

from fastapi import FastAPI, Request, UploadFile, File, Form, Query, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

import socketio as python_socketio

import logging

# Initialize safe logging handler FIRST to handle emoji in logs
import core.log_config  # noqa: F401

logger = logging.getLogger(__name__)

from core import config
from core.session_manager import SessionManager
from llm.engine import AIAgent
from llm.model_manager import manager as model_manager
from core.learning import learning
from core.online_manager import online
from core.cache_manager import cache
from core.personal_profile import profile
from tools.photo_editor import photo_editor
from tools.document_generator import (
    pdf_generator, docx_generator, bundle_manager,
    generate_prova_escolar, generate_relatorio, generate_certificado,
    list_documents, download_dashboard_bundle,
    generate_school_test, generate_report, generate_certificate,
)
from core.log_manager import log_manager
from core.backup_manager import backup_manager
from core.database import db
from core.security import security
from core.rag_pipeline import rag_pipeline
from core.file_pipeline import file_pipeline
from core.updater import updater
from web.admin_panel import admin_panel
from core.webhook_manager import webhooks
from core.knowledge_graph import knowledge_graph
from core.voice_io import voice
from core.rate_limiter import rate_limiter
from core.shutdown import setup_signal_handlers, register_shutdown_callback
from web.routes import router as api_router
from web.video_factory_api import router as video_factory_router
from core.auth import auth_manager, AUTH_ENABLED
from core.error_tracking import init_sentry, capture_exception
from core.performance_metrics import performance_metrics
from core.volktra_manager import volktra_manager
from core.local_llm_manager import local_llm_manager
from core.volktra_bridge import volktra_bridge, VolktraBridgeError
from starlette.concurrency import run_in_threadpool
init_sentry()

# ═══ Request Queue (Multi-Worker) ═════════════════════════════
import queue as queue_module

_chat_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chat")
_request_queue = queue_module.Queue()
_queue_worker = None
_queue_lock = threading.Lock()


def _queue_processor():
    """Background worker that processes queued requests with thread pool."""
    while True:
        try:
            item = _request_queue.get()
            if item is None:
                break
            fn = item.get("fn")
            callback = item.get("callback")
            if fn and callback:
                def _run_task(f=fn, cb=callback):
                    try:
                        result = f()
                        cb(result)
                    except Exception as e:
                        cb({"error": str(e)})
                _chat_executor.submit(_run_task)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)


def ensure_queue_worker():
    global _queue_worker
    with _queue_lock:
        if _queue_worker is None or not _queue_worker.is_alive():
            _queue_worker = threading.Thread(target=_queue_processor, daemon=True)
            _queue_worker.start()


def enqueue_request(fn, callback):
    ensure_queue_worker()
    _request_queue.put({"fn": fn, "callback": callback})


# ═══ Upload settings ══════════════════════════════════════════
UPLOAD_FOLDER = os.path.join(config.DATA_DIR, "photos", "uploads")
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tiff'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

UPLOAD_ANY_DIR = os.path.join(config.DATA_DIR, "uploads")
os.makedirs(UPLOAD_ANY_DIR, exist_ok=True)
PHOTO_UPLOAD_DIR = os.path.join(config.DATA_DIR, "photos", "uploads")
os.makedirs(PHOTO_UPLOAD_DIR, exist_ok=True)

# ═══ Root paths ═══════════════════════════════════════════════
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ═══ Python-SocketIO (ASGI) ══════════════════════════════════
sio = python_socketio.AsyncServer(
    async_mode='asgi',
    cors_allowed_origins='*',
    ping_timeout=60,
    ping_interval=25,
    max_http_buffer_size=10_000_000,
    logger=False,
    engineio_logger=False,
)

# ═══ FastAPI App ═════════════════════════════════════════════
app = FastAPI(title="MYTHOS AI", version=config.VERSION, docs_url="/docs", redoc_url="/redoc")
app.include_router(api_router)
app.include_router(video_factory_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def performance_metrics_middleware(request: Request, call_next):
    """Record gateway latency without retaining request content or identities."""
    operation = "api" if request.url.path.startswith("/api/") else "web"
    with performance_metrics.measure(operation):
        return await call_next(request)

# Mount static files and templates
app.mount("/static", StaticFiles(directory=os.path.join(_root, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(_root, "templates"))

# ─── React SPA Frontend ──────────────────────────────────
_frontend_dist = os.path.join(_root, "frontend", "dist")
if os.path.isdir(_frontend_dist):
    app.mount("/app", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
    _frontend_assets = os.path.join(_frontend_dist, "assets")
    if os.path.isdir(_frontend_assets):
        app.mount("/assets", StaticFiles(directory=_frontend_assets), name="frontend-assets")
    for _extra in ("favicon.svg", "icons.svg", "manifest.json", "sw.js"):
        _extra_path = os.path.join(_frontend_dist, _extra)
        if os.path.isfile(_extra_path):
            @app.get(f"/{_extra}", response_class=FileResponse)
            async def _serve_root_asset(path=_extra_path):
                return FileResponse(path)
    logger.info("React frontend mounted at /app + /assets")

# ─── KubeezCut Video Studio ────────────────────────────────
_kubeezcut_dist = os.path.join(_root, "clones", "kubeezcut", "dist")
if os.path.isdir(_kubeezcut_dist):
    app.mount("/video-studio", StaticFiles(directory=_kubeezcut_dist, html=True), name="kubeezcut")
    logger.info("KubeezCut video studio mounted at /video-studio")
else:
    logger.info("KubeezCut dist not found at %s", _kubeezcut_dist)

# ═══ Socket.IO + FastAPI ASGI Combo ══════════════════════════
socket_app = python_socketio.ASGIApp(sio, other_asgi_app=app)


# ═══ Auth Middleware ══════════════════════════════════════════
ADMIN_PREFIXES = ('/api/admin/', '/api/security/', '/api/backups/')


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Auth check for API routes only. Frontend SPA handles its own auth."""
    path = request.url.path

    # Only protect API routes
    if not path.startswith('/api/'):
        return await call_next(request)

    # Public API endpoints (no auth required)
    public_api = ('/api/auth/login', '/api/auth/register', '/api/auth/status', '/api/auth/oauth/', '/api/photo/')
    if any(path.startswith(r) for r in public_api):
        return await call_next(request)

    # Auth check for protected API routes
    if AUTH_ENABLED:
        token = request.headers.get("X-Auth-Token") or request.query_params.get("token", "")
        session_cookie = request.cookies.get("session", "")
        if session_cookie:
            try:
                import base64
                try:
                    decoded = base64.b64decode(session_cookie).decode()
                except Exception:
                    decoded = session_cookie
                session_data = json.loads(decoded)
                token = token or session_data.get("auth_token", "")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        if not auth_manager.verify(token):
            from core.auth_v2 import auth_manager as auth_v2
            if not auth_v2.validate_token(token):
                return JSONResponse({"error": "Nao autenticado", "auth_required": True}, status_code=401)

    # Admin key check for sensitive routes
    if any(path.startswith(p) for p in ADMIN_PREFIXES):
        if request.method == 'GET':
            return await call_next(request)
        admin_key = request.headers.get('X-Admin-Key', '')
        expected = os.environ.get('FABLE_ADMIN_KEY', '') or getattr(config, 'FABLE_ADMIN_KEY', '')
        if expected and admin_key != expected:
            return JSONResponse({'error': 'Admin authentication required'}, status_code=401)

    return await call_next(request)


# ═══ Connection Manager ═══════════════════════════════════════
class ConnectionManager:
    """Track connected Socket.IO clients."""
    def __init__(self) -> None:
        self._sessions: dict = {}  # sid -> {ip, connected_at}

    def connect(self, sid, environ=None):
        self._sessions[sid] = {
            "ip": (environ or {}).get("REMOTE_ADDR", "unknown"),
            "connected_at": time.time(),
        }

    def disconnect(self, sid):
        self._sessions.pop(sid, None)

    def get_all(self):
        return list(self._sessions.keys())


conn_manager = ConnectionManager()


# ═══ Global State (lazy init - created in startup) ═══════
agent = None
session_manager = None

# ═══ Mount API v1 Router ═══════════════════════════════════
from web.api_routes import api_bp
app.include_router(api_bp)


def init_agent():
    """Initialize AIAgent and session manager (deferred from module-level
    to avoid import lock deadlock from AIAgent.__init__ threads)."""
    global agent, session_manager
    if agent is not None:
        return
    agent = AIAgent()
    # Pré-inicializa agentes multi-agente no startup (evita lazy init na dashboard)
    try:
        agent._ensure_agents()
        logger.info("Agentes multi-agente inicializados no startup")
    except Exception as e:
        logger.warning("Falha ao inicializar agentes no startup: %s", e)
    session_manager = SessionManager()
    if not session_manager.current:
        sid = session_manager.create("Chat 1")
        session_manager.current = sid
        agent.conversation.session_id = sid
    try:
        cache.preload_all()
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    from web.api_routes import init_routes
    init_routes(agent)


# ═══ Page Routes ═════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    frontend_index = os.path.join(_root, "frontend", "dist", "index.html")
    if os.path.isfile(frontend_index):
        with open(frontend_index, encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>MYTHOS AI</h1><p><a href='/app'>Ir para o App</a></p>")


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html")


@app.get("/photo-editor", response_class=HTMLResponse)
async def photo_editor_page(request: Request):
    return templates.TemplateResponse(request, "photo_editor_pro.html")


# ─── VolktraEditor (unified Editor tab) ───────────────────────────────
register_shutdown_callback(volktra_manager.stop)


@app.get("/api/volktra/status")
async def volktra_status():
    """Return the status of the embedded VolktraEditor server."""
    return JSONResponse(volktra_manager.get_status())


@app.post("/api/volktra/start")
async def volktra_start():
    """Ensure the embedded VolktraEditor server is running."""
    status = await run_in_threadpool(volktra_manager.ensure_running)
    return JSONResponse(status)


@app.post("/api/volktra/stop")
async def volktra_stop():
    """Stop the embedded VolktraEditor server."""
    await run_in_threadpool(volktra_manager.stop)
    return JSONResponse(volktra_manager.get_status())


@app.get("/api/local-llm/status")
async def local_llm_status():
    """Return the status of the portable local llama-server inference backend."""
    return JSONResponse(local_llm_manager.get_status())


@app.post("/api/local-llm/start")
async def local_llm_start():
    """Ensure the local llama-server inference backend is running."""
    status = await run_in_threadpool(local_llm_manager.ensure_running)
    return JSONResponse(status)


@app.get("/api/volktra/bridge/status")
async def volktra_bridge_status():
    """Return combined Volktra, Kit Mythos, OpenCode and local inference status."""
    return JSONResponse(await run_in_threadpool(volktra_bridge.status))


@app.get("/api/volktra/bridge/library")
async def volktra_bridge_library():
    """Return the Kit Mythos catalogs exposed by the embedded VolktraEditor."""
    try:
        return JSONResponse(await run_in_threadpool(volktra_bridge.get_library))
    except VolktraBridgeError as exc:
        return JSONResponse({"erro": str(exc)}, status_code=503)


@app.post("/api/volktra/bridge/ai")
async def volktra_bridge_ai(request: Request):
    """Ask a free OpenCode model or the local LLM for editing help."""
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"erro": "JSON inválido."}, status_code=400)
    try:
        return JSONResponse(await run_in_threadpool(
            volktra_bridge.ask_editor_ai,
            data.get("prompt", ""),
            data.get("modelo", ""),
            data.get("origem", "opencode"),
        ))
    except VolktraBridgeError as exc:
        return JSONResponse({"erro": str(exc)}, status_code=502)


@app.post("/api/volktra/bridge/video")
async def volktra_bridge_video(request: Request):
    """Create a VolktraEditor video project from a natural-language prompt."""
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"erro": "JSON inválido."}, status_code=400)
    try:
        return JSONResponse(await run_in_threadpool(
            volktra_bridge.create_video_from_prompt,
            data.get("prompt", ""),
            data.get("titulo", ""),
        ))
    except VolktraBridgeError as exc:
        return JSONResponse({"erro": str(exc)}, status_code=502)


@app.get("/motos", response_class=HTMLResponse)
async def moto_oficina(request: Request):
    return templates.TemplateResponse(request, "moto_oficina.html")


@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return HTMLResponse("""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MYTHOS AI - Login</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter',Arial,sans-serif;background:#0a0a0f;color:#fff;display:flex;justify-content:center;align-items:center;min-height:100vh}
.login-box{background:#1a1a2e;padding:40px;border-radius:12px;width:380px;text-align:center;box-shadow:0 8px 32px rgba(0,0,0,0.4)}
h1{font-size:24px;margin-bottom:8px;color:#7c3aed}
p{color:#888;margin-bottom:24px;font-size:14px}
input{width:100%;padding:12px;background:#16213e;border:1px solid #333;border-radius:8px;color:#fff;font-size:16px;margin-bottom:16px}
input:focus{outline:none;border-color:#7c3aed}
button{width:100%;padding:12px;background:#7c3aed;border:none;border-radius:8px;color:#fff;font-size:16px;cursor:pointer;font-weight:600}
button:hover{background:#6d28d9}
.error{color:#ef4444;font-size:13px;margin-top:8px;display:none}
.success{color:#4ade80;font-size:13px;margin-top:8px;display:none}
.form-group{text-align:left;margin-bottom:12px}
.form-group label{font-size:12px;color:#9898cc;margin-bottom:4px;display:block}
.tab-bar{display:flex;gap:0;margin-bottom:24px;border-radius:8px;overflow:hidden;border:1px solid #333}
.tab{flex:1;padding:10px;cursor:pointer;font-size:14px;font-weight:600;background:#16213e;color:#888;transition:all 0.2s}
.tab.active{background:#7c3aed;color:#fff}
.tab:hover:not(.active){background:#1e1e3a}
#registerForm{display:none}
.hint{font-size:11px;color:#666;margin-top:16px}
</style></head><body>
<div class="login-box">
<h1>\U0001f510 MYTHOS AI</h1>
<p>Acesse o sistema multi-agente</p>

<div class="tab-bar">
<div class="tab active" onclick="showTab('login')">Entrar</div>
<div class="tab" onclick="showTab('register')">Cadastrar</div>
</div>

<div id="loginForm">
<div class="form-group"><label>Email</label><input type="email" id="loginEmail" placeholder="admin@mythos.ai"></div>
<div class="form-group"><label>Senha</label><input type="password" id="loginPassword" placeholder="Sua senha" onkeydown="if(event.key==='Enter')login()"></div>
<button onclick="login()">Entrar</button>
<div class="error" id="loginError"></div>
</div>

<div id="registerForm">
<div class="form-group"><label>Nome</label><input type="text" id="regName" placeholder="Seu nome"></div>
<div class="form-group"><label>Email</label><input type="email" id="regEmail" placeholder="seu@email.com"></div>
<div class="form-group"><label>Senha</label><input type="password" id="regPassword" placeholder="Crie uma senha"></div>
<button onclick="register()">Criar Conta</button>
<div class="error" id="regError"></div>
<div class="success" id="regSuccess"></div>
</div>
</div>
<script>
function showTab(tab){
document.querySelectorAll('.tab').forEach((t,i)=>{t.classList.toggle('active',i===(tab==='login'?0:1))});
document.getElementById('loginForm').style.display=tab==='login'?'block':'none';
document.getElementById('registerForm').style.display=tab==='register'?'block':'none';
}
async function login(){
const email=document.getElementById('loginEmail').value.trim();
const password=document.getElementById('loginPassword').value;
const errEl=document.getElementById('loginError');
errEl.style.display='none';
if(!email||!password){errEl.textContent='Preencha email e senha';errEl.style.display='block';return}
const r=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,password})});
const d=await r.json();
if(d.success||d.token){window.location.href='/'}else{errEl.textContent=d.error||d.detail||'Credenciais invalidas';errEl.style.display='block'}
}
async function register(){
const name=document.getElementById('regName').value;
const email=document.getElementById('regEmail').value;
const password=document.getElementById('regPassword').value;
const errEl=document.getElementById('regError');
const okEl=document.getElementById('regSuccess');
errEl.style.display='none';okEl.style.display='none';
if(!name||!email||!password){errEl.textContent='Preencha todos os campos';errEl.style.display='block';return}
const r=await fetch('/api/auth/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,email,password})});
const d=await r.json();
if(d.token){okEl.textContent='Conta criada! Fazendo login...';okEl.style.display='block';setTimeout(()=>window.location.href='/',1000)}
else{errEl.textContent=d.detail||'Erro ao cadastrar';errEl.style.display='block'}
}
</script></body></html>""")


# ═══ Auth Routes ═════════════════════════════════════════════

@app.post("/api/auth/login")
async def api_auth_login(request: Request):
    data = await request.json()
    email = data.get("email", "").strip()
    password = data.get("password", "")
    if not email or not password:
        return JSONResponse({"success": False, "error": "Email e senha obrigatorios"}, status_code=400)
    from core.auth_v2 import auth_manager as auth_v2
    token = auth_v2.authenticate(email, password)
    if token:
        import base64
        response = JSONResponse({"success": True, "token": token})
        cookie_val = base64.b64encode(json.dumps({"auth_token": token}).encode()).decode()
        response.set_cookie("session", cookie_val, max_age=86400)
        return response
    return JSONResponse({"success": False, "error": "Email ou senha incorretos"}, status_code=401)


@app.post("/api/auth/logout")
async def api_auth_logout(request: Request):
    token = ""
    session_cookie = request.cookies.get("session", "")
    if session_cookie:
        try:
            import base64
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


# ═══ Socket.IO Events ═══════════════════════════════════════

@sio.event
async def connect(sid, environ, auth):
    """Handle new Socket.IO connection."""
    if not auth_manager.get_stats()["enabled"]:
        conn_manager.connect(sid, environ)
        await _send_initial_data(sid)
        return True

    token = (auth or {}).get("token", "")
    # Fallback: ler token do cookie de sessao
    if not token and environ:
        try:
            cookies_str = environ.get('HTTP_COOKIE', '')
            if cookies_str:
                import http.cookies
                cookie_jar = http.cookies.SimpleCookie(cookies_str)
                session_cookie = cookie_jar.get('session', '').value if 'session' in cookie_jar else ''
                if session_cookie:
                    import base64, json as _json
                    try:
                        decoded = base64.b64decode(session_cookie).decode()
                    except Exception:
                        decoded = session_cookie
                    session_data = _json.loads(decoded)
                    token = session_data.get("auth_token", "")
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    if not auth_manager.verify(token):
        from core.auth_v2 import auth_manager as auth_v2
        if not auth_v2.validate_token(token):
            await sio.emit("auth_required", {"message": "Autenticacao necessaria"}, room=sid)
            return False

    conn_manager.connect(sid, environ)
    await _send_initial_data(sid)
    return True


@sio.event
async def disconnect(sid):
    conn_manager.disconnect(sid)


async def _send_initial_data(sid):
    """Send initial status data to a newly connected client."""
    try:
        status = agent.get_status()
        await sio.emit("system_info", status, room=sid)
    except Exception:
        await sio.emit("system_info", {"model_loaded": False}, room=sid)
    try:
        await sio.emit("online_status", {"online": online.update_status()}, room=sid)
    except Exception:
        await sio.emit("online_status", {"online": False}, room=sid)
    try:
        await sio.emit("profile_update", profile.get_profile_summary(), room=sid)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    try:
        await sio.emit("sessions", session_manager.list(), room=sid)
        current_sid = session_manager.current
        if current_sid:
            _load_session(agent, current_sid)
            messages = agent.conversation.messages
            msg_list = [{"id": f"{current_sid}_{i}", "role": m.role, "content": m.content, "timestamp": 0} for i, m in enumerate(messages) if m.role in ('user', 'assistant')] if messages else []
            await sio.emit("session_loaded",
                {"session_id": current_sid, "messages": msg_list},
                room=sid)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    # Send agents list from agent_bus
    try:
        from core.message_bus import agent_bus
        agents_list = []
        agent_icons = {
            "Orquestrador": "🧠", "Codificador": "💻", "Criador": "🎨",
            "Clonador": "📋", "Aprendiz": "📚", "Web Scraper": "🌐",
            "Planejador": "📐", "Analisador": "🔍", "Evolver": "🧬",
            "Midia": "🎬", "Project Manager": "📊", "Adversarial": "🛡️",
        }
        for name, inst in agent_bus.agents.items():
            try:
                st = inst.get_status() if hasattr(inst, 'get_status') else {}
                agents_list.append({
                    "name": name,
                    "role": st.get("role", name),
                    "icon": agent_icons.get(name, "🤖"),
                    "status": "busy" if st.get("is_busy") else "idle",
                    "tasks_completed": st.get("successful_tasks", 0),
                    "confidence": int(st.get("confidence", "50%").replace("%", "")) if isinstance(st.get("confidence"), str) else st.get("confidence", 50),
                })
            except Exception:
                agents_list.append({
                    "name": name, "role": name, "icon": "🤖",
                    "status": "idle", "tasks_completed": 0, "confidence": 50,
                })
        if len(agents_list) < 3:
            agents_list = [
                {"name": "Orquestrador", "role": "orchestrator", "icon": "🧠", "status": "idle", "tasks_completed": 0, "confidence": 90},
                {"name": "Codificador", "role": "developer", "icon": "💻", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Criador", "role": "creator", "icon": "🎨", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Clonador", "role": "cloner", "icon": "📋", "status": "idle", "tasks_completed": 0, "confidence": 75},
                {"name": "Aprendiz", "role": "learner", "icon": "📚", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Web Scraper", "role": "researcher", "icon": "🌐", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Planejador", "role": "planner", "icon": "📐", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Analisador", "role": "analyzer", "icon": "🔍", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Evolver", "role": "evolver", "icon": "🧬", "status": "idle", "tasks_completed": 0, "confidence": 75},
                {"name": "Midia", "role": "media", "icon": "🎬", "status": "idle", "tasks_completed": 0, "confidence": 70},
                {"name": "Project Manager", "role": "manager", "icon": "📊", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Adversarial", "role": "security", "icon": "🛡️", "status": "idle", "tasks_completed": 0, "confidence": 90},
            ]
        await sio.emit("agents", agents_list, room=sid)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    # Send system info
    try:
        import psutil
        sys_info = {
            "cpu_percent": psutil.cpu_percent(interval=0),
            "ram_percent": psutil.virtual_memory().percent,
            "ram_used": round(psutil.virtual_memory().used / (1024**3), 2),
            "ram_total": round(psutil.virtual_memory().total / (1024**3), 2),
            "uptime": round(time.time() - admin_panel.start_time, 0),
            "platform": __import__("platform").system(),
            "python_version": __import__("sys").version.split()[0],
            "agent_count": 5,
            "model_count": 12,
        }
        await sio.emit("system_info", sys_info, room=sid)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)


@sio.event
async def get_agents(sid, data=None):
    """Send agents list to client."""
    try:
        from core.message_bus import agent_bus
        agents_list = []
        agent_icons = {
            "Orquestrador": "🧠", "Codificador": "💻", "Criador": "🎨",
            "Clonador": "📋", "Aprendiz": "📚", "Web Scraper": "🌐",
            "Planejador": "📐", "Analisador": "🔍", "Evolver": "🧬",
            "Midia": "🎬", "Project Manager": "📊", "Adversarial": "🛡️",
        }
        for name, inst in agent_bus.agents.items():
            try:
                st = inst.get_status() if hasattr(inst, 'get_status') else {}
                agents_list.append({
                    "name": name,
                    "role": st.get("role", name),
                    "icon": agent_icons.get(name, "🤖"),
                    "status": "busy" if st.get("is_busy") else "idle",
                    "tasks_completed": st.get("successful_tasks", 0),
                    "confidence": int(st.get("confidence", "50%").replace("%", "")) if isinstance(st.get("confidence"), str) else st.get("confidence", 50),
                })
            except Exception:
                agents_list.append({
                    "name": name, "role": name, "icon": "🤖",
                    "status": "idle", "tasks_completed": 0, "confidence": 50,
                })
        if len(agents_list) < 3:
            agents_list = [
                {"name": "Orquestrador", "role": "orchestrator", "icon": "🧠", "status": "idle", "tasks_completed": 0, "confidence": 90},
                {"name": "Codificador", "role": "developer", "icon": "💻", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Criador", "role": "creator", "icon": "🎨", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Clonador", "role": "cloner", "icon": "📋", "status": "idle", "tasks_completed": 0, "confidence": 75},
                {"name": "Aprendiz", "role": "learner", "icon": "📚", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Web Scraper", "role": "researcher", "icon": "🌐", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Planejador", "role": "planner", "icon": "📐", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Analisador", "role": "analyzer", "icon": "🔍", "status": "idle", "tasks_completed": 0, "confidence": 80},
                {"name": "Evolver", "role": "evolver", "icon": "🧬", "status": "idle", "tasks_completed": 0, "confidence": 75},
                {"name": "Midia", "role": "media", "icon": "🎬", "status": "idle", "tasks_completed": 0, "confidence": 70},
                {"name": "Project Manager", "role": "manager", "icon": "📊", "status": "idle", "tasks_completed": 0, "confidence": 85},
                {"name": "Adversarial", "role": "security", "icon": "🛡️", "status": "idle", "tasks_completed": 0, "confidence": 90},
            ]
        await sio.emit("agents", agents_list, room=sid)
    except Exception as e:
        logger.warning("get_agents error: %s", e)
        await sio.emit("agents", [], room=sid)


@sio.event
async def message(sid, data):
    """Handle incoming chat message via Socket.IO."""
    user_msg = (data or {}).get("content", (data or {}).get("message", "")).strip()
    attachments = (data or {}).get("attachments", [])

    # Rate limit check
    client_ip = "socketio"
    if not rate_limiter.check(client_ip, "chat"):
        await sio.emit("error", {"message": "\u23f3 Muitas requisi\u00e7\u00f5es. Aguarde.", "timestamp": time.time()}, room=sid)
        return

    # Build enriched message with file contents
    enriched = user_msg
    for path in attachments:
        if os.path.exists(path):
            try:
                ext = os.path.splitext(path)[1].lower()
                fname = os.path.basename(path)
                if ext in ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp'):
                    enriched = f"[Imagem anexada: {fname} \u2014 {os.path.getsize(path)/1024:.1f}KB]\n\n" + enriched
                elif ext in ('.zip', '.tar', '.gz', '.rar'):
                    import zipfile
                    try:
                        with zipfile.ZipFile(path) as z:
                            names = '\n'.join(z.namelist()[:30])
                            enriched = f"[Arquivo anexado: {fname} \u2014 {len(z.namelist())} arquivos]\n{names}\n\n" + enriched
                    except Exception:
                        enriched = f"[Arquivo anexado: {fname} \u2014 {os.path.getsize(path)/1024:.1f}KB]\n\n" + enriched
                else:
                    with open(path, 'r', encoding='utf-8', errors='replace') as f:
                        content = f.read(30000)
                    enriched = f"[Conte\u00fado de {fname}]:\n{content[:5000]}\n\n" + enriched
            except Exception:
                enriched = f"[Arquivo anexado: {os.path.basename(path)}]\n\n" + enriched

    user_msg = enriched
    if not user_msg.strip():
        return

    await sio.emit("user_message", {"content": (data or {}).get("message", ""), "timestamp": time.time()}, room=sid)

    # Run processing in thread pool (blocking agent code)
    def process():
        start_time = time.time()
        try:
            agent.on_thinking = lambda txt: asyncio.run_coroutine_threadsafe(
                sio.emit("thinking", {"text": txt}, room=sid), _loop)
            agent.on_thinking_content = lambda txt: asyncio.run_coroutine_threadsafe(
                sio.emit("thinking_content", {"text": txt, "timestamp": time.time()}, room=sid) or
                sio.emit("extended_thinking", {"text": txt, "timestamp": time.time()}, room=sid), _loop)
            agent.on_tool_call = lambda name, params: asyncio.run_coroutine_threadsafe(
                sio.emit("tool_call", {"name": name, "params": params, "timestamp": time.time()}, room=sid), _loop)
            agent.on_tool_result = lambda name, result: asyncio.run_coroutine_threadsafe(
                sio.emit("tool_result", {"name": name, "result": result[:3000], "timestamp": time.time()}, room=sid), _loop)
            agent.on_status = lambda txt: asyncio.run_coroutine_threadsafe(
                sio.emit("status_update", {"text": txt}, room=sid), _loop)
            agent.on_response = lambda resp: None
            agent.on_token = lambda token: asyncio.run_coroutine_threadsafe(
                sio.emit("token", {"token": token, "timestamp": time.time()}, room=sid), _loop)
            agent.on_agent_stream = lambda data: asyncio.run_coroutine_threadsafe(
                sio.emit("agent_stream", data, room=sid), _loop)
            agent.on_human_checkpoint = lambda data: asyncio.run_coroutine_threadsafe(
                sio.emit("human_checkpoint", data, room=sid), _loop)

            response = agent.process_message(user_msg)
            elapsed = round(time.time() - start_time, 2)
            webhooks.trigger("message.sent", {"content": (data or {}).get("message", "")[:200], "response": response[:200]})

            import uuid as _uuid
            msg_id = str(_uuid.uuid4())[:8]
            asyncio.run_coroutine_threadsafe(
                sio.emit("message", {"id": msg_id, "role": "assistant", "content": response, "timestamp": time.time(), "elapsed": elapsed}, room=sid),
                _loop)
            asyncio.run_coroutine_threadsafe(sio.emit("thinking_end", {}, room=sid), _loop)

            # ─── Post-processing in background ────────────────────
            def _post_process():
                try:
                    from core.emotional_intelligence import sentiment_analyzer
                    from core.personality import personality as ai_personality
                    from core.reflection_loop import reflection_loop
                    sentiment = sentiment_analyzer.analyze(user_msg)
                    success = bool(response and "\u274c" not in response)
                    task_type = "general"
                    if any(w in user_msg for w in ["c\u00f3digo", "code", "python", "programar", "bug", "debug"]):
                        task_type = "technical"
                    elif any(w in user_msg for w in ["desenho", "arte", "figura", "criativo"]):
                        task_type = "creative"
                    elif any(w in user_msg for w in ["conversar", "como voc\u00ea est\u00e1", "tudo bem"]):
                        task_type = "social"
                    ai_personality.record_interaction(task_type, success, sentiment.primary_emotion)
                    asyncio.run_coroutine_threadsafe(
                        sio.emit("personality_update", ai_personality.get_status()), _loop)
                    is_error = bool("\u274c" in response)
                    if not success or is_error:
                        reflection_loop.record(user_msg, response, success=False, error=response[:200] if is_error else None)
                    else:
                        reflection_loop.record(user_msg, response, success=True)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    knowledge_graph.extract_from_text(user_msg + " " + response, agent.llm.chat if agent.llm.loaded else None)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    asyncio.run_coroutine_threadsafe(sio.emit("learning_update", learning.get_stats_summary()), _loop)
                    asyncio.run_coroutine_threadsafe(sio.emit("online_status", {"online": online.is_online}), _loop)
                    sid_state = session_manager.current
                    if sid_state:
                        session_manager.touch(sid_state)
                        _save_current_session(agent)
                        asyncio.run_coroutine_threadsafe(sio.emit("sessions", session_manager.list()), _loop)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

            _chat_executor.submit(_post_process)
        except Exception as e:
            asyncio.run_coroutine_threadsafe(
                sio.emit("error", {"message": str(e), "timestamp": time.time()}, room=sid), _loop)

    enqueue_request(process, lambda r: None)


@sio.event
async def clear_chat(sid, data=None):
    agent.clear_conversation()
    await sio.emit("chat_cleared", room=sid)


@sio.event
async def get_system_info(sid, data=None):
    try:
        import psutil
        sys_info = {
            "cpu_percent": psutil.cpu_percent(interval=0),
            "ram_percent": psutil.virtual_memory().percent,
            "ram_used": round(psutil.virtual_memory().used / (1024**3), 2),
            "ram_total": round(psutil.virtual_memory().total / (1024**3), 2),
            "uptime": round(time.time() - admin_panel.start_time, 0),
            "platform": __import__("platform").system(),
            "python_version": __import__("sys").version.split()[0],
            "agent_count": 12,
            "model_count": len(model_manager.models) if hasattr(model_manager, 'models') else 0,
        }
    except Exception:
        sys_info = {"cpu_percent": 0, "ram_percent": 0, "ram_used": 0, "ram_total": 0, "uptime": 0, "platform": "unknown", "python_version": "unknown", "agent_count": 0, "model_count": 0}
    await sio.emit("system_info", sys_info, room=sid)


@sio.event
async def feedback(sid, data):
    feedback_text = (data or {}).get("feedback", "")
    entry_id = (data or {}).get("entry_id", "")
    if entry_id:
        success = learning.record_feedback(entry_id, feedback_text)
        await sio.emit("feedback_recorded", {"success": success}, room=sid)
        await sio.emit("learning_update", learning.get_stats_summary(), room=sid)


@sio.event
async def update_profile(sid, data):
    if 'name' in data:
        profile.set_user_name(data['name'])
    if 'personality' in data:
        profile.set_ai_personality(data['personality'])
    if 'level' in data:
        profile.update_preferences(coding_level=data['level'])
    await sio.emit("profile_update", profile.get_profile_summary(), room=sid)


@sio.event
async def get_dashboard(sid, data=None):
    dashboard_data = admin_panel.get_dashboard()
    try:
        from core.personality import personality as ai_personality
        dashboard_data["personality"] = ai_personality.get_status()
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    try:
        from core.reflection_loop import reflection_loop
        dashboard_data["reflection"] = reflection_loop.get_stats()
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    await sio.emit("dashboard_update", dashboard_data, room=sid)


# ═══ Session Management ═══════════════════════════════════════

def _save_current_session(ag):
    """Save current conversation to session file."""
    sid = getattr(ag.conversation, 'session_id', None) or session_manager.current
    if not sid:
        return
    conv_dir = os.path.join(config.DATA_DIR, "sessions")
    os.makedirs(conv_dir, exist_ok=True)
    conv_file = os.path.join(conv_dir, f"{sid}.json")
    ag.conversation.save(conv_file)


def _load_session(ag, sid):
    """Load conversation from session file into agent."""
    conv_dir = os.path.join(config.DATA_DIR, "sessions")
    conv_file = os.path.join(conv_dir, f"{sid}.json")
    ag.conversation.clear()
    if os.path.exists(conv_file):
        ag.conversation.load(conv_file)
    ag.conversation.session_id = sid


@sio.event
async def get_sessions(sid, data=None):
    await sio.emit("sessions", session_manager.list(), room=sid)


@sio.event
async def create_session(sid, data=None):
    title = (data or {}).get("title", "Nova conversa")
    new_sid = session_manager.create(title)
    _save_current_session(agent)
    agent.conversation.clear()
    agent.conversation.session_id = new_sid
    session_manager.current = new_sid
    await sio.emit("session_created", {"id": new_sid, "title": title, "message_count": 0}, room=sid)
    await sio.emit("sessions", session_manager.list(), room=sid)


@sio.event
async def load_session(sid, data):
    target_sid = (data or {}).get("session_id", (data or {}).get("id"))
    sess = session_manager.get(target_sid)
    if sess:
        _save_current_session(agent)
        session_manager.current = target_sid
        _load_session(agent, target_sid)
        await sio.emit("session_switched", sess, room=sid)
        await sio.emit("sessions", session_manager.list(), room=sid)
        messages = agent.conversation.messages
        msg_list = [{"id": f"{target_sid}_{i}", "role": m.role, "content": m.content, "timestamp": 0} for i, m in enumerate(messages) if m.role in ('user', 'assistant')] if messages else []
        await sio.emit("session_loaded",
            {"session_id": target_sid, "messages": msg_list},
            room=sid)


@sio.event
async def delete_session(sid, data):
    target_sid = (data or {}).get("session_id", (data or {}).get("id"))
    session_manager.delete(target_sid)
    if session_manager.current == target_sid:
        sessions = session_manager.list()
        if sessions:
            await load_session(sid, {"session_id": sessions[0]["id"]})
        else:
            await create_session(sid, None)
    await sio.emit("sessions", session_manager.list(), room=sid)


@sio.event
async def rename_session(sid, data):
    session_manager.rename(data["id"], data["title"])
    await sio.emit("sessions", session_manager.list(), room=sid)


@sio.event
async def cancel(sid, data=None):
    """Stop the in-flight generation and release the streaming UI."""
    try:
        agent.request_cancel()
    except Exception:
        logger.warning("cancel: request_cancel indisponivel", exc_info=True)
    await sio.emit("thinking_end", {}, room=sid)
    await sio.emit("cancelled", {"session_id": (data or {}).get("session_id", "")}, room=sid)


# ═══ REST API Routes ═════════════════════════════════════════

@app.get("/api/status")
async def api_status():
    return JSONResponse(agent.get_status())


# ── Webhooks ──────────────────────────────────────────────────
@app.get("/api/webhooks")
async def api_webhooks_list():
    return JSONResponse(webhooks.list())


@app.post("/api/webhooks")
async def api_webhooks_create(request: Request):
    data = await request.json()
    wid = webhooks.register(data['url'], data.get('events', ['*']), data.get('secret', ''))
    return JSONResponse({"id": wid, "success": True})


@app.delete("/api/webhooks/{wid}")
async def api_webhooks_delete(wid: str):
    ok = webhooks.unregister(wid)
    return JSONResponse({"success": ok})


@app.get("/api/webhooks/history")
async def api_webhooks_history(limit: int = Query(50)):
    limit = max(1, min(limit, 500))
    return JSONResponse(webhooks.get_history(limit))


@app.post("/api/webhooks/test")
async def api_webhooks_test(request: Request):
    data = await request.json()
    webhooks.trigger(data.get('event', 'test'), {"message": "Test webhook", "data": data.get('data', {})})
    return JSONResponse({"success": True})


# ── Models ────────────────────────────────────────────────────
@app.get("/api/models")
async def api_models():
    return JSONResponse(model_manager.list_available())


@app.get("/api/models/router")
async def api_model_router():
    from llm.model_router import router as mr
    return JSONResponse(mr.get_status())


@app.post("/api/models/download")
async def api_download_model(request: Request):
    data = await request.json()
    model_id = data.get('model_id')
    def bg_download():
        model_manager.download_model(model_id)
    threading.Thread(target=bg_download, daemon=True).start()
    return JSONResponse({'success': True, 'message': f'Download de {model_id} iniciado em segundo plano'})


@app.post("/api/models/load")
async def api_load_model(request: Request):
    try:
        data = await request.json()
        model_id = data.get("model_path") or data.get("model_id", "")
        if not model_id:
            model_path = model_manager.get_default_model()
        else:
            downloaded = model_manager.list_downloaded()
            match = next((d for d in downloaded if d['id'] == model_id), None)
            if match:
                model_path = match['path']
            elif os.path.exists(model_id):
                model_path = model_id
            else:
                return JSONResponse({'success': False, 'message': f'Modelo nao encontrado: {model_id}'})
        if model_path and os.path.exists(model_path):
            try:
                ok = agent.llm.load_model(model_path)
                if ok:
                    agent.llm.loaded = True
                    agent.llm.model_path = model_path
                    return JSONResponse({'success': True, 'model': os.path.basename(model_path)})
                return JSONResponse({'success': False, 'message': 'Falha ao carregar modelo'})
            except Exception as e:
                import traceback
                traceback.print_exc()
                return JSONResponse({'success': False, 'message': f'Erro no load_model: {str(e)}'})
        return JSONResponse({'success': False, 'message': f'Arquivo nao encontrado: {model_path}'})
    except Exception as e:
        return JSONResponse({'success': False, 'message': f'Erro: {str(e)}'})


@app.get("/api/models/default")
async def api_get_default_model():
    return JSONResponse({
        'default': model_manager.get_user_default(),
        'loaded': agent.llm.model_path,
        'loaded_name': os.path.basename(agent.llm.model_path) if agent.llm.model_path else None,
    })


@app.post("/api/models/default")
async def api_set_default_model(request: Request):
    try:
        data = await request.json()
        model_id = data.get('model_id', '')
        if model_id:
            ok = model_manager.set_user_default(model_id)
            return JSONResponse({'success': ok, 'default': model_id if ok else ''})
        return JSONResponse({'success': False, 'message': 'model_id obrigatório'})
    except Exception as e:
        return JSONResponse({'success': False, 'message': str(e)})


# ── Learning ──────────────────────────────────────────────────
@app.get("/api/learning")
async def api_learning():
    return JSONResponse(learning.get_stats_summary())


@app.get("/api/learning/knowledge")
async def api_knowledge():
    entries = learning.get_successful_patterns(limit=20)
    return JSONResponse([{
        'id': e.id, 'category': e.category, 'title': e.title,
        'content': e.content[:300], 'tags': e.tags,
        'confidence': round(e.confidence, 2),
        'success_count': e.success_count, 'fail_count': e.fail_count,
    } for e in entries])


@app.post("/api/learning/feedback")
async def api_feedback(request: Request):
    data = await request.json()
    success = learning.record_feedback(data.get('entry_id', ''), data.get('feedback', ''))
    return JSONResponse({'success': success})


# ── Online/Offline ───────────────────────────────────────────
@app.get("/api/online/status")
async def api_online_status():
    is_online = online.update_status()
    return JSONResponse({'online': is_online, 'cache': online.get_cache_stats()})


@app.post("/api/online/search")
async def api_online_search(request: Request):
    try:
        data = await request.json()
        return JSONResponse(online.web_search(data.get('query', '')))
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})


@app.post("/api/online/fetch")
async def api_online_fetch(request: Request):
    data = await request.json()
    return JSONResponse(online.fetch_url(data.get('url', '')))


@app.post("/api/online/wiki")
async def api_online_wiki(request: Request):
    data = await request.json()
    return JSONResponse(online.fetch_wikipedia(data.get('topic', '')))


@app.post("/api/online/prefetch")
async def api_online_prefetch(request: Request):
    data = await request.json()
    return JSONResponse(online.batch_prefetch(data.get('topics', [])))


# ── Cache ─────────────────────────────────────────────────────
@app.get("/api/cache/stats")
async def api_cache_stats():
    return JSONResponse(cache.get_full_stats())


@app.get("/api/cache/history")
async def api_cache_history(limit: int = Query(20)):
    return JSONResponse({'commands': cache.get_command_history(limit)})


@app.get("/api/cache/index/files")
async def api_cache_index_files(q: str = Query("")):
    return JSONResponse({'results': cache.search_files_index(q) if q else cache.get_file_index()})


@app.get("/api/cache/index/code")
async def api_cache_index_code(q: str = Query("")):
    return JSONResponse({'results': cache.search_code_index(q) if q else cache.index_code_files()})


# ── Profile ───────────────────────────────────────────────────
@app.get("/api/profile")
async def api_profile():
    return JSONResponse(profile.get_profile_summary())


@app.post("/api/profile/update")
async def api_profile_update(request: Request):
    data = await request.json()
    if 'name' in data:
        profile.set_user_name(data['name'])
    if 'nickname' in data:
        profile.set_user_nickname(data['nickname'])
    if 'personality' in data:
        profile.set_ai_personality(data['personality'])
    if 'level' in data:
        profile.update_preferences(coding_level=data['level'])
    if 'topics' in data:
        for t in data['topics']:
            profile.add_preferred_topic(t)
    if 'frameworks' in data:
        for f in data['frameworks']:
            profile.add_favorite_framework(f)
    return JSONResponse(profile.get_profile_summary())


@app.post("/api/profile/notes")
async def api_profile_notes(request: Request):
    data = await request.json()
    profile.add_custom_note(data.get('key', ''), data.get('value', ''))
    return JSONResponse({'success': True})


# ── Tools & System ────────────────────────────────────────────
@app.get("/api/tools")
async def api_tools():
    from tools.tools import TOOLS
    return JSONResponse([
        {'name': t['name'], 'description': t['description'], 'params': t['params']}
        for t in TOOLS.values()
    ])


@app.get("/api/system_info")
async def api_system_info():
    from tools.tools import get_system_info
    return JSONResponse(get_system_info())


# ── Agents ────────────────────────────────────────────────────
@app.get("/api/agents/status")
async def api_agent_status():
    try:
        return JSONResponse(agent.orchestrator.get_system_status())
    except Exception as e:
        return JSONResponse({"error": str(e)})


# ── Admin Panel ───────────────────────────────────────────────
@app.get("/api/admin/dashboard")
async def api_admin_dashboard():
    return JSONResponse(admin_panel.get_dashboard())


@app.get("/api/admin/health")
async def api_admin_health():
    checks = admin_panel.run_all_checks()
    return JSONResponse({
        "overall_status": admin_panel.get_overall_status(),
        "checks": {name: {"status": hc.status, "message": hc.message} for name, hc in checks.items()}
    })


@app.get("/api/admin/metrics")
async def api_admin_metrics(hours: int = Query(24)):
    return JSONResponse(admin_panel.get_metrics_summary(hours))


@app.post("/api/admin/clear-cache")
async def api_admin_clear_cache():
    return JSONResponse(admin_panel.clear_cache())


# ── Logging ───────────────────────────────────────────────────
@app.get("/api/logs/recent")
async def api_logs_recent(limit: int = Query(50), component: str = None, level: str = None):
    return JSONResponse(log_manager.get_recent(limit, component, level))


@app.get("/api/logs/search")
async def api_logs_search(q: str = Query("")):
    return JSONResponse(log_manager.search(q))


@app.get("/api/logs/stats")
async def api_logs_stats():
    return JSONResponse(log_manager.get_stats())


@app.get("/api/logs/export")
async def api_logs_export(format: str = Query("json"), limit: int = Query(100)):
    content = log_manager.export_logs(format, limit)
    media_type = 'application/json' if format == 'json' else 'text/plain'
    return StreamingResponse(iter([content]), media_type=media_type)


# ── Backup ────────────────────────────────────────────────────
@app.get("/api/backups")
async def api_backups_list():
    return JSONResponse(backup_manager.list_backups())


@app.post("/api/backups/create")
async def api_backup_create(request: Request):
    data = await request.json()
    snapshot = backup_manager.create_backup(
        name=data.get('name', ''), backup_type=data.get('type', 'manual'),
        description=data.get('description', ''),
    )
    if snapshot:
        return JSONResponse({"success": True, "snapshot": snapshot.to_dict()})
    return JSONResponse({"success": False, "message": "Falha ao criar backup"}, status_code=500)


@app.post("/api/backups/restore")
async def api_backup_restore(request: Request):
    data = await request.json()
    success, message = backup_manager.restore_backup(data.get('snapshot_id', ''))
    return JSONResponse({"success": success, "message": message})


@app.post("/api/backups/rollback")
async def api_backup_rollback():
    success, message = backup_manager.rollback_last()
    return JSONResponse({"success": success, "message": message})


@app.post("/api/backups/delete")
async def api_backup_delete(request: Request):
    data = await request.json()
    success, message = backup_manager.delete_backup(data.get('snapshot_id', ''))
    return JSONResponse({"success": success, "message": message})


@app.get("/api/backups/stats")
async def api_backup_stats():
    return JSONResponse(backup_manager.get_stats())


# ── Database ──────────────────────────────────────────────────
@app.get("/api/database/stats")
async def api_db_stats():
    return JSONResponse(db.get_stats())


@app.get("/api/database/conversations")
async def api_db_conversations(limit: int = Query(20)):
    return JSONResponse(db.get_conversations(limit))


@app.get("/api/database/knowledge")
async def api_db_knowledge(q: str = Query(""), category: str = None):
    if q:
        return JSONResponse(db.search_knowledge(q, category))
    return JSONResponse(db.get_knowledge_stats())


@app.get("/api/database/actions")
async def api_db_actions(limit: int = Query(50)):
    return JSONResponse(db.get_recent_actions(limit))


@app.get("/api/database/audit")
async def api_db_audit(limit: int = Query(100)):
    return JSONResponse(db.get_audit_log(limit))


@app.get("/api/database/settings")
async def api_db_settings_get():
    return JSONResponse(db.get_all_settings())


@app.post("/api/database/settings")
async def api_db_settings_set(request: Request):
    data = await request.json()
    for key, value in data.items():
        db.set_setting(key, value)
    return JSONResponse({"success": True})


# ── Security ──────────────────────────────────────────────────
@app.get("/api/security/stats")
async def api_security_stats():
    return JSONResponse(security.get_stats())


@app.get("/api/security/events")
async def api_security_events(limit: int = Query(50)):
    return JSONResponse(security.get_recent_events(limit))


@app.post("/api/security/validate-code")
async def api_security_validate_code(request: Request):
    data = await request.json()
    code = data.get('code', '')
    valid, reason = security.validate_code(code)
    return JSONResponse({"valid": valid, "reason": reason})


@app.post("/api/security/validate-path")
async def api_security_validate_path(request: Request):
    data = await request.json()
    path_val = data.get('path', '')
    valid, reason = security.validate_path(path_val)
    return JSONResponse({"valid": valid, "reason": reason})


@app.post("/api/security/generate-key")
async def api_security_generate_key(request: Request):
    data = await request.json()
    api_key = security.generate_api_key(
        name=data.get('name', 'default'),
        permissions=data.get('permissions', ['read']),
    )
    return JSONResponse({"success": True, "api_key": api_key})


@app.get("/api/security/anomalies")
async def api_security_anomalies():
    return JSONResponse(security.detect_anomalies())


# ── RAG Pipeline ──────────────────────────────────────────────
@app.post("/api/rag/search")
async def api_rag_search(request: Request):
    data = await request.json()
    query = data.get('query', '')
    max_tokens = data.get('max_tokens', 4000)
    sources = data.get('sources', None)
    response = rag_pipeline.retrieve(query, max_tokens, sources=sources)
    return JSONResponse(response.to_dict())


@app.get("/api/rag/stats")
async def api_rag_stats():
    return JSONResponse(rag_pipeline.get_stats())


# ── Updater ───────────────────────────────────────────────────
@app.get("/api/updater/versions")
async def api_updater_versions():
    return JSONResponse(updater.get_current_versions())


@app.get("/api/updater/check")
async def api_updater_check():
    updates = updater.check_for_updates()
    return JSONResponse([u.to_dict() for u in updates])


@app.post("/api/updater/update")
async def api_updater_update(request: Request):
    data = await request.json()
    component = data.get('component', 'all')
    if component == 'all':
        results = updater.update_all()
        return JSONResponse({k: v.to_dict() for k, v in results.items()})
    elif component == 'software':
        return JSONResponse(updater.update_software().to_dict())
    elif component == 'plugins':
        return JSONResponse(updater.update_plugins().to_dict())
    elif component == 'models':
        return JSONResponse(updater.update_models_index().to_dict())
    return JSONResponse({"success": False, "message": f"Componente desconhecido: {component}"})


@app.post("/api/updater/rollback")
async def api_updater_rollback(request: Request):
    data = await request.json()
    return JSONResponse(updater.rollback_component(data.get('component', 'software')).to_dict())


@app.get("/api/updater/history")
async def api_updater_history():
    return JSONResponse(updater.get_update_history())


@app.get("/api/updater/stats")
async def api_updater_stats():
    return JSONResponse(updater.get_stats())


# ── Knowledge Graph ───────────────────────────────────────────
@app.get("/api/knowledge-graph")
async def api_knowledge_graph(entity: str = None, relation: str = None):
    return JSONResponse(knowledge_graph.query(entity, relation))


@app.get("/api/knowledge-graph/stats")
async def api_knowledge_graph_stats():
    return JSONResponse(knowledge_graph.get_stats())


@app.post("/api/knowledge-graph/extract")
async def api_knowledge_graph_extract(request: Request):
    data = await request.json()
    text = data.get('text', '')
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)
    knowledge_graph.extract_from_text(text, agent.llm.chat if agent.llm.loaded else None)
    return JSONResponse({"success": True})


# ── File Upload ───────────────────────────────────────────────
@app.post("/api/files/upload")
async def api_file_upload(file: UploadFile = File(...)):
    if not file.filename:
        return JSONResponse({'success': False, 'error': 'Nenhum arquivo selecionado'}, status_code=400)
    from starlette.concurrency import run_in_threadpool
    filename = f"{int(time.time())}_{file.filename}"
    filename = filename.replace(" ", "_").replace("/", "_")
    filepath = os.path.join(UPLOAD_ANY_DIR, filename)
    content = await file.read()
    with open(filepath, 'wb') as f:
        f.write(content)
    try:
        analysis = await run_in_threadpool(file_pipeline.process, filepath)
    except Exception as e:
        analysis = {"filename": filename, "error": str(e)}
    try:
        await sio.emit('file_uploaded', analysis)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    return JSONResponse({
        'success': True, 'filename': filename, 'path': filepath,
        'size': os.path.getsize(filepath), 'analysis': analysis
    })


@app.get("/api/files/list")
async def api_file_list():
    files = []
    if os.path.exists(UPLOAD_ANY_DIR):
        for f in os.listdir(UPLOAD_ANY_DIR):
            fp = os.path.join(UPLOAD_ANY_DIR, f)
            files.append({'name': f, 'size': os.path.getsize(fp), 'modified': os.path.getmtime(fp)})
    return JSONResponse({'files': files})


# ── Vision ────────────────────────────────────────────────────
@app.post("/api/vision/analyze")
async def api_vision_analyze(file: UploadFile = File(...), prompt: str = Form("Descreva esta imagem em detalhes.")):
    if not file.filename:
        return JSONResponse({'error': 'No image provided'}, status_code=400)
    from starlette.concurrency import run_in_threadpool
    filename = f"vision_{int(time.time())}_{file.filename}"
    filepath = os.path.join(PHOTO_UPLOAD_DIR, filename)
    content = await file.read()
    with open(filepath, 'wb') as f:
        f.write(content)
    try:
        import base64
        with open(filepath, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode('utf-8')
        ext = os.path.splitext(filename)[1].lower()
        mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.webp': 'image/webp', '.gif': 'image/gif'}.get(ext, 'image/png')
        vision_msg = [
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}}
            ]}
        ]
        from llm.llm_router import llm_router
        best = llm_router.get_best_backend("vision")
        if best and best != "local":
            result = await run_in_threadpool(llm_router.chat, vision_msg, best, "vision")
            return JSONResponse({'success': True, 'analysis': result, 'filename': filename})
        return JSONResponse({'success': False, 'error': 'Nenhum backend vision disponivel.'})
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)})
    finally:
        try:
            os.remove(filepath)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)


@app.post("/api/vision/chat")
async def api_vision_chat(request: Request):
    data = await request.json()
    message = data.get('message', '')
    image_path = data.get('image_path', '')
    if not message and not image_path:
        return JSONResponse({'error': 'No message or image provided'}, status_code=400)
    enriched = message
    if image_path and os.path.exists(image_path):
        enriched = f"[Imagem anexada: {os.path.basename(image_path)}]\n\n{message}"
    from starlette.concurrency import run_in_threadpool
    response = await run_in_threadpool(agent.process_message, enriched)
    return JSONResponse({'success': True, 'response': response})


@app.post("/api/files/process/{filename}")
async def api_file_process(filename: str, request: Request):
    data = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    filepath = os.path.join(config.DATA_DIR, "uploads", filename)
    if not os.path.exists(filepath):
        return JSONResponse({"error": "File not found"}, status_code=404)
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read(50000)
    from starlette.concurrency import run_in_threadpool
    result = await run_in_threadpool(agent.process_message, f"Processe este arquivo {filename}:\n\n{content[:3000]}")
    return JSONResponse({"result": result})


# ── Photo Editing ─────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _result_to_base64(result):
    """Convert PhotoEditResult to base64 string."""
    import base64 as _b64
    if not result.success or not result.output_path or not os.path.exists(result.output_path):
        return ""
    try:
        with open(result.output_path, 'rb') as f:
            ext = os.path.splitext(result.output_path)[1].lower()
            mime = {'png': 'image/png', 'webp': 'image/webp', 'bmp': 'image/bmp'}.get(ext, 'image/jpeg')
            return f"data:{mime};base64," + _b64.b64encode(f.read()).decode()
    except Exception:
        return ""


@app.get("/api/photo/status")
async def api_photo_status():
    try:
        return JSONResponse(photo_editor.get_status())
    except Exception as e:
        return JSONResponse({"online": False, "error": str(e)})


@app.post("/api/photo/upload")
async def api_photo_upload(file: UploadFile = File(...)):
    if not file.filename:
        return JSONResponse({'success': False, 'error': 'Nenhum arquivo enviado'}, status_code=400)
    if not allowed_file(file.filename):
        return JSONResponse({'success': False, 'error': 'Formato nao suportado'}, status_code=400)
    filename = f"{int(time.time())}_{file.filename}"
    filename = filename.replace(" ", "_")
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    content = await file.read()
    with open(filepath, 'wb') as f:
        f.write(content)
    return JSONResponse({'success': True, 'filename': filename, 'path': filepath, 'message': 'Imagem enviada com sucesso'})


@app.post("/api/photo/edit")
async def api_photo_edit(request: Request):
    from starlette.concurrency import run_in_threadpool
    import base64 as _b64
    data = await request.json()
    operation = data.get('operation', '')

    image_path = data.get('image_path', '')

    image_b64 = data.get('image', '')
    if image_b64 and not image_path:
        try:
            header, encoded = image_b64.split(',', 1)
            img_data = _b64.b64decode(encoded)
            tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_edit_{int(time.time())}.jpg")
            with open(tmp, 'wb') as f:
                f.write(img_data)
            image_path = tmp
        except Exception:
            return JSONResponse({'success': False, 'error': 'Formato de imagem invalido'}, status_code=400)

    if not image_path or not os.path.exists(image_path):
        return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
    abs_path = os.path.abspath(image_path)
    allowed_dirs = [os.path.abspath(UPLOAD_FOLDER), os.path.abspath(photo_editor.ORIGINALS_DIR),
                    os.path.abspath(photo_editor.PHOTOS_DIR)]
    if not any(abs_path.startswith(d) for d in allowed_dirs):
        return JSONResponse({'success': False, 'error': 'Caminho nao permitido'}, status_code=403)
    try:
        if operation in ('remove_watermark', 'remover_marca'):
            result = await run_in_threadpool(photo_editor.remove_watermark, image_path)
        elif operation in ('enhance', 'melhorar_qualidade'):
            result = await run_in_threadpool(photo_editor.enhance_quality, image_path, float(data.get('sharpness', 1.5)), float(data.get('contrast', 1.2)))
        elif operation == 'remove_object':
            result = await run_in_threadpool(photo_editor.remove_object, image_path, data.get('mask_path'))
        elif operation == 'remove_text':
            result = await run_in_threadpool(photo_editor.remove_text, image_path, data.get('regions'))
        elif operation == 'insert_person':
            position = tuple(data.get('position', [None])) if data.get('position') else None
            result = await run_in_threadpool(photo_editor.insert_person, image_path, data.get('person_path', ''), position, float(data.get('scale', 1.0)), data.get('auto_remove_bg', True), data.get('shadow', True))
        elif operation in ('remove_background', 'remover_fundo'):
            result = await run_in_threadpool(photo_editor.remove_background, image_path, data.get('method', 'auto'))
        elif operation == 'detect_nsfw':
            result = await run_in_threadpool(photo_editor.detect_nsfw, image_path)
        elif operation == 'collage':
            img_paths = data.get('image_paths', [image_path])
            result = await run_in_threadpool(photo_editor.criar_colagem, img_paths, data.get('template', '2x2'), (2048, 2048), data.get('spacing', 10), data.get('background_color', '#FFFFFF'), data.get('border_radius', 0), data.get('border_color'), 2)
        elif operation == 'composite':
            result = await run_in_threadpool(photo_editor.foto_colagem, data.get('scene_path', image_path), data.get('person_path', ''), None, float(data.get('scale', 1.0)), True, data.get('color_match', True), int(data.get('edge_feather', 2)), float(data.get('shadow_intensity', 0.7)), False, data.get('reflection', False))
        elif operation == 'replace_background':
            result = await run_in_threadpool(photo_editor.trocar_fundo, image_path, data.get('background_path'), data.get('background_color'))
        elif operation in ('beauty', 'retoque_beleza'):
            result = await run_in_threadpool(photo_editor.retoque_beleza, image_path, float(data.get('skin_smooth', 0.5)), float(data.get('teeth_whiten', 0)), data.get('red_eye', False), data.get('blemish', False))
        elif operation == 'selective_color':
            result = await run_in_threadpool(photo_editor.cor_seletiva, image_path, data.get('target_color', 'red'), int(data.get('threshold', 30)), data.get('keep_only', True))
        elif operation == 'lens_blur':
            result = await run_in_threadpool(photo_editor.desfoque_lente, image_path, int(data.get('blur_strength', 15)), data.get('blur_type', 'gaussian'), None, bool(data.get('vignette', True)))
        elif operation == 'double_exposure':
            result = await run_in_threadpool(photo_editor.dupla_exposicao, image_path, data.get('overlay_path', ''), data.get('blend_mode', 'screen'), float(data.get('opacity', 0.7)))
        elif operation in ('color_grade', 'gradacao_cor'):
            result = await run_in_threadpool(photo_editor.gradacao_cor, image_path, data.get('preset', 'enhanced'), float(data.get('saturation_shift', 0)), float(data.get('temperature_shift', 0)), data.get('shadow_tint'), data.get('highlight_tint'))
        elif operation == 'style_transfer':
            result = await run_in_threadpool(photo_editor.transferencia_estilo, image_path, data.get('style_path', ''), float(data.get('strength', 0.5)), data.get('preserve_color', False))
        elif operation == 'perspective':
            result = await run_in_threadpool(photo_editor.corrigir_perspectiva, image_path, data.get('correction_type', 'auto'))
        elif operation == 'pro_sharpen':
            result = await run_in_threadpool(photo_editor.pro_sharpen, image_path, float(data.get('amount', 1.0)), float(data.get('radius', 1.0)), int(data.get('threshold', 0)))
        elif operation == 'pro_denoise':
            result = await run_in_threadpool(photo_editor.pro_denoise, image_path, float(data.get('strength', 0.7)))
        elif operation == 'auto_enhance':
            result = await run_in_threadpool(photo_editor.auto_enhance_photo, image_path, data.get('style', 'auto'))
        elif operation == 'apply_filter':
            result = await run_in_threadpool(photo_editor.apply_filter, image_path, data.get('preset', 'vintage'))
        elif operation == 'adjust':
            result = await run_in_threadpool(photo_editor.adjust, image_path,
                float(data.get('brightness', 1.0)), float(data.get('contrast', 1.0)),
                float(data.get('saturation', 1.0)), float(data.get('exposure', 0.0)),
                float(data.get('highlights', 0.0)), float(data.get('shadows', 0.0)),
                float(data.get('temperature', 0.0)), float(data.get('tint', 0.0)),
                float(data.get('vibrance', 1.0)), float(data.get('sharpness', 1.0)))
        elif operation in ('crop', 'recortar'):
            x = int(data.get('x', 0))
            y = int(data.get('y', 0))
            w = int(data.get('width', 0))
            h = int(data.get('height', 0))
            result = await run_in_threadpool(photo_editor.crop_image, image_path, x, y, w, h)
        elif operation in ('rotate', 'rotacionar'):
            result = await run_in_threadpool(photo_editor.rotate_image, image_path, float(data.get('angle', 90)))
        elif operation in ('flip', 'inverter'):
            result = await run_in_threadpool(photo_editor.flip_image, image_path, data.get('direction', 'horizontal'))
        elif operation in ('resize', 'redimensionar'):
            result = await run_in_threadpool(photo_editor.resize_image, image_path, int(data.get('width', 0)), int(data.get('height', 0)), data.get('maintain_aspect', True))
        elif operation == 'upscale':
            result = await run_in_threadpool(photo_editor.upscale, image_path, int(data.get('scale', 2)), data.get('face_enhance', False))
        else:
            return JSONResponse({'success': False, 'error': f'Operacao desconhecida: {operation}'}, status_code=400)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.get("/api/photo/download/{filename}")
async def api_photo_download(filename: str):
    safe_name = filename.replace("/", "_").replace("\\", "_")
    for d in [photo_editor.EDITED_DIR, photo_editor.ORIGINALS_DIR, UPLOAD_FOLDER]:
        filepath = os.path.join(d, safe_name)
        if os.path.exists(filepath):
            return FileResponse(filepath, filename=safe_name)
    return JSONResponse({'error': 'Arquivo nao encontrado'}, status_code=404)


@app.get("/api/photo/list")
async def api_photo_list():
    photos = []
    for dirname, dirpath in [('edited', photo_editor.EDITED_DIR), ('originals', photo_editor.ORIGINALS_DIR)]:
        if os.path.exists(dirpath):
            for f in os.listdir(dirpath):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    photos.append({
                        'name': f, 'type': dirname,
                        'path': os.path.join(dirpath, f),
                        'size': os.path.getsize(os.path.join(dirpath, f))
                    })
    return JSONResponse({'photos': photos})


@app.post("/api/photo/remove-background")
async def api_photo_remove_bg(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.remove_background, tmp, 'auto')
        b64 = _result_to_base64(result)
        if not b64:
            return JSONResponse({"error": "Falha ao processar imagem", "success": False, "message": result.message}, status_code=500)
        return JSONResponse({"result_image": b64, "success": result.success, "message": result.message})
    except Exception as e:
        logger.error("Photo remove-background error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/enhance")
async def api_photo_enhance(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.enhance_quality, tmp, 1.5, 1.2)
        b64 = _result_to_base64(result)
        if not b64:
            return JSONResponse({"error": "Falha ao processar imagem", "success": False, "message": result.message}, status_code=500)
        return JSONResponse({"result_image": b64, "success": result.success, "message": result.message})
    except Exception as e:
        logger.error("Photo enhance error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/remove-text")
async def api_photo_remove_text(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.remove_text, tmp, None)
        b64 = _result_to_base64(result)
        if not b64:
            return JSONResponse({"error": "Falha ao processar imagem", "success": False, "message": result.message}, status_code=500)
        return JSONResponse({"result_image": b64, "success": result.success, "message": result.message})
    except Exception as e:
        logger.error("Photo remove-text error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/super-resolution")
async def api_photo_super_res(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.upscale, tmp, 2, False)
        b64 = _result_to_base64(result)
        if not b64:
            return JSONResponse({"error": "Falha ao processar imagem", "success": False, "message": result.message}, status_code=500)
        return JSONResponse({"result_image": b64, "success": result.success, "message": result.message})
    except Exception as e:
        logger.error("Photo super-resolution error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/restore-face")
async def api_photo_restore_face(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.upscale, tmp, 2, True)
        b64 = _result_to_base64(result)
        if not b64:
            return JSONResponse({"error": "Falha ao processar imagem", "success": False, "message": result.message}, status_code=500)
        return JSONResponse({"result_image": b64, "success": result.success, "message": result.message})
    except Exception as e:
        logger.error("Photo restore-face error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/detect-nsfw")
async def api_photo_detect_nsfw(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    content = await file.read()
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        result = await run_in_threadpool(photo_editor.detect_nsfw, tmp)
        d = result.to_dict()
        return JSONResponse({"nsfw": d.get("nsfw", False), "confidence": d.get("confidence", 0), "success": True})
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/filter")
async def api_photo_filter(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    preset = data.get('preset', 'original')
    image_b64 = data.get('image', '')
    if not image_b64:
        return JSONResponse({"error": "Nenhuma imagem fornecida", "success": False}, status_code=400)
    import base64 as _b64
    try:
        header, encoded = image_b64.split(',', 1)
        img_data = _b64.b64decode(encoded)
    except Exception:
        return JSONResponse({"error": "Formato de imagem invalido", "success": False}, status_code=400)
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_filter_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(img_data)
    try:
        if preset == 'original':
            b64 = image_b64
        else:
            result = await run_in_threadpool(photo_editor.apply_filter, tmp, preset)
            b64 = _result_to_base64(result)
            if not b64:
                b64 = image_b64
        return JSONResponse({"result_image": b64, "success": True})
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/adjust")
async def api_photo_adjust(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_b64 = data.get('image', '')
    if not image_b64:
        return JSONResponse({"error": "Nenhuma imagem fornecida", "success": False}, status_code=400)
    import base64 as _b64
    try:
        header, encoded = image_b64.split(',', 1)
        img_data = _b64.b64decode(encoded)
    except Exception:
        return JSONResponse({"error": "Formato de imagem invalido", "success": False}, status_code=400)
    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_adj_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(img_data)
    try:
        raw_brightness = float(data.get('brightness', 0))
        raw_contrast = float(data.get('contrast', 0))
        raw_saturation = float(data.get('saturation', 0))
        raw_vibrance = float(data.get('vibrance', 0))
        raw_highlights = float(data.get('highlights', 0))
        raw_shadows = float(data.get('shadows', 0))
        raw_temperature = float(data.get('temperature', 0))
        raw_tint = float(data.get('tint', 0))

        brightness = 1.0 + (raw_brightness / 100.0)
        contrast = 1.0 + (raw_contrast / 100.0)
        saturation = 1.0 + (raw_saturation / 100.0)
        vibrance = 1.0 + (raw_vibrance / 100.0)
        highlights = raw_highlights / 100.0
        shadows = raw_shadows / 100.0
        temperature = raw_temperature / 100.0
        tint = raw_tint / 100.0

        result = await run_in_threadpool(
            photo_editor.adjust, tmp,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            vibrance=vibrance,
            highlights=highlights,
            shadows=shadows,
            temperature=temperature,
            tint=tint,
        )
        b64 = _result_to_base64(result)
        if not b64:
            b64 = image_b64
        return JSONResponse({"result_image": b64, "success": True})
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ── New Photo Operations (Collage, Compositing, Beauty, etc.) ──

@app.post("/api/photo/collage")
async def api_photo_collage(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_paths = data.get('image_paths', [])
    template = data.get('template', '2x2')
    bg_color = data.get('background_color', '#FFFFFF')
    spacing = data.get('spacing', 10)
    border_radius = data.get('border_radius', 0)
    border_color = data.get('border_color')
    try:
        ow, oh = [int(x) for x in data.get('output_size', '2048x2048').split('x')]
    except Exception:
        ow, oh = 2048, 2048
    try:
        result = await run_in_threadpool(
            photo_editor.criar_colagem, image_paths, template,
            (ow, oh), spacing, bg_color, border_radius, border_color, 2
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/composite")
async def api_photo_composite(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    scene_path = data.get('scene_path', '')
    person_path = data.get('person_path', '')
    if not scene_path or not person_path:
        return JSONResponse({'success': False, 'error': 'scene_path e person_path obrigatorios'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.foto_colagem, scene_path, person_path,
            position=None,
            scale=float(data.get('scale', 1.0)),
            auto_remove_bg=data.get('auto_remove_bg', True),
            color_match=data.get('color_match', True),
            edge_feather=int(data.get('edge_feather', 2)),
            shadow_intensity=float(data.get('shadow_intensity', 0.7)),
            reflection=data.get('reflection', False),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/replace-background")
async def api_photo_replace_bg(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    bg_path = data.get('background_path')
    bg_color = data.get('background_color')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.trocar_fundo, image_path, bg_path, bg_color,
            data.get('method', 'auto'), data.get('blur_background', 0)
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/beauty")
async def api_photo_beauty(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.retoque_beleza, image_path,
            skin_smooth=float(data.get('skin_smooth', 0.5)),
            teeth_whiten=float(data.get('teeth_whiten', 0)),
            red_eye=data.get('red_eye', False),
            blemish=data.get('blemish', False),
            skin_tone=float(data.get('skin_tone', 0)),
            brightness_boost=float(data.get('brightness', 0)),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/selective-color")
async def api_photo_selective_color(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.cor_seletiva, image_path,
            target_color=data.get('target_color', 'red'),
            threshold=int(data.get('threshold', 30)),
            keep_only=data.get('keep_only', True),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/lens-blur")
async def api_photo_lens_blur(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.desfoque_lente, image_path,
            blur_strength=int(data.get('blur_strength', 15)),
            blur_type=data.get('blur_type', 'gaussian'),
            vignette=data.get('vignette', True),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/double-exposure")
async def api_photo_double_exposure(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    base_path = data.get('base_path', '')
    overlay_path = data.get('overlay_path', '')
    if not base_path or not overlay_path:
        return JSONResponse({'success': False, 'error': 'base_path e overlay_path obrigatorios'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.dupla_exposicao, base_path, overlay_path,
            blend_mode=data.get('blend_mode', 'screen'),
            opacity=float(data.get('opacity', 0.7)),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/color-grade")
async def api_photo_color_grade(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.gradacao_cor, image_path,
            preset=data.get('preset', 'enhanced'),
            saturation_shift=float(data.get('saturation', 0)),
            temperature_shift=float(data.get('temperature', 0)),
            shadow_tint=data.get('shadow_tint'),
            highlight_tint=data.get('highlight_tint'),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/style-transfer")
async def api_photo_style_transfer(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    content_path = data.get('content_path', '')
    style_path = data.get('style_path', '')
    if not content_path or not style_path:
        return JSONResponse({'success': False, 'error': 'content_path e style_path obrigatorios'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.transferencia_estilo, content_path, style_path,
            strength=float(data.get('strength', 0.5)),
            preserve_color=data.get('preserve_color', False),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/perspective")
async def api_photo_perspective(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path:
        return JSONResponse({'success': False, 'error': 'image_path obrigatorio'}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.corrigir_perspectiva, image_path,
            correction_type=data.get('correction_type', 'auto'),
        )
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/info")
async def api_photo_info(request: Request):
    data = await request.json()
    image_path = data.get('image_path', '')
    if not image_path or not os.path.exists(image_path):
        return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
    try:
        from PIL import Image
        img = Image.open(image_path)
        result = {
            'success': True,
            'width': img.width,
            'height': img.height,
            'mode': img.mode,
            'format': img.format,
            'size_kb': round(os.path.getsize(image_path) / 1024, 1),
            'aspect_ratio': round(img.width / max(img.height, 1), 2),
        }
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


# ── AI-Powered Face Operations ────────────────────────────────

@app.post("/api/photo/fix-eyes")
async def api_photo_fix_eyes(request: Request):
    """Corrige olhos fechados em fotos usando IA."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        strength = data.get('strength', 0.8)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.fix_closed_eyes, image_path, strength)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/fix-skin-tone")
async def api_photo_fix_skin_tone(request: Request):
    """Corrige tom de pele usando deteccao de pele + ajustes de cor."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        target_tone = data.get('target_tone', 'natural')
        brightness = data.get('brightness', 1.1)
        saturation = data.get('saturation', 1.05)
        warmth = data.get('warmth', 0.05)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.fix_skin_tone, image_path, target_tone,
                                          brightness, saturation, warmth)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/beauty-retouch")
async def api_photo_beauty_retouch(request: Request):
    """Retoque profissional completo: pele, dentes, olhos, manchas."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        skin_smoothing = data.get('skin_smoothing', 0.7)
        teeth_whitening = data.get('teeth_whitening', True)
        eye_enhancement = data.get('eye_enhancement', True)
        blemish_removal = data.get('blemish_removal', True)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.beauty_retouch, image_path, skin_smoothing,
                                          teeth_whitening, eye_enhancement, blemish_removal)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/auto-enhance")
async def api_photo_auto_enhance(request: Request):
    """Melhoria automatica completa: exposicao, cor, nitidez, rosto."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        style = data.get('style', 'auto')
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.auto_enhance_photo, image_path, style)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


# ── PRO PHOTO ENGINE ENDPOINTS ────────────────────────────────

@app.post("/api/photo/pro-auto-enhance")
async def api_pro_auto_enhance(request: Request):
    """Melhoria profissional automatica com MCTS planning + scene detection."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_auto_enhance, image_path)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-denoise")
async def api_pro_denoise(request: Request):
    """Denoise profissional estilo DeepPRIME XD3."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        strength = data.get('strength', 0.7)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_denoise, image_path, strength)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-color-grade")
async def api_pro_color_grade(request: Request):
    """Color grading profissional com LUTs e curvas."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        style = data.get('style', 'cinematic')
        strength = data.get('strength', 0.7)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_color_grade, image_path, style, strength)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-face-retouch")
async def api_pro_face_retouch(request: Request):
    """Retoque facial profissional estilo BeautyGRPO CVPR 2026."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        skin_smooth = data.get('skin_smooth', 0.6)
        eye_enhance = data.get('eye_enhance', True)
        teeth_whiten = data.get('teeth_whiten', True)
        blemish_remove = data.get('blemish_remove', True)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_face_retouch, image_path, skin_smooth,
                                          eye_enhance, teeth_whiten, blemish_remove)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-frequency-edit")
async def api_pro_frequency_edit(request: Request):
    """Edicao por dominio de frequencia (textura + estrutura)."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        texture = data.get('texture', 0.3)
        structure = data.get('structure', 0.0)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_frequency_edit, image_path, texture, structure)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-bilateral-adjust")
async def api_pro_bilateral_adjust(request: Request):
    """Ajuste bilateral grid (InstantRetouch CVPR 2026)."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        exposure = data.get('exposure', 0.0)
        contrast = data.get('contrast', 0.2)
        saturation = data.get('saturation', 0.1)
        temperature = data.get('temperature', 0.0)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_bilateral_adjust, image_path, exposure,
                                          contrast, saturation, temperature)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/pro-sharpen")
async def api_pro_sharpen(request: Request):
    """Nitidez profissional (Unsharp Mask)."""
    try:
        from starlette.concurrency import run_in_threadpool
        from tools.photo_editor import photo_editor
        data = await request.json()
        image_path = data.get('image_path', '')
        amount = data.get('amount', 1.0)
        radius = data.get('radius', 1.0)
        threshold = data.get('threshold', 0)
        if not image_path or not os.path.exists(image_path):
            return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)
        result = await run_in_threadpool(photo_editor.pro_sharpen, image_path, amount, radius, threshold)
        d = result.to_dict()
        b64 = _result_to_base64(result)
        d["result_image"] = b64
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/photo/ai-edit")
async def api_photo_ai_edit(request: Request):
    """AI-powered natural language photo editing."""
    from starlette.concurrency import run_in_threadpool
    import base64 as _b64
    data = await request.json()
    prompt = data.get('prompt', '').strip()
    image_b64 = data.get('image', '')

    if not prompt:
        return JSONResponse({"error": "Nenhum prompt fornecido", "success": False}, status_code=400)
    if not image_b64:
        return JSONResponse({"error": "Nenhuma imagem fornecida", "success": False}, status_code=400)

    try:
        header, encoded = image_b64.split(',', 1)
        img_data = _b64.b64decode(encoded)
    except Exception:
        return JSONResponse({"error": "Formato de imagem invalido", "success": False}, status_code=400)

    tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_ai_{int(time.time())}.jpg")
    with open(tmp, 'wb') as f:
        f.write(img_data)
    try:
        from tools.ai_photo_agent import ai_photo_agent
        result = await run_in_threadpool(ai_photo_agent.smart_edit, tmp, prompt)
        if result.get('success'):
            return JSONResponse(result)
        result_image = result.get('result_image')
        if not result_image and os.path.exists(result.get('output_path', '')):
            with open(result['output_path'], 'rb') as f:
                ext = os.path.splitext(result['output_path'])[1].lower()
                mime = {'png': 'image/png', 'webp': 'image/webp', 'bmp': 'image/bmp'}.get(ext, 'image/jpeg')
                result_image = f"data:{mime};base64," + _b64.b64encode(f.read()).decode()
        return JSONResponse({
            "success": True,
            "result_image": result_image or image_b64,
            "description": result.get('description', ''),
            "operations_count": len(result.get('plan', {}).get('operations', [])),
            "analysis": result.get('analysis', {}),
        })
    except Exception as e:
        logger.error("AI photo edit error: %s", str(e))
        return JSONResponse({"error": str(e), "success": False}, status_code=500)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.post("/api/photo/info")
async def api_photo_info(request: Request):
    import base64 as _b64
    data = await request.json()
    image_path = data.get('image_path', '')
    image_b64 = data.get('image', '')
    if image_b64 and not image_path:
        try:
            header, encoded = image_b64.split(',', 1)
            img_data = _b64.b64decode(encoded)
            tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_info_{int(time.time())}.jpg")
            with open(tmp, 'wb') as f:
                f.write(img_data)
            image_path = tmp
        except Exception:
            return JSONResponse({"error": "Formato invalido", "success": False}, status_code=400)
    if not image_path or not os.path.exists(image_path):
        return JSONResponse({"error": "Imagem nao encontrada", "success": False}, status_code=400)
    try:
        from starlette.concurrency import run_in_threadpool
        info = await run_in_threadpool(photo_editor.get_image_info, image_path)
        return JSONResponse({"success": True, "info": info})
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)


@app.post("/api/photo/curves")
async def api_photo_curves(request: Request):
    from starlette.concurrency import run_in_threadpool
    import base64 as _b64
    data = await request.json()
    image_path = data.get('image_path', '')
    image_b64 = data.get('image', '')
    if image_b64 and not image_path:
        try:
            header, encoded = image_b64.split(',', 1)
            img_data = _b64.b64decode(encoded)
            tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_curves_{int(time.time())}.jpg")
            with open(tmp, 'wb') as f:
                f.write(img_data)
            image_path = tmp
        except Exception:
            return JSONResponse({"error": "Formato invalido", "success": False}, status_code=400)
    if not image_path or not os.path.exists(image_path):
        return JSONResponse({"error": "Imagem nao encontrada", "success": False}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.apply_curves, image_path,
            data.get('r_points'), data.get('g_points'),
            data.get('b_points'), data.get('master_points'))
        d = result.to_dict()
        d["result_image"] = _result_to_base64(result)
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)


@app.post("/api/photo/hsl")
async def api_photo_hsl(request: Request):
    from starlette.concurrency import run_in_threadpool
    import base64 as _b64
    data = await request.json()
    image_path = data.get('image_path', '')
    image_b64 = data.get('image', '')
    if image_b64 and not image_path:
        try:
            header, encoded = image_b64.split(',', 1)
            img_data = _b64.b64decode(encoded)
            tmp = os.path.join(UPLOAD_FOLDER, f"_tmp_hsl_{int(time.time())}.jpg")
            with open(tmp, 'wb') as f:
                f.write(img_data)
            image_path = tmp
        except Exception:
            return JSONResponse({"error": "Formato invalido", "success": False}, status_code=400)
    if not image_path or not os.path.exists(image_path):
        return JSONResponse({"error": "Imagem nao encontrada", "success": False}, status_code=400)
    try:
        result = await run_in_threadpool(
            photo_editor.apply_hsl, image_path,
            data.get('hue_shifts'), data.get('saturation_shifts'),
            data.get('luminance_shifts'))
        d = result.to_dict()
        d["result_image"] = _result_to_base64(result)
        return JSONResponse(d)
    except Exception as e:
        return JSONResponse({"error": str(e), "success": False}, status_code=500)


# ── Video Editing ──────────────────────────────────────────────
@app.get("/api/video/status")
async def api_video_status():
    try:
        from tools.video_editor import video_editor
        return JSONResponse(video_editor.get_status())
    except Exception as e:
        return JSONResponse({"available": False, "error": str(e)})


@app.post("/api/video/slideshow")
async def api_video_slideshow(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_paths = data.get('image_paths', [])
    transition = data.get('transition', 'fade')
    slide_duration = float(data.get('slide_duration', 3.0))
    music_path = data.get('music_path')
    output_name = data.get('output_name', f'slideshow_{int(time.time())}.mp4')
    from tools.video_editor import video_editor
    result = await run_in_threadpool(
        video_editor.create_slideshow,
        image_paths, output_name, transition, 0.5, slide_duration,
        (1920, 1080), 24, music_path,
    )
    return JSONResponse(result.to_dict())


@app.post("/api/video/montage")
async def api_video_montage(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_paths = data.get('image_paths', [])
    layout = data.get('layout', 'grid_2x2')
    output_name = data.get('output_name', f'montage_{int(time.time())}.mp4')
    from tools.video_editor import video_editor
    result = await run_in_threadpool(video_editor.create_montage, image_paths, layout, output_name)
    return JSONResponse(result.to_dict())


@app.post("/api/video/short")
async def api_video_short(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    image_path = data.get('image_path', '')
    text = data.get('text', '')
    output_name = data.get('output_name', f'short_{int(time.time())}.mp4')
    from tools.video_editor import video_editor
    result = await run_in_threadpool(video_editor.create_short, image_path, text, output_name)
    return JSONResponse(result.to_dict())


@app.get("/api/video/download/{filename}")
async def api_video_download(filename: str):
    safe = filename.replace("/", "_").replace("\\", "_")
    from tools.video_editor import video_editor
    filepath = os.path.join(video_editor.output_dir, safe)
    if os.path.exists(filepath):
        return FileResponse(filepath, filename=safe, media_type="video/mp4")
    return JSONResponse({"error": "Arquivo nao encontrado"}, status_code=404)


@app.get("/video-editor", response_class=HTMLResponse)
async def video_editor_page(request: Request):
    return templates.TemplateResponse(request, "video_editor.html")


# ── Document Generation ───────────────────────────────────────
@app.post("/api/documents/generate-test")
async def api_generate_test(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        result = await run_in_threadpool(generate_school_test,
            subject=data.get('subject', 'Matematica'), grade=data.get('grade', '4a Serie'),
            school=data.get('school', 'Escola do Futuro'), teacher=data.get('teacher', 'Professor(a)'),
            title=data.get('title', ''), include_drawings=data.get('include_drawings', True),
            format=data.get('format', 'pdf'), custom_questions=data.get('questions'))
        if result.get('success'):
            await sio.emit('document_generated', {'filename': result['filename'], 'download_url': result['download_url']})
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/documents/generate-report")
async def api_generate_report(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        result = await run_in_threadpool(generate_report, title=data.get('title', 'Relatorio'),
            sections=data.get('sections'), include_charts=data.get('include_charts', True))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/documents/generate-certificate")
async def api_generate_certificate(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        result = await run_in_threadpool(generate_certificate,
            student_name=data.get('student_name', 'Aluno(a)'),
            course_name=data.get('course_name', 'Curso'), date=data.get('date', ''))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.post("/api/documents/create-bundle")
async def api_create_bundle(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        if data.get('files'):
            result = await run_in_threadpool(bundle_manager.create_bundle, data['files'], data.get('name', ''))
        else:
            result = await run_in_threadpool(bundle_manager.create_dashboard_bundle)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)


@app.get("/api/documents/list")
async def api_documents_list(type: str = Query("all")):
    return JSONResponse(list_documents(type))


@app.get("/api/documents/download/{filename:path}")
async def api_documents_download(filename: str):
    safe_name = filename.replace("/", "_").replace("\\", "_")
    for d in [
        os.path.join(pdf_generator.output_dir, "pdf"),
        os.path.join(pdf_generator.output_dir, "docx"),
        os.path.join(pdf_generator.output_dir, "bundles"),
        pdf_generator.output_dir, bundle_manager.output_dir,
    ]:
        filepath = os.path.join(d, safe_name)
        if os.path.exists(filepath):
            return FileResponse(filepath, filename=safe_name)
    return JSONResponse({'error': 'Arquivo nao encontrado'}, status_code=404)


# ── File Serving ──────────────────────────────────────────────
@app.get("/output/{filepath:path}")
async def serve_output(filepath: str):
    full_path = os.path.join(config.WORKSPACE_DIR, "output", filepath)
    if os.path.exists(full_path):
        return FileResponse(full_path)
    return JSONResponse({"error": "Arquivo nao encontrado"}, status_code=404)


@app.get("/documents/{filepath:path}")
async def serve_document(filepath: str):
    from tools.document_generator import DOCUMENTS_DIR
    full_path = os.path.join(DOCUMENTS_DIR, filepath)
    if os.path.exists(full_path):
        return FileResponse(full_path)
    return JSONResponse({"error": "Arquivo nao encontrado"}, status_code=404)


@app.get("/api/output/list")
async def api_output_list():
    output_dir = os.path.join(config.WORKSPACE_DIR, "output")
    files = []
    for root, dirs, fnames in os.walk(output_dir):
        for f in fnames:
            if f.lower().endswith(('.html', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.pdf')):
                rel = os.path.relpath(os.path.join(root, f), output_dir)
                files.append({
                    "name": f, "path": rel.replace("\\", "/"),
                    "url": f"/output/{rel.replace(chr(92), '/')}",
                    "download_url": f"/output/{rel.replace(chr(92), '/')}",
                    "size_kb": round(os.path.getsize(os.path.join(root, f)) / 1024, 1),
                    "modified": os.path.getmtime(os.path.join(root, f)),
                })
    files.sort(key=lambda x: x["modified"], reverse=True)
    return JSONResponse({"files": files, "count": len(files)})


@app.get("/api/output/download/{filepath:path}")
async def api_output_download(filepath: str):
    safe_name = os.path.basename(filepath).replace("/", "_")
    output_dir = os.path.join(config.WORKSPACE_DIR, "output")
    full = os.path.normpath(os.path.join(output_dir, filepath))
    if not full.startswith(os.path.normpath(output_dir)):
        return JSONResponse({"error": "Acesso negado"}, status_code=403)
    if os.path.exists(full):
        return FileResponse(full, filename=safe_name)
    return JSONResponse({"error": "Arquivo nao encontrado"}, status_code=404)


# ═══ Socket.IO Voice Stream Events ═══════════════════════════

@sio.event
async def voice_start_recording(sid, data=None):
    try:
        from core.voice_streaming import voice_stream
        result = voice_stream.start_recording(sid)
        await sio.emit("voice_recording_started", {"status": "recording", "session": sid}, room=sid)
    except Exception as e:
        await sio.emit("voice_error", {"error": str(e)}, room=sid)

@sio.event
async def voice_stop_recording(sid, data=None):
    try:
        from core.voice_streaming import voice_stream
        text = voice_stream.stop_recording()
        await sio.emit("voice_transcription", {"text": text or "[Não entendi o áudio]", "session": sid}, room=sid)
    except Exception as e:
        await sio.emit("voice_error", {"error": str(e)}, room=sid)

@sio.event
async def voice_speak_text(sid, data):
    text = (data or {}).get("text", "")
    voice = (data or {}).get("voice", "pt-BR-AntonioNeural")
    if not text:
        return
    try:
        from core.voice_streaming import voice_stream
        import base64
        for chunk in voice_stream.speak(text, voice):
            await sio.emit("voice_audio_chunk", {"audio": base64.b64encode(chunk).decode(), "done": False}, room=sid)
        await sio.emit("voice_audio_chunk", {"audio": "", "done": True}, room=sid)
    except Exception as e:
        await sio.emit("voice_error", {"error": str(e)}, room=sid)

@sio.event
async def voice_get_voices_list(sid, data=None):
    try:
        from core.voice_streaming import voice_stream
        voices = voice_stream.get_available_voices()
        await sio.emit("voice_voices_list", {"voices": voices}, room=sid)
    except Exception as e:
        await sio.emit("voice_error", {"error": str(e)}, room=sid)

@sio.event
async def voice_transcribe_file(sid, data):
    path = (data or {}).get("path", "")
    if not path or not os.path.exists(path):
        await sio.emit("voice_error", {"error": "Arquivo não encontrado"}, room=sid)
        return
    try:
        from core.voice_streaming import voice_stream
        text = voice_stream.transcribe(path)
        await sio.emit("voice_transcription", {"text": text or "[Não entendi o áudio]"}, room=sid)
    except Exception as e:
        await sio.emit("voice_error", {"error": str(e)}, room=sid)


# ── Image Generation Socket Events ────────────────────────────
@sio.event
async def image_generate(sid, data):
    prompt = (data or {}).get("prompt", "")
    if not prompt:
        await sio.emit("image_error", {"error": "Prompt é obrigatório"}, room=sid)
        return
    await sio.emit("image_status", {"status": "generating", "prompt": prompt}, room=sid)
    try:
        from core.image_generator import image_generator
        result = image_generator.generate(
            prompt=prompt,
            size=data.get("size", "1024x1024"),
            style=data.get("style", "vivid"),
        )
        await sio.emit("image_result", {
            "success": result.success,
            "url": result.url,
            "local_path": result.local_path,
            "revised_prompt": result.revised_prompt,
            "backend": result.backend,
        }, room=sid)
    except Exception as e:
        await sio.emit("image_error", {"error": str(e)}, room=sid)


# ── Observability Socket Events ──────────────────────────────
@sio.event
async def observability_get_data(sid, data):
    hours = (data or {}).get("hours", 24)
    try:
        from core.agent_observability import observability
        await sio.emit("observability_data", observability.get_dashboard_data(hours=hours), room=sid)
    except Exception as e:
        await sio.emit("observability_error", {"error": str(e)}, room=sid)


# ── Voice I/O ─────────────────────────────────────────────────
@app.post("/api/voice/stt")
async def api_voice_stt(audio: UploadFile = File(...)):
    if not audio.filename:
        return JSONResponse({"error": "No audio file"}, status_code=400)
    tmp = os.path.join(tempfile.gettempdir(), f"stt_{int(time.time())}.wav")
    content = await audio.read()
    with open(tmp, 'wb') as f:
        f.write(content)
    text = voice.stt(tmp)
    try:
        os.remove(tmp)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)
    return JSONResponse({"text": text})


@app.post("/api/voice/tts")
async def api_voice_tts(request: Request):
    data = await request.json()
    text = data.get('text', '')
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)
    from starlette.concurrency import run_in_threadpool
    path = await run_in_threadpool(voice.tts, text)
    if path and os.path.exists(path):
        return FileResponse(path, media_type='audio/mpeg')
    return JSONResponse({"error": "TTS failed"}, status_code=500)


@app.get("/api/voice/status")
async def api_voice_status():
    return JSONResponse({
        "stt_available": voice.is_stt_available(),
        "tts_available": voice.is_tts_available(),
    })


# ── Personality ───────────────────────────────────────────────
@app.get("/api/personality/status")
async def api_personality_status():
    try:
        from core.personality import personality as ai_personality
        return JSONResponse(ai_personality.get_status())
    except Exception as e:
        return JSONResponse({"error": str(e), "available": False})


@app.get("/api/personality/traits")
async def api_personality_traits():
    try:
        from core.personality import personality as ai_personality
        data = ai_personality.get_status()
        return JSONResponse({
            "big_five": data.get("big_five", {}),
            "dominant_traits": data.get("dominant_traits", []),
            "persona_description": data.get("persona_description", ""),
        })
    except Exception as e:
        return JSONResponse({"error": str(e)})


# ── MCP HTTP ──────────────────────────────────────────────────
@app.post("/mcp/v1")
async def mcp_endpoint(request: Request):
    from llm.mcp_server import mcp_server, MCPRequest
    data = await request.json()
    method = data.get("method", "")
    params = data.get("params", {})
    req_id = data.get("id", "1")
    mcp_req = MCPRequest(method=method, params=params, id=req_id)
    if method == "initialize":
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "mythos-ai", "version": config.VERSION},
        }})
    elif method == "tools/list":
        tools_list = mcp_server.get_discovery_doc().get("agents", [])
        mcp_tools = []
        for ag in tools_list:
            for t in ag.get("tools", []):
                mcp_tools.append({"name": t["name"], "description": t.get("description", ""), "inputSchema": t.get("input_schema", {})})
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"tools": mcp_tools}})
    elif method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        mcp_req = MCPRequest(method="execute", params=arguments, id=req_id)
        agent_cards = mcp_server.list_agents()
        result = {"content": [{"type": "text", "text": "No agent found"}], "isError": True}
        for card in agent_cards:
            if card["name"].lower() in tool_name.lower():
                resp = mcp_server.call_tool(card["name"], mcp_req)
                if resp.result:
                    result = {"content": [{"type": "text", "text": str(resp.result)}], "isError": False}
                elif resp.error:
                    result = {"content": [{"type": "text", "text": resp.error.get("message", "Error")}], "isError": True}
                break
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})
    elif method == "ping":
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"status": "alive"}})
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


@app.get("/mcp/v1/health")
async def mcp_health():
    return JSONResponse({"status": "ok", "server": "mythos-ai", "version": config.VERSION})


@app.get("/api/mcp/servers")
async def mcp_list_servers():
    from core.mcp_client_http import mcp_http_client
    return JSONResponse(mcp_http_client.list_servers())


@app.post("/api/mcp/servers")
async def mcp_add_server(request: Request):
    data = await request.json()
    from core.mcp_client_http import mcp_http_client
    ok = mcp_http_client.connect(name=data.get("name", ""), host=data.get("host", ""),
        port=int(data.get("port", 8080)), path=data.get("path", "/mcp/v1"), api_key=data.get("api_key", ""))
    return JSONResponse({"success": ok})


@app.delete("/api/mcp/servers/{name}")
async def mcp_remove_server(name: str):
    from core.mcp_client_http import mcp_http_client
    mcp_http_client.disconnect(name)
    return JSONResponse({"success": True})


@app.get("/api/mcp/tools")
async def mcp_list_tools():
    from core.mcp_client_http import mcp_http_client
    tools_list = mcp_http_client.list_tools()
    return JSONResponse([{"name": t.name, "description": t.description, "server": t.server_name} for t in tools_list])


@app.get("/api/mcp/stats")
async def mcp_stats():
    from core.mcp_client_http import mcp_http_client
    from llm.mcp_server import mcp_server
    return JSONResponse({"http_client": mcp_http_client.get_stats(), "server": mcp_server.get_stats()})


# ═══ NEW: Image Generation Routes (DALL-E / Stable Diffusion) ═══

@app.post("/api/images/generate")
async def api_image_generate(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from tools.tools import generate_image
        result = await run_in_threadpool(generate_image,
            prompt=data.get('prompt', ''),
            size=data.get('size', '1024x1024'),
            style=data.get('style', 'vivid'),
            quality=data.get('quality', 'standard'))
        if result.get('success'):
            await sio.emit('image_generated', {'url': result.get('url'), 'local_path': result.get('local_path')})
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)

@app.post("/api/images/variation")
async def api_image_variation(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from tools.tools import generate_image_variation
        result = await run_in_threadpool(generate_image_variation,
            image_path=data.get('image_path', ''),
            prompt=data.get('prompt', ''))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=500)

@app.get("/api/images/status")
async def api_image_gen_status():
    try:
        from core.image_generator import image_generator
        return JSONResponse(image_generator.get_status())
    except Exception as e:
        return JSONResponse({'available': False, 'error': str(e)})


# ═══ NEW: Enhanced Search Routes (Google/Bing/Perplexity style) ═══

@app.post("/api/search/enhanced")
async def api_enhanced_search(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from tools.tools import enhanced_search
        result = await run_in_threadpool(enhanced_search,
            query=data.get('query', ''),
            max_results=data.get('max_results', 5),
            summarize=data.get('summarize', False))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.post("/api/search/summary")
async def api_search_summary(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from tools.tools import search_with_summary
        result = await run_in_threadpool(search_with_summary, query=data.get('query', ''))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.post("/api/search/news")
async def api_news_search(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from tools.tools import news_search
        result = await run_in_threadpool(news_search,
            topic=data.get('topic', ''),
            max_results=data.get('max_results', 5))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ═══ NEW: Voice Streaming Routes (ChatGPT Voice style) ═══

@app.post("/api/voice/stream/speak")
async def api_voice_stream_speak(request: Request):
    from starlette.concurrency import run_in_threadpool
    data = await request.json()
    try:
        from core.voice_streaming import voice_stream
        path = await run_in_threadpool(voice_stream.tts_sync, data.get('text', ''), data.get('voice', 'pt-BR-AntonioNeural'))
        if path and os.path.exists(path):
            return FileResponse(path, media_type='audio/mpeg')
        return JSONResponse({"success": False, "error": "Falha no TTS"}, status_code=500)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/api/voice/stream/voices")
async def api_voice_stream_voices():
    try:
        from core.voice_streaming import voice_stream
        return JSONResponse({"success": True, "voices": voice_stream.get_available_voices()})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.post("/api/voice/stream/transcribe")
async def api_voice_stream_transcribe(audio: UploadFile = File(...)):
    if not audio.filename:
        return JSONResponse({"error": "No audio file"}, status_code=400)
    tmp = os.path.join(tempfile.gettempdir(), f"stream_stt_{int(time.time())}.wav")
    content = await audio.read()
    with open(tmp, 'wb') as f:
        f.write(content)
    try:
        from core.voice_streaming import voice_stream
        from starlette.concurrency import run_in_threadpool
        text = await run_in_threadpool(voice_stream.transcribe, tmp)
        return JSONResponse({"text": text or "[Não entendi o áudio]"})
    except Exception as e:
        return JSONResponse({"text": f"[Erro: {e}]"})
    finally:
        try: os.remove(tmp)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

@app.get("/api/voice/download/{filename}")
async def api_voice_download(filename: str):
    from core.voice_streaming import voice_stream
    path = os.path.join(voice_stream.audio_dir, filename)
    if os.path.exists(path):
        return FileResponse(path, media_type='audio/mpeg')
    return JSONResponse({"error": "Arquivo nao encontrado"}, status_code=404)


# ═══ NEW: Observability Routes (LangSmith/Braintrust style) ═══

@app.get("/api/observability/dashboard")
async def api_observability_dashboard(hours: int = Query(24)):
    try:
        from core.agent_observability import observability
        return JSONResponse({"success": True, "data": observability.get_dashboard_data(hours=hours)})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.get("/api/observability/traces")
async def api_observability_traces(limit: int = Query(20)):
    try:
        from core.agent_observability import observability
        return JSONResponse({"success": True, "traces": observability.get_recent_traces(limit=limit)})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.get("/api/observability/agents")
async def api_observability_agents():
    try:
        from core.agent_observability import observability
        data = observability.get_agent_stats(None)
        return JSONResponse({"success": True, "agents": data if data else {}})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.get("/api/observability/agent/{agent_name}")
async def api_observability_agent(agent_name: str):
    try:
        from core.agent_observability import observability
        return JSONResponse({"success": True, "stats": observability.get_agent_stats(agent_name)})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.get("/api/observability/anomalies")
async def api_observability_anomalies():
    try:
        from core.agent_observability import observability
        return JSONResponse({"success": True, "anomalies": observability.detect_anomalies()})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})

@app.get("/api/observability/costs")
async def api_observability_costs():
    try:
        from core.agent_observability import observability
        tokens = observability.get_token_usage()
        total_cost = observability.get_total_cost()
        return JSONResponse({"success": True, "costs": {"total_cost": total_cost, "token_usage": tokens}})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})


# ═══ Dashboard Broadcaster (Background Thread) ═══════════════
_live_sys_cache = {}
_live_cache_ttl = 4
_live_last_sys_update = 0
_loop: asyncio.AbstractEventLoop = None  # initialized in on_startup


def _dashboard_broadcaster():
    """Background thread: pushes live system stats via Socket.IO."""
    global _live_last_sys_update
    _sys_counter = 0
    while True:
        try:
            time.sleep(2)
            _sys_counter += 1
            sys_data = {}
            now = time.time()

            if now - _live_last_sys_update >= _live_cache_ttl:
                try:
                    import psutil
                    sys_data["cpu_percent"] = psutil.cpu_percent(interval=0)
                    mem = psutil.virtual_memory()
                    sys_data["ram_percent"] = mem.percent
                    sys_data["ram_used_gb"] = round(mem.used / (1024**3), 1)
                    sys_data["ram_total_gb"] = round(mem.total / (1024**3), 1)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    import pynvml
                    try:
                        pynvml.nvmlInit()
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        name = pynvml.nvmlDeviceGetName(handle)
                        sys_data["gpu_vram_percent"] = round(mem_info.used / mem_info.total * 100, 1) if mem_info.total > 0 else 0
                        sys_data["gpu_name"] = name.decode() if isinstance(name, bytes) else name
                        sys_data["gpu_util_percent"] = util.gpu
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                sys_data["uptime_seconds"] = round(now - admin_panel.start_time, 1)
                sys_data["timestamp"] = now
                _live_last_sys_update = now
                _live_sys_cache.update(sys_data)
                _live_sys_cache["uptime_seconds"] = sys_data["uptime_seconds"]
                _live_sys_cache["timestamp"] = now
            else:
                sys_data = dict(_live_sys_cache)
                sys_data["uptime_seconds"] = round(now - admin_panel.start_time, 1)
                sys_data["timestamp"] = now

            if _loop and _loop.is_running():
                asyncio.run_coroutine_threadsafe(sio.emit('live_system_update', sys_data), _loop)

            if _sys_counter % 4 == 0:
                fable5_data = {}
                try:
                    from core.sandbox_manager import sandbox_manager
                    fable5_data["sandbox"] = sandbox_manager.get_stats()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    from core.safety_classifier import safety_classifier
                    fable5_data["safety_classifier"] = safety_classifier.get_stats()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    from core.self_verification import self_verification
                    fable5_data["self_verification"] = self_verification.get_stats()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                try:
                    from core.adversarial_agent import adversarial_agent
                    fable5_data["adversarial_agent"] = adversarial_agent.get_status()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
                fable5_data["timestamp"] = now
                if len(fable5_data) > 1 and _loop and _loop.is_running():
                    asyncio.run_coroutine_threadsafe(sio.emit('live_fable5_update', fable5_data), _loop)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)


# ═══ Video Generator API ══════════════════════════════════════

@app.get("/api/video/transitions")
async def api_video_transitions():
    from tools.video_generator import video_generator
    return JSONResponse(video_generator.get_available_transitions())


@app.get("/api/video/aspect-ratios")
async def api_video_aspect_ratios():
    from tools.video_generator import video_generator
    return JSONResponse(video_generator.get_available_aspect_ratios())


@app.post("/api/video/create")
async def api_video_create(request: Request):
    """Create video from photos with transitions and effects."""
    from starlette.concurrency import run_in_threadpool
    from tools.video_generator import video_generator, TransitionType, AspectRatio
    data = await request.json()
    image_paths = data.get('image_paths', [])
    output_name = data.get('output_name', 'slideshow')
    duration_per_photo = float(data.get('duration_per_photo', 3.0))
    transition_name = data.get('transition', 'DISSOLVE')
    transition_duration = float(data.get('transition_duration', 0.8))
    aspect_name = data.get('aspect_ratio', 'LANDSCAPE_16_9')
    ken_burns = data.get('ken_burns', True)
    bg_music_path = data.get('bg_music_path')
    fps = int(data.get('fps', 30))

    if not image_paths:
        return JSONResponse({'success': False, 'error': 'Nenhuma imagem fornecida'}, status_code=400)

    valid_paths = [p for p in image_paths if os.path.exists(p)]
    if not valid_paths:
        return JSONResponse({'success': False, 'error': 'Nenhuma imagem valida encontrada'}, status_code=400)

    try:
        transition = TransitionType[transition_name.upper()]
    except KeyError:
        transition = TransitionType.DISSOLVE

    try:
        aspect = AspectRatio[aspect_name.upper()]
    except KeyError:
        aspect = AspectRatio.LANDSCAPE_16_9

    result = await run_in_threadpool(
        video_generator.create_video_from_photos,
        valid_paths, output_name, duration_per_photo,
        transition, transition_duration, aspect,
        ken_burns, bg_music_path, 0.3, fps
    )

    if result:
        return JSONResponse({
            'success': True,
            'video_path': result,
            'video_url': f'/uploads/videos/{os.path.basename(result)}'
        })
    return JSONResponse({'success': False, 'error': 'Falha ao criar video'}, status_code=500)


@app.post("/api/video/reel")
async def api_video_reel(request: Request):
    """Create vertical reel (9:16) from photos."""
    from starlette.concurrency import run_in_threadpool
    from tools.video_generator import video_generator
    data = await request.json()
    image_paths = data.get('image_paths', [])
    output_name = data.get('output_name', 'reel')
    duration_per_photo = float(data.get('duration_per_photo', 2.0))
    bg_music_path = data.get('bg_music_path')

    if not image_paths:
        return JSONResponse({'success': False, 'error': 'Nenhuma imagem fornecida'}, status_code=400)

    valid_paths = [p for p in image_paths if os.path.exists(p)]
    if not valid_paths:
        return JSONResponse({'success': False, 'error': 'Nenhuma imagem valida'}, status_code=400)

    result = await run_in_threadpool(
        video_generator.create_reel,
        valid_paths, output_name, duration_per_photo, bg_music_path
    )

    if result:
        return JSONResponse({
            'success': True,
            'video_path': result,
            'video_url': f'/uploads/videos/{os.path.basename(result)}'
        })
    return JSONResponse({'success': False, 'error': 'Falha ao criar reel'}, status_code=500)


@app.post("/api/video/from-photo")
async def api_video_from_photo(request: Request):
    """Create video from single photo with Ken Burns effect."""
    from starlette.concurrency import run_in_threadpool
    from tools.video_generator import video_generator, AspectRatio
    data = await request.json()
    image_path = data.get('image_path', '')
    output_name = data.get('output_name', 'photo_video')
    duration = float(data.get('duration', 5.0))
    effect = data.get('effect', 'ken_burns')
    aspect_name = data.get('aspect_ratio', 'LANDSCAPE_16_9')

    if not image_path or not os.path.exists(image_path):
        return JSONResponse({'success': False, 'error': 'Imagem nao encontrada'}, status_code=400)

    try:
        aspect = AspectRatio[aspect_name.upper()]
    except KeyError:
        aspect = AspectRatio.LANDSCAPE_16_9

    result = await run_in_threadpool(
        video_generator.create_from_single_photo,
        image_path, output_name, duration, effect, aspect
    )

    if result:
        return JSONResponse({
            'success': True,
            'video_path': result,
            'video_url': f'/uploads/videos/{os.path.basename(result)}'
        })
    return JSONResponse({'success': False, 'error': 'Falha ao criar video'}, status_code=500)


@app.get("/api/video/list")
async def api_video_list():
    """List generated videos."""
    video_dir = os.path.join(os.getcwd(), "uploads", "videos")
    if not os.path.exists(video_dir):
        return JSONResponse([])
    videos = []
    for f in sorted(os.listdir(video_dir), reverse=True):
        if f.endswith(('.mp4', '.webm', '.avi')):
            fpath = os.path.join(video_dir, f)
            videos.append({
                'name': f,
                'path': fpath,
                'url': f'/uploads/videos/{f}',
                'size': os.path.getsize(fpath),
            })
    return JSONResponse(videos)


# ═══ Startup ══════════════════════════════════════════════════

@app.on_event("startup")
async def on_startup():
    global _loop
    _loop = asyncio.get_event_loop()
    # Initialize agent (deferred from module-level to avoid import deadlock)
    init_agent()
    # Start background broadcaster
    broadcaster = threading.Thread(target=_dashboard_broadcaster, daemon=True)
    broadcaster.start()
    # Start embedded VolktraEditor (lazy no-op if already running)
    try:
        await run_in_threadpool(volktra_manager.ensure_running)
    except Exception as exc:
        logger.warning("VolktraEditor startup skipped: %s", exc)
    print(f"\n[INICIO] MYTHOS AI (FastAPI) - http://localhost:{config.PORT}")
    print(f"   Workspace: {config.WORKSPACE_DIR}")
    print(f"   Models: {config.MODELS_DIR}")


def start_server(open_browser=True):
    """Start the FastAPI server with uvicorn."""
    import uvicorn
    setup_signal_handlers()

    url = f'http://localhost:{config.PORT}'
    sep = "=" * 60
    print()
    print(sep)
    print(f"   MYTHOS AI - Servidor rodando em:")
    print(f"   {url}")
    print(f"   Pressione Ctrl+C para parar")
    print(sep)
    if open_browser:
        def _open_browser():
            # Metodo mais confiavel no Windows: subprocess + start
            try:
                if os.name == 'nt':
                    import subprocess as _sp
                    _sp.Popen(['start', url], shell=True)
                else:
                    import webbrowser as _wb
                    _wb.open(url)
            except Exception:
                try:
                    import webbrowser as _wb
                    _wb.open(url)
                except Exception:
                    pass
        threading.Timer(3.0, _open_browser).start()

    kwargs = dict(
        host=config.HOST,
        port=config.PORT,
        log_level="info" if config.DEBUG else "warning",
        access_log=config.DEBUG,
        limit_concurrency=1000,
        timeout_keep_alive=30,
        ws_ping_interval=25,
        ws_ping_timeout=10,
    )
    try:
        import httptools
        kwargs["http"] = "httptools"
    except ImportError:
        pass
    try:
        import uvloop
        kwargs["loop"] = "uvloop"
    except ImportError:
        pass
    logger.info("Starting uvicorn on %s:%s", config.HOST, config.PORT)
    uvicorn.run(socket_app, **kwargs)


if __name__ == '__main__':
    start_server()
