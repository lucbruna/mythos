import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import base64
import asyncio
import threading
import http.cookies
from concurrent.futures import ThreadPoolExecutor

from core import config
from core.session_manager import SessionManager
from core.rate_limiter import rate_limiter
from core.webhook_manager import webhooks
from core.knowledge_graph import knowledge_graph
from core.online_manager import online
from core.learning import learning

_chat_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chat")


class ConnectionManager:
    """Track connected Socket.IO clients."""
    def __init__(self) -> None:
        self._sessions: dict = {}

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


def _save_current_session(ag, session_manager):
    sid = getattr(ag.conversation, 'session_id', None) or session_manager.current
    if not sid:
        return
    conv_dir = os.path.join(config.DATA_DIR, "sessions")
    os.makedirs(conv_dir, exist_ok=True)
    conv_file = os.path.join(conv_dir, f"{sid}.json")
    ag.conversation.save(conv_file)


def _load_session(ag, sid):
    conv_dir = os.path.join(config.DATA_DIR, "sessions")
    conv_file = os.path.join(conv_dir, f"{sid}.json")
    ag.conversation.clear()
    if os.path.exists(conv_file):
        ag.conversation.load(conv_file)
    ag.conversation.session_id = sid


async def _send_initial_data(sio, sid, agent, session_manager, online, profile):
    try:
        status = agent.get_status()
        await sio.emit("status", status, room=sid)
    except Exception:
        await sio.emit("status", {"model_loaded": False}, room=sid)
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
            msg_list = [{"role": m.role, "content": m.content} for m in messages if m.role in ('user', 'assistant')] if messages else []
            await sio.emit("session_loaded",
                {"session_id": current_sid, "messages": msg_list},
                room=sid)
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)


def register_socket_events(sio, agent, session_manager, profile, auth_manager):
    from core.personal_profile import profile as profile_mod
    from fastapi import Request

    @sio.event
    async def connect(sid, environ, auth):
        if not auth_manager.get_stats()["enabled"]:
            conn_manager.connect(sid, environ)
            await _send_initial_data(sio, sid, agent, session_manager, online, profile)
            return True

        token = (auth or {}).get("token", "")
        if not token and environ:
            try:
                cookies_str = environ.get('HTTP_COOKIE', '')
                if cookies_str:
                    cookie_jar = http.cookies.SimpleCookie(cookies_str)
                    session_cookie = cookie_jar.get('session', '').value if 'session' in cookie_jar else ''
                    if session_cookie:
                        import json as _json
                        try:
                            decoded = base64.b64decode(session_cookie).decode()
                        except Exception:
                            decoded = session_cookie
                        session_data = _json.loads(decoded)
                        token = session_data.get("auth_token", "")
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if not auth_manager.verify(token):
            await sio.emit("auth_required", {"message": "Autenticação necessária"}, room=sid)
            return False

        conn_manager.connect(sid, environ)
        await _send_initial_data(sio, sid, agent, session_manager, online, profile)
        return True

    @sio.event
    async def disconnect(sid):
        conn_manager.disconnect(sid)

    @sio.event
    async def send_message(sid, data):
        user_msg = (data or {}).get("message", "").strip()
        attachments = (data or {}).get("attachments", [])

        client_ip = "socketio"
        if not rate_limiter.check(client_ip, "chat"):
            await sio.emit("error", {"message": "\u23f3 Muitas requisi\u00e7\u00f5es. Aguarde.", "timestamp": time.time()}, room=sid)
            return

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

        def process():
            try:
                _loop = asyncio.get_event_loop()
            except Exception:
                _loop = None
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
                            _save_current_session(agent, session_manager)
                            asyncio.run_coroutine_threadsafe(sio.emit("sessions", session_manager.list()), _loop)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

                _chat_executor.submit(_post_process)
            except Exception as e:
                try:
                    asyncio.run_coroutine_threadsafe(
                        sio.emit("error", {"message": str(e), "timestamp": time.time()}, room=sid), _loop)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

        _chat_executor.submit(process)

    @sio.event
    async def clear_chat(sid, data=None):
        agent.clear_conversation()
        await sio.emit("chat_cleared", room=sid)

    @sio.event
    async def get_status(sid, data=None):
        await sio.emit("status", agent.get_status(), room=sid)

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
        from web.admin_panel import admin_panel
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

    @sio.event
    async def list_sessions(sid, data=None):
        await sio.emit("sessions", session_manager.list(), room=sid)

    @sio.event
    async def create_session(sid, data=None):
        title = (data or {}).get("title", "Nova conversa")
        new_sid = session_manager.create(title)
        _save_current_session(agent, session_manager)
        agent.conversation.clear()
        agent.conversation.session_id = new_sid
        session_manager.current = new_sid
        await sio.emit("session_created", {"id": new_sid, "title": title}, room=sid)
        await sio.emit("sessions", session_manager.list(), room=sid)

    @sio.event
    async def switch_session(sid, data):
        target_sid = data.get("id")
        sess = session_manager.get(target_sid)
        if sess:
            _save_current_session(agent, session_manager)
            session_manager.current = target_sid
            _load_session(agent, target_sid)
            await sio.emit("session_switched", sess, room=sid)
            await sio.emit("sessions", session_manager.list(), room=sid)
            messages = agent.conversation.messages
            msg_list = [{"role": m.role, "content": m.content} for m in messages if m.role in ('user', 'assistant')] if messages else []
            await sio.emit("session_loaded",
                {"session_id": target_sid, "messages": msg_list},
                room=sid)

    @sio.event
    async def delete_session(sid, data):
        target_sid = data.get("id")
        session_manager.delete(target_sid)
        if session_manager.current == target_sid:
            sessions = session_manager.list()
            if sessions:
                await switch_session(sid, {"id": sessions[0]["id"]})
            else:
                await create_session(sid, None)
        await sio.emit("sessions", session_manager.list(), room=sid)

    @sio.event
    async def rename_session(sid, data):
        session_manager.rename(data["id"], data["title"])
        await sio.emit("sessions", session_manager.list(), room=sid)

    @sio.event
    async def human_checkpoint_response(sid, data):
        response = (data or {}).get("response", "proceed")
        try:
            agent.resolve_human_checkpoint(response)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)