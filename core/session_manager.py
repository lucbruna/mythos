"""
Session Manager - Multiple conversation sessions.
Suporte a persistência cross-device via Redis (FASE 4.7).
"""
import os, json, time, threading, uuid, logging
from core import config

logger = logging.getLogger("session")

class RedisSync:
    """Sincroniza sessões via Redis para acesso cross-device.
    
    Usa um hash Redis para armazenar sessões, com pub/sub para
    notificações de mudanças em tempo real entre dispositivos.
    Totalmente opcional - não requer Redis instalado.
    """

    def __init__(self):
        self._redis = None
        self._available = False
        self._pubsub = None
        self._listener_thread = None
        self._running = False
        self._on_change = None
        self._session_prefix = "fable:session:"
        self._conv_prefix = "fable:conv:"
        self._channel = "fable:session:changes"

    def connect(self, redis_url: str = "", on_change=None):
        """Tenta conectar ao Redis. Falha silenciosamente se não disponível."""
        self._on_change = on_change
        if not redis_url:
            redis_url = os.environ.get("REDIS_URL", "")
        if not redis_url:
            return False
        try:
            import redis as redis_mod
            self._redis = redis_mod.from_url(redis_url, decode_responses=True)
            self._redis.ping()
            self._available = True
            logger.info("[RedisSync] Conectado ao Redis em %s", redis_url.split("@")[-1] if "@" in redis_url else redis_url)
            self._start_listener()
            return True
        except ImportError:
            logger.info("[RedisSync] redis-py não instalado. pip install redis")
        except Exception as e:
            logger.info("[RedisSync] Redis não disponível: %s", e)
        return False

    def _start_listener(self):
        """Escuta mudanças de outros dispositivos em background."""
        if not self._available:
            return
        try:
            self._pubsub = self._redis.pubsub()
            self._pubsub.subscribe(self._channel)
            self._running = True

            def _listen():
                while self._running:
                    try:
                        msg = self._pubsub.get_message(timeout=1.0)
                        if msg and msg["type"] == "message" and self._on_change:
                            self._on_change(json.loads(msg["data"]))
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

            self._listener_thread = threading.Thread(target=_listen, daemon=True)
            self._listener_thread.start()
        except Exception as e:
            logger.warning("[RedisSync] Listener error: %s", e)

    def push_sessions(self, sessions: dict):
        """Envia sessões locais para o Redis."""
        if not self._available:
            return
        try:
            for sid, data in sessions.items():
                key = f"{self._session_prefix}{sid}"
                self._redis.hset(key, mapping=data)
                self._redis.expire(key, 86400 * 7)  # 7 dias TTL
            self._redis.publish(self._channel, json.dumps({
                "type": "sessions_update",
                "count": len(sessions),
            }))
        except Exception as e:
            logger.warning("[RedisSync] Push error: %s", e)

    def push_conversation(self, sid: str, messages: list):
        """Envia mensagens de uma conversa para o Redis."""
        if not self._available:
            return
        try:
            key = f"{self._conv_prefix}{sid}"
            self._redis.set(key, json.dumps(messages, ensure_ascii=False))
            self._redis.expire(key, 86400 * 7)
        except Exception as e:
            logger.warning("[RedisSync] Push conv error: %s", e)

    def pull_sessions(self) -> dict:
        """Recupera sessões do Redis."""
        if not self._available:
            return {}
        try:
            keys = self._redis.keys(f"{self._session_prefix}*")
            sessions = {}
            for key in keys:
                sid = key.replace(self._session_prefix, "")
                data = self._redis.hgetall(key)
                if data:
                    sessions[sid] = data
            return sessions
        except Exception as e:
            logger.warning("[RedisSync] Pull error: %s", e)
            return {}

    def pull_conversation(self, sid: str) -> list:
        """Recupera mensagens de uma conversa do Redis."""
        if not self._available:
            return []
        try:
            key = f"{self._conv_prefix}{sid}"
            data = self._redis.get(key)
            return json.loads(data) if data else []
        except Exception as e:
            logger.warning("[RedisSync] Pull conv error: %s", e)
            return []

    def disconnect(self):
        """Desconecta do Redis."""
        self._running = False
        if self._pubsub:
            try:
                self._pubsub.unsubscribe(self._channel)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        if self._redis:
            try:
                self._redis.close()
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
        self._available = False

    @property
    def available(self) -> bool:
        return self._available


class SessionManager:
    def __init__(self) -> None:
        self._sessions = {}
        self._current_id = None
        self._lock = threading.Lock()
        self._file = os.path.join(config.DATA_DIR, "sessions", "sessions.json")
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self.redis = RedisSync()
        self._load()
        # Auto-conecta ao Redis se REDIS_URL estiver configurada
        redis_url = os.environ.get("REDIS_URL", "")
        if redis_url:
            self.connect_redis(redis_url)

    def connect_redis(self, redis_url: str = ""):
        """Ativa sincronização cross-device via Redis."""
        def _on_change(msg):
            if msg.get("type") == "sessions_update":
                self._sync_from_redis()
        self.redis.connect(redis_url, on_change=_on_change)
        if self.redis.available:
            self._sync_from_redis()

    def _sync_to_redis(self):
        """Sincroniza sessões locais para o Redis."""
        if self.redis.available:
            with self._lock:
                self.redis.push_sessions(self._sessions)

    def _sync_from_redis(self):
        """Sincroniza sessões do Redis para o arquivo local."""
        if not self.redis.available:
            return
        remote = self.redis.pull_sessions()
        if not remote:
            return
        with self._lock:
            for sid, data in remote.items():
                if sid not in self._sessions:
                    self._sessions[sid] = data
                else:
                    local_updated = self._sessions[sid].get("updated_at", 0)
                    remote_updated = data.get("updated_at", 0)
                    if float(remote_updated) > float(local_updated):
                        self._sessions[sid] = data
            self._save()

    def sync_conversation(self, sid: str, messages: list):
        """Sincroniza mensagens de uma conversa para o Redis."""
        if self.redis.available:
            self.redis.push_conversation(sid, messages)

    def pull_conversation(self, sid: str) -> list:
        """Recupera mensagens de uma conversa do Redis."""
        if self.redis.available:
            return self.redis.pull_conversation(sid)
        return []

    def create(self, title="Nova conversa") -> str:
        sid = str(uuid.uuid4())[:8]
        with self._lock:
            self._sessions[sid] = {
                "id": sid, "title": title,
                "created_at": time.time(),
                "updated_at": time.time(),
                "message_count": 0
            }
            self._save()
        self._sync_to_redis()
        return sid

    def list(self) -> list:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s["updated_at"], reverse=True)

    def get(self, sid: str) -> dict:
        with self._lock:
            return self._sessions.get(sid)

    def rename(self, sid: str, title: str):
        with self._lock:
            if sid in self._sessions:
                self._sessions[sid]["title"] = title
                self._sessions[sid]["updated_at"] = time.time()
                self._save()
                self._sync_to_redis()

    def touch(self, sid: str):
        with self._lock:
            if sid in self._sessions:
                self._sessions[sid]["updated_at"] = time.time()
                self._sessions[sid]["message_count"] += 1
                self._save()
                self._sync_to_redis()

    def delete(self, sid: str):
        with self._lock:
            self._sessions.pop(sid, None)
            self._save()
            self._sync_to_redis()
        conv_file = os.path.join(config.DATA_DIR, "sessions", f"{sid}.json")
        if os.path.exists(conv_file): os.remove(conv_file)

    @property
    def current(self) -> str:
        return self._current_id

    @current.setter
    def current(self, sid: str):
        self._current_id = sid

    def _load(self):
        if os.path.exists(self._file):
            try:
                with open(self._file) as f: self._sessions = json.load(f)
            except Exception as e: logger.error("Session load error: %s", e)
        if not self._sessions:
            self.create("Chat 1")

    def _save(self):
        with open(self._file, 'w') as f:
            json.dump(self._sessions, f, indent=2)