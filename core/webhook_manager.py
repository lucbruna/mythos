"""
Webhook Manager - Register and trigger webhooks for system events.
"""
import os, json, time, logging, threading, uuid, hmac, hashlib
from typing import Callable
import requests
from core import config

_logger = logging.getLogger(__name__)

class WebhookManager:
    def __init__(self) -> None:
        self._webhooks = {}
        self._history = []
        self._lock = threading.Lock()
        self._file = os.path.join(config.DATA_DIR, "webhooks.json")
        self._load()

    def register(self, url: str, events: list[str], secret: str = "") -> str:
        wid = uuid.uuid4().hex[:12]
        with self._lock:
            self._webhooks[wid] = {
                "id": wid, "url": url, "events": events,
                "secret": secret, "created_at": time.time(),
                "active": True, "success_count": 0, "fail_count": 0
            }
            self._save()
        return wid

    def unregister(self, wid: str) -> bool:
        with self._lock:
            if wid in self._webhooks:
                del self._webhooks[wid]
                self._save()
                return True
        return False

    def trigger(self, event: str, payload: dict):
        with self._lock:
            targets = [w for w in self._webhooks.values()
                      if w["active"] and event in w["events"]]
        for webhook in targets:
            self._send(webhook, event, payload)

    def _send(self, webhook: dict, event: str, payload: dict):
        body = json.dumps({"event": event, "payload": payload, "timestamp": time.time()})
        headers = {"Content-Type": "application/json", "X-Webhook-Event": event}
        if webhook["secret"]:
            sig = hmac.new(webhook["secret"].encode(), body.encode(), hashlib.sha256).hexdigest()
            headers["X-Webhook-Signature"] = sig
        try:
            resp = requests.post(webhook["url"], data=body, headers=headers, timeout=10)
            success = 200 <= resp.status_code < 300
        except Exception:
            success = False
        with self._lock:
            w = self._webhooks.get(webhook["id"])
            if w:
                if success: w["success_count"] += 1
                else: w["fail_count"] += 1
                self._history.append({
                    "webhook_id": webhook["id"], "event": event,
                    "url": webhook["url"], "success": success,
                    "timestamp": time.time()
                })
                if len(self._history) > 500:
                    self._history = self._history[-500:]
                self._save()

    def list(self) -> list:
        with self._lock:
            return list(self._webhooks.values())

    def get_history(self, limit=50) -> list:
        with self._lock:
            return list(self._history)[-limit:]

    def _load(self):
        if os.path.exists(self._file):
            try:
                with open(self._file) as f: data = json.load(f)
                self._webhooks = data.get("webhooks", {})
                self._history = data.get("history", [])
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self._file + ".corrupted"
                try:
                    os.replace(self._file, corrupted)
                except OSError:
                    pass
                _logger.warning("Webhooks corrompidos em %s: %s. Renomeado para %s.", self._file, e, corrupted)
            except Exception as e:
                _logger.warning("Erro ao carregar webhooks de %s: %s", self._file, e)

    def _save(self):
        tmp = self._file + ".tmp"
        with open(tmp, 'w') as f:
            json.dump({"webhooks": self._webhooks, "history": self._history}, f, indent=2)
        os.replace(tmp, self._file)

webhooks = WebhookManager()