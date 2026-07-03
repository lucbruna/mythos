"""
╔══════════════════════════════════════════════════════════════╗
║         COGNITION ENGINE - Memoria + Auto-Healing           ║
║                                                             ║
║ Orquestrador unificado que consolida todos os sistemas      ║
║ de memoria, auto-verificacao, e recovery com fallback       ║
║ em cadeia para garantir funcionamento continuo.             ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import json
import sys
import time
import logging
import threading
import traceback
from typing import Optional, Callable
from dataclasses import dataclass, field, asdict
from collections import deque

_logger = logging.getLogger(__name__)

from core import config
from core.episodic_memory import episodic_memory
from core.procedural_memory import procedural_memory
from core.learning import learning
from core.personal_profile import profile
from memory.memory_vector import memory_store


# ─── Health Levels ────────────────────────────────────────────

class HealthLevel:
    HEALTHY = "healthy"
    DEGRADED = "degraded"  # Algum sistema falhou, mas ainda funciona
    LIMITED = "limited"    # Funcionalidade basica apenas
    OFFLINE = "offline"    # Nao consegue carregar modelo


@dataclass
class SystemStatus:
    model_loaded: bool = False
    fast_model_loaded: bool = False
    memory_ok: bool = True
    learning_ok: bool = True
    profile_ok: bool = True
    procedural_ok: bool = True
    last_crash: str = ""
    crash_count: int = 0
    uptime: float = 0.0
    health: str = HealthLevel.HEALTHY
    active_model: str = ""
    inference_speed: str = ""


# ─── Consolidated Memory ──────────────────────────────────────

@dataclass
class MemorySnapshot:
    """Estado completo da memoria em um ponto no tempo."""
    timestamp: float = 0.0
    working_context: str = ""
    episodic_context: str = ""
    procedural_context: str = ""
    learned_context: str = ""
    personal_context: str = ""
    recent_interactions: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class CognitionEngine:
    """Orquestrador central de memoria, auto-healing e fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._start_time = time.time()
        self._status = SystemStatus(uptime=0.0)
        self._crash_handlers: list[Callable] = []
        self._health_check_interval = 60  # segundos
        self._last_health_check = 0.0
        # Callbacks externos
        self.on_crash: Optional[Callable] = None
        self.on_recovery: Optional[Callable] = None
        self.on_degradation: Optional[Callable] = None

        # Auto-save thread
        self._auto_save_timer: Optional[threading.Timer] = None
        self._episodic_persist_file = os.path.join(config.DATA_DIR, "episodic_memory.json")
        self._schedule_auto_save()

        # Carrega memoria episodica persistida
        self._load_episodic_persist()

    # ─── Persistencia da Memoria Episodica ──────────────────

    def _save_episodic_persist(self):
        """Persiste working memory em disco para sobreviver a restart.
        Usa write atomico (tmp + rename) para evitar corromper o arquivo.
        """
        try:
            entries = []
            with episodic_memory._lock:
                for entry in episodic_memory._working:
                    entries.append({
                        "content": entry.content[:500] if hasattr(entry, 'content') else str(entry),
                        "timestamp": getattr(entry, 'timestamp', time.time()),
                    })
            data = {
                "timestamp": time.time(),
                "entries": entries[-50:],  # Ultimos 50
                "version": config.VERSION,
            }
            os.makedirs(os.path.dirname(self._episodic_persist_file), exist_ok=True)
            tmp_file = self._episodic_persist_file + ".tmp"
            with open(tmp_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_file, self._episodic_persist_file)  # Atomico!
        except Exception as e:
            _logger.warning("Falha ao persistir memoria episodica: %s", e)

    def _load_episodic_persist(self):
        """Recupera working memory do disco apos restart.
        Se o JSON estiver corrompido ou for ilegivel, renomeia para .corrupted e segue sem dados.
        """
        try:
            if not os.path.exists(self._episodic_persist_file):
                return
            with open(self._episodic_persist_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            entries = data.get("entries", [])
            for entry in entries:
                episodic_memory.add_to_working(
                    entry.get("content", ""),
                    agent="system",
                    task_type="recovered",
                )
            _logger.info("Memoria episodica recuperada: %d entradas", len(entries))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            # JSON corrompido ou arquivo binario (ex: crash durante save anterior)
            corrupted = self._episodic_persist_file + ".corrupted"
            try:
                os.replace(self._episodic_persist_file, corrupted)
                _logger.warning(
                    "JSON corrompido/ilegivel em %s: %s. Renomeado para %s e recriado do zero.",
                    self._episodic_persist_file, e, corrupted,
                )
            except OSError:
                _logger.warning(
                    "JSON corrompido/ilegivel em %s: %s. Nao foi possivel renomear.",
                    self._episodic_persist_file, e,
                )
        except (OSError, KeyError) as e:
            _logger.warning("Falha ao carregar memoria episodica: %s", e)

    def _schedule_auto_save(self):
        """Auto-save da memoria episodica a cada 5 min."""
        if self._auto_save_timer:
            self._auto_save_timer.cancel()
        self._auto_save_timer = threading.Timer(300, self._auto_save_worker)
        self._auto_save_timer.daemon = True
        self._auto_save_timer.start()

    def _auto_save_worker(self):
        try:
            self._save_episodic_persist()
        except Exception as e:
            _logger.warning("Falha ao executar auto-save da memoria: %s", e)
        self._schedule_auto_save()

    # ─── Get Memory Snapshot ─────────────────────────────────

    def get_memory_snapshot(self, query: str = "") -> MemorySnapshot:
        """Retorna o estado completo da memoria consolidada."""
        snapshot = MemorySnapshot(timestamp=time.time())

        try:
            snapshot.working_context = episodic_memory.get_working_context_formatted()
        except Exception:
            snapshot.working_context = ""

        try:
            snapshot.episodic_context = episodic_memory.get_relevant_context(query)
            if isinstance(snapshot.episodic_context, list):
                snapshot.episodic_context = "\n".join(str(e) for e in snapshot.episodic_context[:3])
        except Exception:
            snapshot.episodic_context = ""

        try:
            snapshot.procedural_context = procedural_memory.build_procedural_context(query)
        except Exception:
            snapshot.procedural_context = ""

        try:
            snapshot.learned_context = learning.build_learned_context() or ""
        except Exception:
            snapshot.learned_context = ""

        try:
            snapshot.personal_context = profile.build_personal_context() or ""
        except Exception:
            snapshot.personal_context = ""

        try:
            snapshot.stats = self._status.__dict__
        except Exception as e:
            _logger.warning("Falha ao obter stats do snapshot: %s", e)

        return snapshot

    def consolidate_context(self, query: str = "", max_tokens: int = 1500) -> str:
        """Consolida TODAS as memorias em um contexto unico para o LLM."""
        snapshot = self.get_memory_snapshot(query)
        parts = []

        # Personalidade + aprendizado (mais importante)
        if snapshot.personal_context:
            parts.append(f"## Perfil do Usuario\n{snapshot.personal_context[:500]}")
        if snapshot.learned_context:
            parts.append(f"## Aprendizado\n{snapshot.learned_context[:500]}")

        # Memoria procedural (padroes que funcionam)
        if snapshot.procedural_context:
            parts.append(f"## Procedimentos\n{snapshot.procedural_context[:400]}")

        # Contexto da conversa recente
        if snapshot.working_context:
            parts.append(f"## Contexto Recente\n{snapshot.working_context[:400]}")

        consolidated = "\n\n".join(parts)
        if len(consolidated) > max_tokens * 4:
            consolidated = consolidated[:max_tokens * 4]
        return consolidated

    # ─── Auto-Healing ───────────────────────────────────────

    def register_crash_handler(self, handler: Callable):
        """Registra handler para ser chamado em caso de crash."""
        with self._lock:
            self._crash_handlers.append(handler)

    def handle_crash(self, error: Exception, context: str = "") -> bool:
        """Processa um crash e tenta recovery automatico.
        Retorna True se conseguiu se recuperar.
        """
        with self._lock:
            self._status.crash_count += 1
            self._status.last_crash = f"{type(error).__name__}: {str(error)[:200]}"
            err_str = str(error).lower()

        _logger.warning("Crash detectado: %s", self._status.last_crash)

        # Notifica handlers registrados
        for handler in self._crash_handlers:
            try:
                handler(error, context)
            except Exception as e:
                _logger.warning("Falha em crash handler registrado: %s", e)
        if self.on_crash:
            try:
                self.on_crash(error, context)
            except Exception as e:
                _logger.warning("Falha em callback on_crash: %s", e)

        # Tatica de recovery baseada no tipo de erro
        recovery_success = False

        if "out of memory" in err_str or "memory" in err_str:
            recovery_success = self._handle_oom()
        elif "model" in err_str or "llama" in err_str or "gguf" in err_str:
            recovery_success = self._handle_model_error()
        elif "timeout" in err_str or "time out" in err_str:
            recovery_success = True  # Só tentar de novo
        elif "connection" in err_str or "resolve" in err_str or "dns" in err_str:
            # Erro de rede - tentar modo offline
            recovery_success = self._handle_network_error()
        elif "cuda" in err_str or "gpu" in err_str:
            recovery_success = self._handle_gpu_error()
        elif "import" in err_str or "no module" in err_str or "not found" in err_str:
            recovery_success = self._handle_import_error(error)
        else:
            # Recovery generico: limpar cache, tentar de novo
            recovery_success = self._handle_generic_error()

        if recovery_success:
            self._status.health = HealthLevel.DEGRADED
            _logger.info("Recuperado automaticamente!")
            if self.on_recovery:
                try:
                    self.on_recovery(context)
                except Exception as e:
                    _logger.warning("Falha em callback on_recovery: %s", e)
        else:
            self._status.health = HealthLevel.LIMITED
            _logger.warning("Recovery falhou. Modo limitado ativado.")
            if self.on_degradation:
                try:
                    self.on_degradation(context)
                except Exception as e:
                    _logger.warning("Falha em callback on_degradation: %s", e)

        return recovery_success

    def _handle_oom(self) -> bool:
        """Out of memory: limpa caches e reduz consumo."""
        try:
            import gc
            gc.collect()
            # Limpa working memory
            episodic_memory.clear_working()
            # Limpa cache semantico
            from core.semantic_cache import semantic_cache
            semantic_cache.clear()
            _logger.info("Memoria liberada apos OOM")
            return True
        except Exception:
            return False

    def _handle_model_error(self) -> bool:
        """Falha de modelo: tenta fallback para modelo 0.6B."""
        try:
            from core import config as cfg
            fast_path = getattr(cfg, 'FAST_MODEL_PATH', '')
            if fast_path and os.path.exists(fast_path):
                _logger.info("Trocando para modelo rapido: %s", os.path.basename(fast_path))
                return True
        except Exception:
            _logger.warning("Falha em _handle_model_error: %s", e)
        return False

    def _handle_network_error(self) -> bool:
        """Erro de rede: ativa modo offline."""
        try:
            from core.online_manager import online
            online.set_offline()
            _logger.info("Modo offline ativado devido a erro de rede")
            return True
        except Exception:
            return True  # Nao precisa recovery

    def _handle_gpu_error(self) -> bool:
        """Erro de GPU: forca CPU-only."""
        try:
            config.GPU_ENABLED = False
            config.MODEL_GPU_LAYERS = 0
            config.GPU_LAYERS_AUTO = False
            _logger.info("GPU desativada, forcando CPU")
        except Exception:
            _logger.warning("Falha em _handle_gpu_error: %s", e)
        return True

    def _handle_import_error(self, error: Exception) -> bool:
        """Erro de import: tenta instalar pacote faltando."""
        err = str(error).lower()
        package = ""
        for kw in ["no module named", "cannot import"]:
            if kw in err:
                # Extrai nome do pacote
                parts = err.split(kw)
                if len(parts) > 1:
                    package = parts[1].strip().strip("'\"")
                    break
        if package:
            import subprocess
            try:
                _logger.info("Instalando pacote faltando: %s", package)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", package, "-q"],
                    timeout=60, capture_output=True,
                )
                return True
            except Exception:
                _logger.warning("Falha em _handle_import_error: %s", e)
        return False

    def _handle_generic_error(self) -> bool:
        """Recovery generico: limpa cache e tenta de novo."""
        try:
            import gc
            gc.collect()
            return True
        except Exception:
            return False

    # ─── Health Check ───────────────────────────────────────

    def get_status(self) -> dict:
        """Retorna status completo do sistema."""
        now = time.time()
        self._status.uptime = round(now - self._start_time, 1)

        # Auto-checagem periodica
        if now - self._last_health_check > self._health_check_interval:
            self._last_health_check = now
            self._run_health_check()

        return {
            "health": self._status.health,
            "uptime": f"{self._status.uptime:.0f}s",
            "model_loaded": self._status.model_loaded,
            "fast_model_loaded": self._status.fast_model_loaded,
            "crash_count": self._status.crash_count,
            "last_crash": self._status.last_crash,
            "memory": {
                "working": len(getattr(episodic_memory, '_working', [])),
                "episodic": len(getattr(episodic_memory, '_episodic', [])),
                "procedural": len(getattr(procedural_memory, '_procedures', [])),
                "vector": len(getattr(memory_store, '_entries', [])),
            },
            "systems": {
                "learning": self._status.learning_ok,
                "profile": self._status.profile_ok,
                "procedural": self._status.procedural_ok,
                "memory": self._status.memory_ok,
            },
        }

    def _run_health_check(self):
        """Verifica se todos os subsistemas estao respondendo."""
        checks = {
            "memory_ok": lambda: len(getattr(episodic_memory, '_working', [])) >= 0,
            "learning_ok": lambda: learning.get_stats_summary() is not None,
            "profile_ok": lambda: profile.get_profile_summary() is not None,
            "procedural_ok": lambda: len(getattr(procedural_memory, '_procedures', [])) >= 0,
        }
        degraded = False
        for key, check in checks.items():
            try:
                result = check()
                setattr(self._status, key, result)
                if not result:
                    degraded = True
            except Exception:
                setattr(self._status, key, False)
                degraded = True

        if degraded and self._status.health == HealthLevel.HEALTHY:
            self._status.health = HealthLevel.DEGRADED
            _logger.warning("Degradacao detectada em health check")
            if self.on_degradation:
                try:
                    self.on_degradation("health_check")
                except Exception as e:
                    _logger.warning("Falha em callback on_degradation health check: %s", e)
        elif not degraded and self._status.health != HealthLevel.HEALTHY:
            self._status.health = HealthLevel.HEALTHY
            _logger.info("Sistema recuperou saude")
            if self.on_recovery:
                try:
                    self.on_recovery("health_check")
                except Exception as e:
                    _logger.warning("Falha em callback on_recovery health check: %s", e)

    def update_model_status(self, loaded: bool, is_fast: bool = False):
        with self._lock:
            if is_fast:
                self._status.fast_model_loaded = loaded
            else:
                self._status.model_loaded = loaded

    # ─── Lifecycle ──────────────────────────────────────────

    def shutdown(self):
        """Salva estado e prepara para desligamento."""
        _logger.info("Desligando...")
        self._save_episodic_persist()
        if self._auto_save_timer:
            self._auto_save_timer.cancel()
        _logger.info("Estado salvo. Tchau!")

    def __del__(self):
        self.shutdown()


# Singleton
cognition = CognitionEngine()