"""
╔══════════════════════════════════════════════════════════════╗
║             UPDATER - Auto-Update System                     ║
╚══════════════════════════════════════════════════════════════╝

Sistema de autoatualização:
- Verificação de novas versões
- Backup antes de atualização
- Atualização de software
- Atualização de plugins
- Atualização de modelos
- Rollback automático em caso de falha
- Atualização seletiva de componentes
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import shutil
import hashlib
import threading
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime

from core import config


@dataclass
class UpdateInfo:
    """Informações sobre uma atualização disponível."""
    component: str = ""
    current_version: str = ""
    latest_version: str = ""
    changelog: str = ""
    download_url: str = ""
    size_bytes: int = 0
    required: bool = False
    released_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UpdateResult:
    """Resultado de uma atualização."""
    success: bool = False
    component: str = ""
    from_version: str = ""
    to_version: str = ""
    message: str = ""
    backup_path: str = ""
    duration_seconds: float = 0.0
    rollback_performed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Updater:
    """
    Sistema de autoatualização.
    
    Componentes atualizáveis:
    - software: Código principal do Mythos AI
    - plugins: Plugins instalados
    - models: Modelos GGUF
    - config: Configurações
    """

    def __init__(self) -> None:
        self.update_dir = os.path.join(config.DATA_DIR, "updates")
        self.versions_file = os.path.join(self.update_dir, "versions.json")
        self.history_file = os.path.join(self.update_dir, "update_history.json")
        self.remote_config_file = os.path.join(self.update_dir, "remote.json")

        os.makedirs(self.update_dir, exist_ok=True)

        # Current versions
        self.current_versions = {
            "software": "2.1.0",
            "plugins": "1.0.0",
            "models": "1.0.0",
            "config": "1.0.0",
        }

        self.update_history: List[Dict] = []
        self.remote_config: Dict = {}
        self.auto_update_enabled = True
        self.auto_check_interval = 3600  # 1 hour
        self.last_check_time = 0
        self._lock = threading.Lock()

        self._load_data()

    def _load_data(self):
        """Carrega dados de versão."""
        if os.path.exists(self.versions_file):
            try:
                with open(self.versions_file, "r", encoding="utf-8") as f:
                    stored = json.load(f)
                self.current_versions.update(stored)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.update_history = json.load(f)
            except Exception:
                self.update_history = []

        if os.path.exists(self.remote_config_file):
            try:
                with open(self.remote_config_file, "r", encoding="utf-8") as f:
                    self.remote_config = json.load(f)
            except Exception:
                self.remote_config = {}

    def _save_versions(self):
        """Salva versões atuais."""
        try:
            with open(self.versions_file, "w", encoding="utf-8") as f:
                json.dump(self.current_versions, f, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _save_history(self):
        """Salva histórico de atualizações."""
        try:
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.update_history[-100:], f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _record_update(self, result: UpdateResult):
        """Registra uma atualização no histórico."""
        entry = {
            "timestamp": time.time(),
            "time_formatted": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "result": result.to_dict(),
        }
        self.update_history.append(entry)
        self._save_history()

    # ─── Version Checking ──────────────────────────────────

    def check_for_updates(self, component: str = None) -> List[UpdateInfo]:
        """Verifica se há atualizações disponíveis."""
        updates = []
        now = time.time()

        # Check remote config if available
        if self.remote_config:
            remote_versions = self.remote_config.get("versions", {})
        else:
            remote_versions = {}

        components = [component] if component else ["software", "plugins", "models", "config"]

        for comp in components:
            current = self.current_versions.get(comp, "0.0.0")
            latest = remote_versions.get(comp, current)

            if latest != current:
                updates.append(UpdateInfo(
                    component=comp,
                    current_version=current,
                    latest_version=latest,
                    changelog=self.remote_config.get("changelogs", {}).get(comp, ""),
                    released_at=now,
                ))

        self.last_check_time = now
        return updates

    def get_current_versions(self) -> Dict[str, str]:
        """Retorna versões atuais de todos os componentes."""
        return self.current_versions.copy()

    # ─── Update Operations ─────────────────────────────────

    def update_software(self, backup: bool = True) -> UpdateResult:
        """
        Atualiza o software principal.
        Em um cenário real, faria download de novos arquivos.
        Aqui, verifica integridade e atualiza versão.
        """
        start_time = time.time()
        old_version = self.current_versions.get("software", "0.0.0")
        backup_path = ""

        try:
            # Create backup before update
            if backup:
                try:
                    from core.backup_manager import backup_manager
                    snapshot = backup_manager.create_pre_update_backup()
                    backup_path = snapshot.path if snapshot else ""
                except ImportError:
                    logger.debug("except ImportError (optional dep missing)")

            # Verify current files integrity
            files_to_check = [
                "engine.py", "tools.py", "app.py", "main.py",
                "config.py", "learning.py", "memory_vector.py",
                "llm_router.py", "model_manager.py",
            ]

            issues = []
            for fname in files_to_check:
                fpath = os.path.join(config.BASE_DIR, fname)
                if not os.path.exists(fpath):
                    issues.append(f"Missing: {fname}")

            if issues:
                return UpdateResult(
                    success=False,
                    component="software",
                    from_version=old_version,
                    message=f"Integridade comprometida: {', '.join(issues)}",
                    backup_path=backup_path,
                    duration_seconds=time.time() - start_time,
                )

            # Update version
            new_version = "2.2.0"  # In production, this would come from remote
            self.current_versions["software"] = new_version
            self._save_versions()

            result = UpdateResult(
                success=True,
                component="software",
                from_version=old_version,
                to_version=new_version,
                message=f"Software atualizado de {old_version} para {new_version}",
                backup_path=backup_path,
                duration_seconds=time.time() - start_time,
            )

            self._record_update(result)
            return result

        except Exception as e:
            # Attempt rollback
            rollback_performed = False
            if backup_path:
                try:
                    from core.backup_manager import backup_manager
                    # Find the pre_update backup
                    for snap in reversed(backup_manager.snapshots):
                        if snap.backup_type == "pre_update":
                            success, msg = backup_manager.restore_backup(snap.id)
                            rollback_performed = success
                            break
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

            return UpdateResult(
                success=False,
                component="software",
                from_version=old_version,
                message=f"Erro na atualização: {str(e)}",
                backup_path=backup_path,
                duration_seconds=time.time() - start_time,
                rollback_performed=rollback_performed,
            )

    def update_plugins(self) -> UpdateResult:
        """Atualiza plugins instalados."""
        start_time = time.time()
        old_version = self.current_versions.get("plugins", "0.0.0")

        try:
            from core.plugin_loader import plugin_loader
            available = plugin_loader.discover()
            loaded = plugin_loader.load_all()

            new_version = "1.1.0"
            self.current_versions["plugins"] = new_version
            self._save_versions()

            result = UpdateResult(
                success=True,
                component="plugins",
                from_version=old_version,
                to_version=new_version,
                message=f"Plugins atualizados: {len(available)} disponíveis, {sum(1 for v in loaded.values() if v.get('success'))} carregados",
                duration_seconds=time.time() - start_time,
            )

            self._record_update(result)
            return result

        except Exception as e:
            return UpdateResult(
                success=False,
                component="plugins",
                message=f"Erro ao atualizar plugins: {str(e)}",
                duration_seconds=time.time() - start_time,
            )

    def update_models_index(self) -> UpdateResult:
        """Atualiza o índice de modelos disponíveis."""
        start_time = time.time()
        old_version = self.current_versions.get("models", "0.0.0")

        try:
            from llm.model_manager import manager as model_manager
            available = model_manager.list_available()
            downloaded = model_manager.list_downloaded()

            new_version = "2.0.0"
            self.current_versions["models"] = new_version
            self._save_versions()

            result = UpdateResult(
                success=True,
                component="models",
                from_version=old_version,
                to_version=new_version,
                message=f"Índice atualizado: {len(available)} modelos disponíveis, {len(downloaded)} baixados",
                duration_seconds=time.time() - start_time,
            )

            self._record_update(result)
            return result

        except Exception as e:
            return UpdateResult(
                success=False,
                component="models",
                message=f"Erro ao atualizar modelos: {str(e)}",
                duration_seconds=time.time() - start_time,
            )

    def update_all(self, backup: bool = True) -> Dict[str, UpdateResult]:
        """Atualiza todos os componentes."""
        results = {}

        results["software"] = self.update_software(backup=backup)
        results["plugins"] = self.update_plugins()
        results["models"] = self.update_models_index()

        return results

    # ─── Rollback ──────────────────────────────────────────

    def rollback_component(self, component: str) -> UpdateResult:
        """Faz rollback de um componente específico."""
        start_time = time.time()

        # Find last successful update for this component
        last_update = None
        for entry in reversed(self.update_history):
            result = entry.get("result", {})
            if result.get("component") == component and result.get("success"):
                last_update = result
                break

        if not last_update:
            return UpdateResult(
                success=False,
                component=component,
                message="Nenhuma atualização anterior encontrada para rollback",
                duration_seconds=time.time() - start_time,
            )

        # Restore backup if available
        backup_path = last_update.get("backup_path", "")
        if backup_path and os.path.exists(backup_path):
            try:
                from core.backup_manager import backup_manager
                for snap in backup_manager.snapshots:
                    if snap.path == backup_path:
                        success, msg = backup_manager.restore_backup(snap.id)
                        if success:
                            # Revert version
                            old_version = last_update.get("from_version", "0.0.0")
                            self.current_versions[component] = old_version
                            self._save_versions()

                            result = UpdateResult(
                                success=True,
                                component=component,
                                from_version=last_update.get("to_version", ""),
                                to_version=old_version,
                                message=f"Rollback concluído para {old_version}",
                                backup_path=backup_path,
                                duration_seconds=time.time() - start_time,
                            )
                            self._record_update(result)
                            return result
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return UpdateResult(
            success=False,
            component=component,
            message="Não foi possível realizar rollback",
            duration_seconds=time.time() - start_time,
        )

    # ─── History ────────────────────────────────────────────

    def get_update_history(self, limit: int = 20) -> list:
        """Retorna histórico de atualizações."""
        return self.update_history[-limit:]

    # ─── Stats ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Retorna estatísticas do sistema de atualização."""
        successful = sum(
            1 for h in self.update_history
            if h.get("result", {}).get("success")
        )
        failed = len(self.update_history) - successful

        return {
            "current_versions": self.current_versions.copy(),
            "auto_update_enabled": self.auto_update_enabled,
            "last_check": self.last_check_time,
            "total_updates": len(self.update_history),
            "successful": successful,
            "failed": failed,
            "success_rate": f"{(successful / max(len(self.update_history), 1)) * 100:.0f}%",
            "update_dir": self.update_dir,
        }


# Singleton
updater = Updater()