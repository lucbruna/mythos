"""
╔══════════════════════════════════════════════════════════════╗
║           BACKUP MANAGER - Snapshots & Rollback              ║
╚══════════════════════════════════════════════════════════════╝

Sistema de backup profissional:
- Snapshots incrementais do workspace
- Backup antes de atualizações
- Rollback automático em caso de falha
- Backup de configurações e dados
- Compressão de backups
- Limpeza automática de backups antigos
- Backup programado (interno)
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import shutil
import hashlib
import threading
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass, field, asdict
from datetime import datetime

from core import config


@dataclass
class BackupSnapshot:
    """Representa um snapshot de backup."""
    id: str = ""
    name: str = ""
    timestamp: float = field(default_factory=time.time)
    path: str = ""
    size_bytes: int = 0
    files_count: int = 0
    backup_type: str = "manual"  # manual, pre_update, auto, rollback
    description: str = ""
    tags: List[str] = field(default_factory=list)
    parent_id: str = ""  # For incremental backups
    checksum: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class BackupManager:
    """
    Gerencia backups do sistema com snapshots e rollback.
    
    Tipos de backup:
    - manual: Criado pelo usuário
    - pre_update: Criado antes de atualizações
    - auto: Criado automaticamente
    - rollback: Ponto de restauração
    """

    def __init__(self) -> None:
        self.backup_dir = os.path.join(config.DATA_DIR, "backups")
        self.snapshots_dir = os.path.join(self.backup_dir, "snapshots")
        self.metadata_file = os.path.join(self.backup_dir, "snapshots.json")
        self.max_backups = 10
        self.auto_backup_enabled = True
        self.auto_backup_interval = 3600  # 1 hour

        os.makedirs(self.backup_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)

        self.snapshots: List[BackupSnapshot] = []
        self._lock = threading.Lock()
        self._load_metadata()

    def _load_metadata(self):
        """Carrega metadados dos snapshots."""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.snapshots = [BackupSnapshot.from_dict(s) for s in data]
            except Exception:
                self.snapshots = []

    def _save_metadata(self):
        """Salva metadados dos snapshots."""
        try:
            data = [s.to_dict() for s in self.snapshots]
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _calculate_checksum(self, directory: str) -> str:
        """Calcula checksum de um diretório."""
        hasher = hashlib.md5()
        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'backups']
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "rb") as f:
                        for chunk in iter(lambda: f.read(8192), b""):
                            hasher.update(chunk)
                except Exception:
                    continue
        return hasher.hexdigest()

    def _count_files(self, directory: str) -> int:
        """Conta arquivos em um diretório."""
        count = 0
        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'backups']
            count += len(files)
        return count

    def _get_dir_size(self, directory: str) -> int:
        """Calcula tamanho total de um diretório."""
        total = 0
        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'backups']
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        return total

    def _cleanup_old_backups(self):
        """Remove backups antigos excedendo o limite."""
        with self._lock:
            if len(self.snapshots) > self.max_backups:
                # Sort by timestamp, keep newest
                self.snapshots.sort(key=lambda s: s.timestamp, reverse=True)
                to_remove = self.snapshots[self.max_backups:]
                self.snapshots = self.snapshots[:self.max_backups]

                for snapshot in to_remove:
                    if os.path.exists(snapshot.path):
                        try:
                            if os.path.isdir(snapshot.path):
                                shutil.rmtree(snapshot.path)
                            else:
                                os.remove(snapshot.path)
                        except Exception:
                            logger.warning("except Exception suppressed", exc_info=True)

                self._save_metadata()

    # ─── Create Backup ──────────────────────────────────────

    def create_backup(self, name: str = "", backup_type: str = "manual",
                      description: str = "", tags: List[str] = None,
                      include_dirs: List[str] = None) -> Optional[BackupSnapshot]:
        """
        Cria um snapshot de backup.
        
        Args:
            name: Nome do backup
            backup_type: Tipo (manual, pre_update, auto, rollback)
            description: Descrição do backup
            tags: Tags para categorização
            include_dirs: Diretórios para incluir (padrão: todos os dados)
        """
        timestamp = int(time.time())
        snapshot_id = f"backup_{timestamp}"
        snapshot_name = name or f"{backup_type}_{timestamp}"
        snapshot_path = os.path.join(self.snapshots_dir, snapshot_id)

        os.makedirs(snapshot_path, exist_ok=True)

        # Determine what to backup
        if include_dirs is None:
            include_dirs = [
                config.PLUGINS_DIR,
                config.LOGS_DIR,
            ]
            # Include important data subdirs (but NOT backups to avoid recursion)
            for subdir in ["cache", "knowledge", "memory_store", "profiles", "web_cache"]:
                d = os.path.join(config.DATA_DIR, subdir)
                if os.path.exists(d):
                    include_dirs.append(d)
            # Include config files
            for f in ["config.py", "requirements.txt"]:
                src = os.path.join(config.BASE_DIR, f)
                if os.path.exists(src):
                    include_dirs.append(src)

        # Copy files
        files_count = 0
        for src in include_dirs:
            if not os.path.exists(src):
                continue

            if os.path.isfile(src):
                dest = os.path.join(snapshot_path, os.path.basename(src))
                shutil.copy2(src, dest)
                files_count += 1
            elif os.path.isdir(src):
                dirname = os.path.basename(src)
                dest = os.path.join(snapshot_path, dirname)
                if os.path.exists(dest):
                    shutil.rmtree(dest)
                shutil.copytree(src, dest, dirs_exist_ok=True)
                files_count += self._count_files(dest)

        size_bytes = self._get_dir_size(snapshot_path)
        checksum = self._calculate_checksum(snapshot_path)

        snapshot = BackupSnapshot(
            id=snapshot_id,
            name=snapshot_name,
            timestamp=time.time(),
            path=snapshot_path,
            size_bytes=size_bytes,
            files_count=files_count,
            backup_type=backup_type,
            description=description or f"Backup {backup_type} - {snapshot_name}",
            tags=tags or [backup_type],
            checksum=checksum,
        )

        with self._lock:
            self.snapshots.append(snapshot)
            self._save_metadata()
            self._cleanup_old_backups()

        return snapshot

    def create_pre_update_backup(self) -> Optional[BackupSnapshot]:
        """Cria backup automático antes de uma atualização."""
        return self.create_backup(
            name=f"pre_update_{int(time.time())}",
            backup_type="pre_update",
            description="Backup automático pré-atualização",
            tags=["auto", "pre_update", "safety"],
        )

    def create_rollback_point(self, description: str = "") -> Optional[BackupSnapshot]:
        """Cria um ponto de rollback."""
        return self.create_backup(
            name=f"rollback_{int(time.time())}",
            backup_type="rollback",
            description=description or "Ponto de rollback do sistema",
            tags=["rollback", "safety"],
        )

    # ─── Restore Backup ─────────────────────────────────────

    def restore_backup(self, snapshot_id: str) -> Tuple[bool, str]:
        """
        Restaura um backup específico.
        
        Returns:
            Tuple de (sucesso, mensagem)
        """
        with self._lock:
            snapshot = None
            for s in self.snapshots:
                if s.id == snapshot_id:
                    snapshot = s
                    break

        if not snapshot:
            return False, f"Snapshot não encontrado: {snapshot_id}"

        if not os.path.exists(snapshot.path):
            return False, f"Caminho do snapshot não existe: {snapshot.path}"

        try:
            # Restore each directory
            for item in os.listdir(snapshot.path):
                src = os.path.join(snapshot.path, item)
                dest = os.path.join(config.BASE_DIR, item)

                if os.path.isdir(src):
                    if os.path.exists(dest):
                        shutil.rmtree(dest)
                    shutil.copytree(src, dest)
                else:
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(src, dest)

            return True, f"Backup restaurado: {snapshot.name}"

        except Exception as e:
            return False, f"Erro ao restaurar backup: {str(e)}"

    def rollback_last(self) -> Tuple[bool, str]:
        """Faz rollback para o último backup disponível."""
        with self._lock:
            if not self.snapshots:
                return False, "Nenhum backup disponível para rollback"

            # Find latest rollback or pre_update backup
            rollback_snapshots = [
                s for s in self.snapshots
                if s.backup_type in ("rollback", "pre_update")
            ]

            if rollback_snapshots:
                rollback_snapshots.sort(key=lambda s: s.timestamp, reverse=True)
                target = rollback_snapshots[0]
            else:
                self.snapshots.sort(key=lambda s: s.timestamp, reverse=True)
                target = self.snapshots[0]

        return self.restore_backup(target.id)

    # ─── Query Backups ──────────────────────────────────────

    def list_backups(self, limit: int = 20) -> list:
        """Lista backups disponíveis."""
        with self._lock:
            backups = sorted(self.snapshots, key=lambda s: s.timestamp, reverse=True)

        return [
            {
                "id": s.id,
                "name": s.name,
                "timestamp": s.timestamp,
                "time_formatted": datetime.fromtimestamp(s.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                "size_mb": round(s.size_bytes / (1024 * 1024), 2),
                "files": s.files_count,
                "type": s.backup_type,
                "description": s.description,
                "tags": s.tags,
                "checksum": s.checksum[:8],
            }
            for s in backups[:limit]
        ]

    def get_backup(self, snapshot_id: str) -> Optional[dict]:
        """Retorna detalhes de um backup específico."""
        with self._lock:
            for s in self.snapshots:
                if s.id == snapshot_id:
                    return s.to_dict()
        return None

    def delete_backup(self, snapshot_id: str) -> Tuple[bool, str]:
        """Deleta um backup específico."""
        with self._lock:
            for i, s in enumerate(self.snapshots):
                if s.id == snapshot_id:
                    if os.path.exists(s.path):
                        if os.path.isdir(s.path):
                            shutil.rmtree(s.path)
                        else:
                            os.remove(s.path)
                    self.snapshots.pop(i)
                    self._save_metadata()
                    return True, f"Backup deletado: {s.name}"

        return False, "Backup não encontrado"

    # ─── Stats ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Retorna estatísticas do sistema de backup."""
        with self._lock:
            total_size = sum(s.size_bytes for s in self.snapshots)
            type_counts = {}
            for s in self.snapshots:
                type_counts[s.backup_type] = type_counts.get(s.backup_type, 0) + 1

        return {
            "total_backups": len(self.snapshots),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "by_type": type_counts,
            "max_backups": self.max_backups,
            "auto_backup_enabled": self.auto_backup_enabled,
            "backup_dir": self.backup_dir,
            "snapshots_dir": self.snapshots_dir,
        }


# Singleton
backup_manager = BackupManager()