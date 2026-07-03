"""
Human-in-the-Loop Checkpoints
Pontos de verificação humana para controle e segurança de agentes de IA.
"""
import os
import time
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import uuid

logger = logging.getLogger(__name__)


class CheckpointType(Enum):
    """Tipos de checkpoint."""
    APPROVAL = "approval"  # Aprovação humana necessária
    REVIEW = "review"  # Revisão de código/resultado
    DECISION = "decision"  # Tomada de decisão
    EMERGENCY = "emergency"  # Parada de emergência
    PROGRESS = "progress"  # Atualização de progresso
    FEEDBACK = "feedback"  # Feedback do usuário


class CheckpointStatus(Enum):
    """Status do checkpoint."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


@dataclass
class CheckpointConfig:
    """Configuração de checkpoints."""
    enabled: bool = True
    require_approval_for: List[str] = field(default_factory=lambda: [
        "code_execution",
        "file_modification",
        "api_call",
        "external_request",
    ])
    auto_approve_after_seconds: int = 300  # 5 minutos
    max_pending_checkpoints: int = 10
    notify_on_checkpoint: bool = True
    allow_batch_approval: bool = True


@dataclass
class Checkpoint:
    """Checkpoint de aprovação."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: CheckpointType = CheckpointType.APPROVAL
    status: CheckpointStatus = CheckpointStatus.PENDING
    agent_id: str = ""
    action: str = ""
    description: str = ""
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    approved_by: str = ""
    rejection_reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class CheckpointManager:
    """Gerenciador de checkpoints."""
    
    def __init__(self, config: CheckpointConfig = None):
        self.config = config or CheckpointConfig()
        self._lock = threading.RLock()
        
        self._checkpoints: Dict[str, Checkpoint] = {}
        self._callbacks: Dict[str, List[Callable]] = {}
        self._approval_handlers: Dict[str, Callable] = {}
        
        logger.info("Checkpoint Manager inicializado (enabled: %s)", self.config.enabled)
    
    def create_checkpoint(self, agent_id: str, action: str, description: str,
                         checkpoint_type: CheckpointType = CheckpointType.APPROVAL,
                         context: Dict[str, Any] = None,
                         callback: Callable = None) -> Optional[Checkpoint]:
        """Cria um novo checkpoint."""
        if not self.config.enabled:
            return None
        
        with self._lock:
            pending_count = sum(
                1 for cp in self._checkpoints.values()
                if cp.status == CheckpointStatus.PENDING
            )
            
            if pending_count >= self.config.max_pending_checkpoints:
                logger.warning("Máximo de checkpoints pendentes atingido")
                return None
            
            checkpoint = Checkpoint(
                type=checkpoint_type,
                agent_id=agent_id,
                action=action,
                description=description,
                context=context or {},
            )
            
            if self.config.auto_approve_after_seconds > 0:
                checkpoint.expires_at = time.time() + self.config.auto_approve_after_seconds
            
            self._checkpoints[checkpoint.id] = checkpoint
            
            if callback:
                if checkpoint.id not in self._callbacks:
                    self._callbacks[checkpoint.id] = []
                self._callbacks[checkpoint.id].append(callback)
            
            logger.info(
                "Checkpoint criado: %s (agente: %s, ação: %s)",
                checkpoint.id, agent_id, action
            )
            
            return checkpoint
    
    def approve_checkpoint(self, checkpoint_id: str, approved_by: str = "user",
                          metadata: Dict[str, Any] = None) -> bool:
        """Aprova um checkpoint."""
        with self._lock:
            checkpoint = self._checkpoints.get(checkpoint_id)
            if not checkpoint or checkpoint.status != CheckpointStatus.PENDING:
                return False
            
            checkpoint.status = CheckpointStatus.APPROVED
            checkpoint.approved_by = approved_by
            checkpoint.updated_at = time.time()
            if metadata:
                checkpoint.metadata.update(metadata)
            
            self._notify_callbacks(checkpoint_id, "approved", checkpoint)
            
            logger.info("Checkpoint aprovado: %s (por: %s)", checkpoint_id, approved_by)
            return True
    
    def reject_checkpoint(self, checkpoint_id: str, reason: str = "",
                         rejected_by: str = "user") -> bool:
        """Rejeita um checkpoint."""
        with self._lock:
            checkpoint = self._checkpoints.get(checkpoint_id)
            if not checkpoint or checkpoint.status != CheckpointStatus.PENDING:
                return False
            
            checkpoint.status = CheckpointStatus.REJECTED
            checkpoint.rejection_reason = reason
            checkpoint.updated_at = time.time()
            
            self._notify_callbacks(checkpoint_id, "rejected", checkpoint)
            
            logger.info("Checkpoint rejeitado: %s (motivo: %s)", checkpoint_id, reason)
            return True
    
    def cancel_checkpoint(self, checkpoint_id: str) -> bool:
        """Cancela um checkpoint."""
        with self._lock:
            checkpoint = self._checkpoints.get(checkpoint_id)
            if not checkpoint or checkpoint.status != CheckpointStatus.PENDING:
                return False
            
            checkpoint.status = CheckpointStatus.CANCELLED
            checkpoint.updated_at = time.time()
            
            self._notify_callbacks(checkpoint_id, "cancelled", checkpoint)
            
            logger.info("Checkpoint cancelado: %s", checkpoint_id)
            return True
    
    def check_expired_checkpoints(self):
        """Verifica e expira checkpoints antigos."""
        with self._lock:
            current_time = time.time()
            
            for checkpoint in self._checkpoints.values():
                if (checkpoint.status == CheckpointStatus.PENDING and 
                    checkpoint.expires_at > 0 and 
                    current_time > checkpoint.expires_at):
                    
                    checkpoint.status = CheckpointStatus.EXPIRED
                    checkpoint.updated_at = current_time
                    
                    self._notify_callbacks(checkpoint.id, "expired", checkpoint)
                    
                    logger.info("Checkpoint expirado: %s", checkpoint.id)
    
    def wait_for_approval(self, checkpoint_id: str, timeout: float = 300.0) -> bool:
        """Espera por aprovação de um checkpoint."""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            checkpoint = self._checkpoints.get(checkpoint_id)
            if not checkpoint:
                return False
            
            if checkpoint.status == CheckpointStatus.APPROVED:
                return True
            elif checkpoint.status in (CheckpointStatus.REJECTED, CheckpointStatus.EXPIRED, 
                                      CheckpointStatus.CANCELLED):
                return False
            
            time.sleep(0.1)
        
        return False
    
    def batch_approve(self, checkpoint_ids: List[str], approved_by: str = "user") -> int:
        """Aprova múltiplos checkpoints."""
        approved_count = 0
        
        for checkpoint_id in checkpoint_ids:
            if self.approve_checkpoint(checkpoint_id, approved_by):
                approved_count += 1
        
        return approved_count
    
    def get_pending_checkpoints(self) -> List[Checkpoint]:
        """Retorna checkpoints pendentes."""
        with self._lock:
            return [
                cp for cp in self._checkpoints.values()
                if cp.status == CheckpointStatus.PENDING
            ]
    
    def get_checkpoint(self, checkpoint_id: str) -> Optional[Checkpoint]:
        """Obtém um checkpoint pelo ID."""
        with self._lock:
            return self._checkpoints.get(checkpoint_id)
    
    def get_checkpoints_by_agent(self, agent_id: str) -> List[Checkpoint]:
        """Obtém checkpoints de um agente específico."""
        with self._lock:
            return [
                cp for cp in self._checkpoints.values()
                if cp.agent_id == agent_id
            ]
    
    def _notify_callbacks(self, checkpoint_id: str, event: str, checkpoint: Checkpoint):
        """Notifica callbacks registrados."""
        callbacks = self._callbacks.get(checkpoint_id, [])
        for callback in callbacks:
            try:
                callback(checkpoint_id, event, checkpoint)
            except Exception as e:
                logger.error("Erro ao notificar callback: %s", str(e))
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas dos checkpoints."""
        with self._lock:
            status_counts = {}
            for cp in self._checkpoints.values():
                status = cp.status.value
                status_counts[status] = status_counts.get(status, 0) + 1
            
            type_counts = {}
            for cp in self._checkpoints.values():
                cp_type = cp.type.value
                type_counts[cp_type] = type_counts.get(cp_type, 0) + 1
            
            return {
                "total_checkpoints": len(self._checkpoints),
                "by_status": status_counts,
                "by_type": type_counts,
                "pending_count": status_counts.get("pending", 0),
                "approved_count": status_counts.get("approved", 0),
                "rejected_count": status_counts.get("rejected", 0),
            }


class HumanLoopManager:
    """Gerenciador de alto nível para loops humanos."""
    
    def __init__(self, checkpoint_manager: CheckpointManager = None) -> None:
        self.checkpoint_manager = checkpoint_manager or CheckpointManager()
        self._lock = threading.RLock()
        
        self._active_loops: Dict[str, Dict[str, Any]] = {}
        
        logger.info("Human Loop Manager inicializado")
    
    def request_approval(self, agent_id: str, action: str, description: str,
                        context: Dict[str, Any] = None) -> Optional[str]:
        """Solicita aprovação humana."""
        checkpoint = self.checkpoint_manager.create_checkpoint(
            agent_id=agent_id,
            action=action,
            description=description,
            checkpoint_type=CheckpointType.APPROVAL,
            context=context,
        )
        
        if checkpoint:
            return checkpoint.id
        return None
    
    def wait_for_approval(self, checkpoint_id: str, timeout: float = 300.0) -> bool:
        """Espera por aprovação."""
        return self.checkpoint_manager.wait_for_approval(checkpoint_id, timeout)
    
    def approve(self, checkpoint_id: str, approved_by: str = "user") -> bool:
        """Aprova um checkpoint."""
        return self.checkpoint_manager.approve_checkpoint(checkpoint_id, approved_by)
    
    def reject(self, checkpoint_id: str, reason: str = "", rejected_by: str = "user") -> bool:
        """Rejeita um checkpoint."""
        return self.checkpoint_manager.reject_checkpoint(checkpoint_id, reason, rejected_by)
    
    def get_pending_count(self) -> int:
        """Retorna número de checkpoints pendentes."""
        return len(self.checkpoint_manager.get_pending_checkpoints())
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do gerenciador."""
        return {
            "checkpoint_manager": self.checkpoint_manager.get_statistics(),
            "active_loops": len(self._active_loops),
        }


checkpoint_config = CheckpointConfig()
checkpoint_manager = CheckpointManager(checkpoint_config)
human_loop_manager = HumanLoopManager(checkpoint_manager)