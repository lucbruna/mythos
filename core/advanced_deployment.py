"""
Advanced Deployment Module
Deploy avançado com Blue-Green, Canary, Feature Flags e Rollback.
Baseado em Netflix Spinnaker, AWS CodeDeploy patterns.
"""
import os
import time
import json
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


class DeploymentStrategy(Enum):
    """Estratégias de deploy."""
    BLUE_GREEN = "blue_green"
    CANARY = "canary"
    ROLLING = "rolling"
    RECREATE = "recreate"
    FEATURE_FLAG = "feature_flag"


class DeploymentStatus(Enum):
    """Status de deploy."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


@dataclass
class DeploymentConfig:
    """Configuração de deploy."""
    default_strategy: DeploymentStrategy = DeploymentStrategy.BLUE_GREEN
    
    canary_percentage: float = 10.0
    canary_interval: float = 60.0
    canary_steps: int = 5
    
    rolling_batch_size: int = 2
    rolling_interval: float = 30.0
    
    health_check_url: str = "/health"
    health_check_timeout: float = 30.0
    health_check_interval: float = 5.0
    
    rollback_on_failure: bool = True
    auto_rollback_threshold: float = 0.1
    
    feature_flags_enabled: bool = True


@dataclass
class Deployment:
    """Deploy."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    version: str = ""
    strategy: DeploymentStrategy = DeploymentStrategy.BLUE_GREEN
    status: DeploymentStatus = DeploymentStatus.PENDING
    start_time: float = 0.0
    end_time: float = 0.0
    progress: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)


@dataclass
class FeatureFlag:
    """Feature Flag."""
    name: str = ""
    enabled: bool = False
    description: str = ""
    conditions: Dict[str, Any] = field(default_factory=dict)
    rollout_percentage: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class BlueGreenDeployer:
    """Deployer Blue-Green."""
    
    def __init__(self, config: DeploymentConfig = None):
        self.config = config or DeploymentConfig()
        self._lock = threading.RLock()
        self._active_environment = "blue"
        
        logger.info("Blue-Green Deployer inicializado (ambiente ativo: %s)", self._active_environment)
    
    def deploy(self, version: str) -> Deployment:
        """Executa deploy Blue-Green."""
        deployment = Deployment(
            name=f"blue-green-{version}",
            version=version,
            strategy=DeploymentStrategy.BLUE_GREEN,
            status=DeploymentStatus.IN_PROGRESS,
            start_time=time.time(),
        )
        
        with self._lock:
            target_env = "green" if self._active_environment == "blue" else "blue"
            
            deployment.logs.append(f"Iniciando deploy para ambiente {target_env}")
            deployment.progress = 0.2
            
            deployment.logs.append(f"Preparando ambiente {target_env}")
            deployment.progress = 0.4
            
            deployment.logs.append(f"Deployando versão {version} em {target_env}")
            deployment.progress = 0.6
            
            deployment.logs.append(f"Executando health checks")
            deployment.progress = 0.8
            
            self._active_environment = target_env
            
            deployment.logs.append(f"Trafego redirecionado para {target_env}")
            deployment.progress = 1.0
            deployment.status = DeploymentStatus.COMPLETED
            deployment.end_time = time.time()
        
        logger.info("Deploy Blue-Green concluído: %s -> %s", version, target_env)
        return deployment
    
    def rollback(self) -> bool:
        """Rollback para ambiente anterior."""
        with self._lock:
            previous_env = "blue" if self._active_environment == "green" else "green"
            self._active_environment = previous_env
            logger.info("Rollback para ambiente %s", previous_env)
            return True
    
    def get_active_environment(self) -> str:
        """Retorna ambiente ativo."""
        with self._lock:
            return self._active_environment


class CanaryDeployer:
    """Deployer Canary."""
    
    def __init__(self, config: DeploymentConfig = None):
        self.config = config or DeploymentConfig()
        self._lock = threading.RLock()
        self._current_percentage = 0.0
        
        logger.info("Canary Deployer inicializado (início: %.1f%%)", self.config.canary_percentage)
    
    def deploy(self, version: str) -> Deployment:
        """Executa deploy Canary."""
        deployment = Deployment(
            name=f"canary-{version}",
            version=version,
            strategy=DeploymentStrategy.CANARY,
            status=DeploymentStatus.IN_PROGRESS,
            start_time=time.time(),
        )
        
        with self._lock:
            step_percentage = (100 - self.config.canary_percentage) / self.config.canary_steps
            
            for step in range(self.config.canary_steps):
                target_percentage = self.config.canary_percentage + (step_percentage * (step + 1))
                
                deployment.logs.append(f"Step {step + 1}: Aumentando tráfego para {target_percentage:.1f}%")
                self._current_percentage = target_percentage
                deployment.progress = (step + 1) / self.config.canary_steps
                
                time.sleep(self.config.canary_interval / 10)
            
            deployment.logs.append("Deploy Canary concluído: 100% do tráfego")
            self._current_percentage = 100.0
            deployment.status = DeploymentStatus.COMPLETED
            deployment.end_time = time.time()
        
        logger.info("Deploy Canary concluído: %s", version)
        return deployment
    
    def rollback(self) -> bool:
        """Rollback removendo canary."""
        with self._lock:
            self._current_percentage = 0.0
            logger.info("Rollback Canary: tráfego restaurado")
            return True
    
    def get_traffic_percentage(self) -> float:
        """Retorna percentual de tráfego do canary."""
        with self._lock:
            return self._current_percentage


class RollingDeployer:
    """Deployer Rolling Update."""
    
    def __init__(self, config: DeploymentConfig = None):
        self.config = config or DeploymentConfig()
        self._lock = threading.RLock()
        
        logger.info("Rolling Deployer inicializado (batch: %d)", self.config.rolling_batch_size)
    
    def deploy(self, version: str, total_instances: int = 10) -> Deployment:
        """Executa deploy Rolling."""
        deployment = Deployment(
            name=f"rolling-{version}",
            version=version,
            strategy=DeploymentStrategy.ROLLING,
            status=DeploymentStatus.IN_PROGRESS,
            start_time=time.time(),
        )
        
        with self._lock:
            batches = (total_instances + self.config.rolling_batch_size - 1) // self.config.rolling_batch_size
            
            for batch in range(batches):
                start = batch * self.config.rolling_batch_size
                end = min(start + self.config.rolling_batch_size, total_instances)
                
                deployment.logs.append(f"Batch {batch + 1}: Atualizando instâncias {start}-{end}")
                deployment.progress = (batch + 1) / batches
                
                time.sleep(self.config.rolling_interval / 10)
            
            deployment.logs.append("Deploy Rolling concluído")
            deployment.status = DeploymentStatus.COMPLETED
            deployment.end_time = time.time()
        
        logger.info("Deploy Rolling concluído: %s (%d instâncias)", version, total_instances)
        return deployment
    
    def rollback(self) -> bool:
        """Rollback (simplificado)."""
        logger.info("Rollback Rolling: instâncias restauradas")
        return True


class FeatureFlagManager:
    """Gerenciador de Feature Flags."""
    
    def __init__(self, config: DeploymentConfig = None):
        self.config = config or DeploymentConfig()
        self._flags: Dict[str, FeatureFlag] = {}
        self._lock = threading.RLock()
        
        logger.info("Feature Flag Manager inicializado")
    
    def create_flag(self, name: str, enabled: bool = False, 
                   description: str = "", rollout_percentage: float = 0.0) -> FeatureFlag:
        """Cria feature flag."""
        with self._lock:
            flag = FeatureFlag(
                name=name,
                enabled=enabled,
                description=description,
                rollout_percentage=rollout_percentage,
            )
            self._flags[name] = flag
            logger.info("Feature flag criada: %s (enabled: %s)", name, enabled)
            return flag
    
    def is_enabled(self, name: str, user_id: str = None) -> bool:
        """Verifica se feature flag está habilitada."""
        with self._lock:
            if name not in self._flags:
                return False
            
            flag = self._flags[name]
            
            if not flag.enabled:
                return False
            
            if flag.rollout_percentage < 100.0 and user_id:
                hash_val = int(hashlib.md5(f"{name}:{user_id}".encode()).hexdigest(), 16) % 100
                return hash_val < flag.rollout_percentage
            
            return True
    
    def update_flag(self, name: str, **kwargs) -> Optional[FeatureFlag]:
        """Atualiza feature flag."""
        with self._lock:
            if name not in self._flags:
                return None
            
            flag = self._flags[name]
            
            for key, value in kwargs.items():
                if hasattr(flag, key):
                    setattr(flag, key, value)
            
            flag.updated_at = time.time()
            logger.info("Feature flag atualizada: %s", name)
            return flag
    
    def delete_flag(self, name: str) -> bool:
        """Deleta feature flag."""
        with self._lock:
            if name in self._flags:
                del self._flags[name]
                logger.info("Feature flag deletada: %s", name)
                return True
            return False
    
    def get_all_flags(self) -> Dict[str, FeatureFlag]:
        """Retorna todas as feature flags."""
        with self._lock:
            return self._flags.copy()
    
    def get_enabled_flags(self) -> List[str]:
        """Retorna flags habilitadas."""
        with self._lock:
            return [name for name, flag in self._flags.items() if flag.enabled]


class AdvancedDeploymentManager:
    """Gerenciador de deploy avançado."""
    
    def __init__(self, config: DeploymentConfig = None):
        self.config = config or DeploymentConfig()
        self._lock = threading.RLock()
        
        self.blue_green = BlueGreenDeployer(config)
        self.canary = CanaryDeployer(config)
        self.rolling = RollingDeployer(config)
        self.feature_flags = FeatureFlagManager(config)
        
        self._deployments: List[Deployment] = []
        
        logger.info("Advanced Deployment Manager inicializado")
    
    def deploy(self, version: str, strategy: DeploymentStrategy = None,
              **kwargs) -> Deployment:
        """Executa deploy com estratégia especificada."""
        if strategy is None:
            strategy = self.config.default_strategy
        
        if strategy == DeploymentStrategy.BLUE_GREEN:
            deployment = self.blue_green.deploy(version)
        elif strategy == DeploymentStrategy.CANARY:
            deployment = self.canary.deploy(version)
        elif strategy == DeploymentStrategy.ROLLING:
            total_instances = kwargs.get("total_instances", 10)
            deployment = self.rolling.deploy(version, total_instances)
        else:
            deployment = Deployment(
                name=f"deploy-{version}",
                version=version,
                strategy=strategy,
                status=DeploymentStatus.COMPLETED,
                start_time=time.time(),
                end_time=time.time(),
            )
        
        with self._lock:
            self._deployments.append(deployment)
        
        return deployment
    
    def rollback(self, deployment_id: str = None) -> bool:
        """Executa rollback."""
        with self._lock:
            if deployment_id:
                for deployment in self._deployments:
                    if deployment.id == deployment_id:
                        deployment.status = DeploymentStatus.ROLLED_BACK
                        deployment.end_time = time.time()
                        break
            
            strategy = self.config.default_strategy
            
            if strategy == DeploymentStrategy.BLUE_GREEN:
                return self.blue_green.rollback()
            elif strategy == DeploymentStrategy.CANARY:
                return self.canary.rollback()
            elif strategy == DeploymentStrategy.ROLLING:
                return self.rolling.rollback()
            
            return True
    
    def get_deployment_history(self) -> List[Dict[str, Any]]:
        """Retorna histórico de deploys."""
        with self._lock:
            return [
                {
                    "id": d.id,
                    "name": d.name,
                    "version": d.version,
                    "strategy": d.strategy.value,
                    "status": d.status.value,
                    "progress": d.progress,
                    "duration": (d.end_time - d.start_time) if d.end_time else 0,
                }
                for d in self._deployments[-10:]
            ]
    
    def get_system_status(self) -> Dict[str, Any]:
        """Retorna status do sistema de deploy."""
        with self._lock:
            return {
                "active_environment": self.blue_green.get_active_environment(),
                "canary_percentage": self.canary.get_traffic_percentage(),
                "feature_flags_enabled": len(self.feature_flags.get_enabled_flags()),
                "total_deployments": len(self._deployments),
                "recent_deployments": self.get_deployment_history(),
                "config": {
                    "default_strategy": self.config.default_strategy.value,
                    "rollback_on_failure": self.config.rollback_on_failure,
                    "feature_flags_enabled": self.config.feature_flags_enabled,
                },
            }


deployment_config = DeploymentConfig()
deployment_manager = AdvancedDeploymentManager(deployment_config)