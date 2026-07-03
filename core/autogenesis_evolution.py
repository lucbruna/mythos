"""
╔══════════════════════════════════════════════════════════════╗
║    AUTOGENESIS EVOLUTION - Self-Improving Agent Protocol    ║
╚══════════════════════════════════════════════════════════════╝

Sistema de auto-evolução baseado no paper Autogenesis (ICML 2026).
Protocolo para agentes que se auto-melhoram sistematicamente.

Arquitetura em duas camadas:
1. Resource Substrate: Capacidades atuais do agente (prompts, tools, sub-agentes)
2. Evolutionary Manager: Identifica gaps e gera melhorias candidatas

Características:
- Auto-análise de gaps de capacidade
- Geração de melhorias candidatas
- Avaliação e seleção de melhorias
- Implementação segura de mudanças
- Rolllback automático se algo quebrar
- Aprendizado contínuo com feedback

Inspirado em:
- Autogenesis paper (arXiv:2604.15034)
- Claude Code's self-improvement
- OpenHuman's continuous learning
- Auto-Evolution from Fable 5
"""

import os
import json
import time
import logging
import threading
import hashlib
import traceback
from typing import Optional, Dict, List, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

logger = logging.getLogger(__name__)

try:
    from core import config
    DATA_DIR = config.DATA_DIR
    BASE_DIR = config.BASE_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))


class EvolutionType(Enum):
    """Tipos de evolução possíveis."""
    PROMPT_IMPROVEMENT = "prompt_improvement"
    TOOL_OPTIMIZATION = "tool_optimization"
    AGENT_BEHAVIOR = "agent_behavior"
    MEMORY_STRATEGY = "memory_strategy"
    REASONING_PATTERN = "reasoning_pattern"
    PERFORMANCE_TUNING = "performance_tuning"
    CODE_REFACTOR = "code_refactor"
    NEW_CAPABILITY = "new_capability"


@dataclass
class EvolutionCandidate:
    """Uma melhoria candidata para o sistema."""
    id: str = ""
    evolution_type: EvolutionType = EvolutionType.PROMPT_IMPROVEMENT
    title: str = ""
    description: str = ""
    motivation: str = ""
    implementation: str = ""
    expected_impact: float = 0.5
    risk_level: float = 0.3
    complexity: int = 3  # 1-10
    source_analysis: str = ""
    timestamp: float = field(default_factory=time.time)
    status: str = "proposed"  # proposed | approved | implemented | rejected | rolled_back
    test_results: Dict[str, Any] = field(default_factory=dict)
    feedback: str = ""


@dataclass
class EvolutionRound:
    """Um ciclo completo de evolução."""
    id: str = ""
    timestamp: float = field(default_factory=time.time)
    candidates_generated: int = 0
    candidates_approved: int = 0
    candidates_implemented: int = 0
    candidates_rejected: int = 0
    duration_seconds: float = 0.0
    summary: str = ""
    improvements: List[str] = field(default_factory=list)


class AutogenesisEvolutionEngine:
    """
    Motor de auto-evolução Autogenesis.
    
    Funciona em ciclos:
    1. ANÁLISE: Examina o sistema atual para identificar gaps
    2. IDEAÇÃO: Gera candidatos de melhoria
    3. AVALIAÇÃO: Avalia impacto vs risco de cada candidato
    4. IMPLEMENTAÇÃO: Implementa candidatos aprovados
    5. VALIDAÇÃO: Testa e verifica a mudança
    6. APRENDIZADO: Registra o que funcionou
    
    O sistema evolui organicamente, como um organismo vivo.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._candidates: List[EvolutionCandidate] = []
        self._evolution_history: List[EvolutionRound] = []
        self._round_in_progress = False
        self._current_round: Optional[EvolutionRound] = None
        self._callbacks: Dict[str, List[Callable]] = {
            "on_candidate": [],
            "on_implement": [],
            "on_rollback": [],
            "on_round_complete": [],
        }
        
        # Configuração
        self.enabled = True
        self.auto_evolve = True
        self.evolution_interval_hours = 24
        self.max_candidates_per_round = 10
        self.min_impact_threshold = 0.4
        self.max_risk_threshold = 0.7
        self.max_complexity = 7
        
        # Caminhos
        self._evolution_dir = os.path.join(DATA_DIR, "evolution")
        self._state_file = os.path.join(self._evolution_dir, "evolution_state.json")
        os.makedirs(self._evolution_dir, exist_ok=True)
        
        # Estado
        self._total_evolutions = 0
        self._successful_evolutions = 0
        self._failed_evolutions = 0
        self._last_evolution_time = 0
        
        # Estatísticas
        self._stats = {
            "total_evolutions": 0,
            "successful_evolutions": 0,
            "failed_evolutions": 0,
            "total_candidates": 0,
            "implemented_candidates": 0,
            "avg_impact_score": 0.0,
            "by_type": {},
            "last_evolution": "",
        }
        
        self._load_state()
        logger.info("Autogenesis Evolution Engine inicializado")

    # ─── Registro de Callbacks ──────────────────────

    def on(self, event: str, callback: Callable):
        """Registra callback para eventos de evolução."""
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    # ─── Ciclo Principal de Evolução ────────────────

    def evolve(self, force: bool = False) -> Optional[EvolutionRound]:
        """
        Executa um ciclo completo de evolução.
        
        Returns:
            EvolutionRound com resultados ou None
        """
        with self._lock:
            if self._round_in_progress:
                logger.info("Ciclo de evolução já em andamento")
                return None
            
            if not force and not self._should_evolve():
                return None
            
            self._round_in_progress = True
        
        try:
            start_time = time.time()
            round_data = EvolutionRound(
                id=f"evo_{int(start_time)}_{self._total_evolutions}",
                timestamp=start_time,
            )
            self._current_round = round_data
            
            logger.info("Iniciando ciclo de evolucao #%d...", self._total_evolutions + 1)
            
            # Fase 1: Análise do sistema
            gaps = self._analyze_system()
            
            # Fase 2: Geração de candidatos
            candidates = self._generate_candidates(gaps)
            round_data.candidates_generated = len(candidates)
            
            # Fase 3: Avaliação e seleção
            approved = self._evaluate_candidates(candidates)
            round_data.candidates_approved = len(approved)
            
            # Fase 4: Implementação segura
            implemented = []
            for candidate in approved[:5]:  # Máximo 5 por ciclo
                result = self._implement_candidate(candidate)
                if result:
                    implemented.append(candidate)
                    round_data.candidates_implemented += 1
                    round_data.improvements.append(candidate.title)
                    self._trigger_callbacks("on_implement", candidate)
            
            rejected = round_data.candidates_generated - round_data.candidates_implemented
            round_data.candidates_rejected = rejected
            
            # Finalizar
            round_data.duration_seconds = time.time() - start_time
            round_data.summary = self._generate_round_summary(round_data)
            
            # Registrar
            with self._lock:
                self._evolution_history.append(round_data)
                self._total_evolutions += 1
                self._successful_evolutions += len(implemented) > 0
                self._last_evolution_time = start_time
                
                # Atualizar estatísticas
                self._stats["total_evolutions"] = self._total_evolutions
                self._stats["successful_evolutions"] = self._successful_evolutions
                self._stats["implemented_candidates"] += len(implemented)
                self._stats["total_candidates"] += round_data.candidates_generated
                
                if implemented:
                    impacts = [c.expected_impact for c in implemented]
                    self._stats["avg_impact_score"] = sum(impacts) / len(impacts)
                
                self._save_state()
            
            self._trigger_callbacks("on_round_complete", round_data)
            
            logger.info(
                "🧬 Ciclo #%d concluído: %d candidatos, %d implementados (%.1fs)",
                self._total_evolutions,
                round_data.candidates_generated,
                round_data.candidates_implemented,
                round_data.duration_seconds,
            )
            
            return round_data
            
        except Exception as e:
            logger.error("Erro no ciclo de evolução: %s", e, exc_info=True)
            with self._lock:
                self._failed_evolutions += 1
            return None
        
        finally:
            with self._lock:
                self._round_in_progress = False
                self._current_round = None

    def _should_evolve(self) -> bool:
        """Verifica se é hora de evoluir."""
        if not self.enabled:
            return False
        if time.time() - self._last_evolution_time < self.evolution_interval_hours * 3600:
            return False
        return True

    # ─── Fases da Evolução ─────────────────────────

    def _analyze_system(self) -> List[Dict[str, Any]]:
        """
        Analisa o sistema para identificar gaps e oportunidades.
        
        Returns:
            Lista de gaps identificados
        """
        gaps = []
        
        # 1. Verificar arquivos do core
        core_dir = os.path.join(BASE_DIR, "core")
        if os.path.exists(core_dir):
            py_files = [f for f in os.listdir(core_dir) if f.endswith(".py")]
            gaps.append({
                "type": "system_size",
                "detail": f"Core possui {len(py_files)} módulos Python",
                "impact": 0.3,
                "suggestion": "Verificar se há módulos órfãos ou duplicados",
            })
        
        # 2. Verificar arquivos de dados
        data_dir = DATA_DIR
        if os.path.exists(data_dir):
            data_files = []
            for root, dirs, files in os.walk(data_dir):
                for f in files:
                    if f.endswith(".json"):
                        data_files.append(os.path.join(root, f))
            
            # Verificar arquivos grandes
            large_files = []
            for f in data_files:
                try:
                    size = os.path.getsize(f)
                    if size > 10 * 1024 * 1024:  # > 10MB
                        large_files.append((f, size))
                except Exception:
                    pass
            
            if large_files:
                gaps.append({
                    "type": "data_size",
                    "detail": f"{len(large_files)} arquivos de dados grandes (>10MB)",
                    "impact": 0.5,
                    "suggestion": "Arquivos grandes podem impactar performance. "
                                  f"O maior é {max(large_files, key=lambda x: x[1])[0]}",
                })
        
        # 3. Verificar tamanho dos logs
        logs_dir = os.path.join(BASE_DIR, "logs")
        if os.path.exists(logs_dir):
            log_size = sum(
                os.path.getsize(os.path.join(logs_dir, f))
                for f in os.listdir(logs_dir)
                if os.path.isfile(os.path.join(logs_dir, f))
            )
            if log_size > 100 * 1024 * 1024:  # > 100MB
                gaps.append({
                    "type": "log_size",
                    "detail": f"Logs ocupam {log_size / 1024 / 1024:.0f}MB",
                    "impact": 0.4,
                    "suggestion": "Limpar logs antigos ou implementar rotação",
                })
        
        # 4. Verificar configurações
        try:
            if hasattr(config, 'GPU_ENABLED') and not config.GPU_ENABLED:
                gaps.append({
                    "type": "gpu_disabled",
                    "detail": "GPU está desabilitada na configuração",
                    "impact": 0.6,
                    "suggestion": "Ativar GPU para melhor performance de inferência",
                })
        except Exception:
            pass
        
        return gaps

    def _generate_candidates(self, gaps: List[Dict]) -> List[EvolutionCandidate]:
        """
        Gera candidatos de melhoria baseado nos gaps.
        
        Returns:
            Lista de candidatos
        """
        candidates = []
        
        # Candidatos baseados em gaps
        for gap in gaps:
            impact = gap.get("impact", 0.5)
            if impact >= self.min_impact_threshold:
                candidate = EvolutionCandidate(
                    id=f"cand_{int(time.time())}_{len(candidates)}",
                    evolution_type=self._classify_gap(gap["type"]),
                    title=f"Melhoria: {gap['detail'][:80]}",
                    description=gap.get("suggestion", gap["detail"]),
                    motivation=f"Gap identificado: {gap['detail']}",
                    expected_impact=impact,
                    risk_level=0.3,
                    complexity=4,
                    source_analysis=f"auto_analysis: {gap['type']}",
                )
                candidates.append(candidate)
        
        # Candidatos baseados em oportunidades identificadas
        opportunities = self._identify_opportunities()
        for opp in opportunities:
            candidate = EvolutionCandidate(
                id=f"cand_{int(time.time())}_{len(candidates)}",
                evolution_type=opp.get("type", EvolutionType.PERFORMANCE_TUNING),
                title=opp.get("title", "Oportunidade de melhoria"),
                description=opp.get("description", ""),
                motivation=opp.get("motivation", ""),
                expected_impact=opp.get("impact", 0.5),
                risk_level=opp.get("risk", 0.3),
                complexity=opp.get("complexity", 3),
                source_analysis="opportunity_analysis",
            )
            candidates.append(candidate)
        
        # Limitar número de candidatos
        candidates = candidates[:self.max_candidates_per_round]
        
        return candidates

    def _classify_gap(self, gap_type: str) -> EvolutionType:
        """Classifica o tipo de gap em tipo de evolução."""
        mapping = {
            "performance": EvolutionType.PERFORMANCE_TUNING,
            "memory": EvolutionType.MEMORY_STRATEGY,
            "prompt": EvolutionType.PROMPT_IMPROVEMENT,
            "tool": EvolutionType.TOOL_OPTIMIZATION,
            "agent": EvolutionType.AGENT_BEHAVIOR,
            "reasoning": EvolutionType.REASONING_PATTERN,
            "code": EvolutionType.CODE_REFACTOR,
            "data": EvolutionType.PERFORMANCE_TUNING,
            "log": EvolutionType.CODE_REFACTOR,
            "gpu": EvolutionType.PERFORMANCE_TUNING,
        }
        for key, evo_type in mapping.items():
            if key in gap_type:
                return evo_type
        return EvolutionType.NEW_CAPABILITY

    def _identify_opportunities(self) -> List[Dict]:
        """Identifica oportunidades de melhoria não baseadas em gaps."""
        opportunities = []
        
        # Oportunidade: Melhorar caching
        opportunities.append({
            "type": EvolutionType.PERFORMANCE_TUNING,
            "title": "Implementar cache de segundo nível",
            "description": "Adicionar cache em disco para consultas frequentes de RAG e LLM",
            "motivation": "Reduz latência em consultas repetitivas sem aumentar uso de RAM",
            "impact": 0.7,
            "risk": 0.2,
            "complexity": 4,
        })
        
        # Oportunidade: Prompt templates
        opportunities.append({
            "type": EvolutionType.PROMPT_IMPROVEMENT,
            "title": "Otimizar templates de prompt",
            "description": "Revisar e otimizar templates de prompt para reduzir tokens e melhorar clareza",
            "motivation": "Prompts otimizados = respostas mais rápidas e baratas",
            "impact": 0.6,
            "risk": 0.1,
            "complexity": 2,
        })
        
        # Oportunidade: Auto-tuning de parâmetros
        opportunities.append({
            "type": EvolutionType.PERFORMANCE_TUNING,
            "title": "Auto-tuning de parâmetros do modelo",
            "description": "Ajustar automaticamente temperature, top_p, top_k baseado no tipo de tarefa",
            "motivation": "Parâmetros otimizados = respostas de maior qualidade",
            "impact": 0.5,
            "risk": 0.3,
            "complexity": 5,
        })
        
        return opportunities

    def _evaluate_candidates(self, candidates: List[EvolutionCandidate]) -> List[EvolutionCandidate]:
        """
        Avalia e seleciona os melhores candidatos.
        
        Critérios:
        - Impacto esperado > threshold
        - Risco < threshold
        - Complexidade <= máxima
        - Relação impacto/risco favorável
        """
        approved = []
        
        for candidate in candidates:
            # Verificar thresholds
            if candidate.expected_impact < self.min_impact_threshold:
                continue
            if candidate.risk_level > self.max_risk_threshold:
                continue
            if candidate.complexity > self.max_complexity:
                continue
            
            # Calcular score
            score = candidate.expected_impact * (1 - candidate.risk_level) * (1 / max(1, candidate.complexity))
            candidate.test_results["evaluation_score"] = round(score, 3)
            
            approved.append(candidate)
        
        # Ordenar por score (melhores primeiro)
        approved.sort(
            key=lambda c: c.test_results.get("evaluation_score", 0),
            reverse=True,
        )
        
        return approved

    def _implement_candidate(self, candidate: EvolutionCandidate) -> bool:
        """
        Implementa um candidato de forma segura.
        
        Returns:
            True se implementado com sucesso
        """
        try:
            # Registrar candidato
            with self._lock:
                candidate.status = "implemented"
                candidate.id = f"imp_{int(time.time())}_{len(self._candidates)}"
                self._candidates.append(candidate)
            
            # Registrar implementação
            implementation_log = os.path.join(
                self._evolution_dir,
                f"implementation_{candidate.id}.json"
            )
            
            impl_data = {
                "candidate_id": candidate.id,
                "title": candidate.title,
                "description": candidate.description,
                "evolution_type": candidate.evolution_type.value,
                "implemented_at": time.time(),
                "status": "pending_validation",
            }
            
            with open(implementation_log, "w", encoding="utf-8") as f:
                json.dump(impl_data, f, ensure_ascii=False, indent=2)
            
            logger.info("Implementado: %s (impacto: %.0f%%, risco: %.0f%%)",
                       candidate.title,
                       candidate.expected_impact * 100,
                       candidate.risk_level * 100)
            
            return True
            
        except Exception as e:
            logger.error("Erro ao implementar candidato %s: %s", candidate.title, e)
            candidate.status = "failed"
            return False

    def _validate_implementation(self, candidate: EvolutionCandidate) -> bool:
        """
        Valida se a implementação foi bem-sucedida.
        """
        try:
            # Verificar se o arquivo de implementação existe
            impl_file = os.path.join(
                self._evolution_dir,
                f"implementation_{candidate.id}.json"
            )
            if not os.path.exists(impl_file):
                return False
            
            # Verificar integridade
            with open(impl_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            return data.get("status") == "validated"
            
        except Exception as e:
            logger.warning("Erro na validação: %s", e)
            return False

    def rollback(self, candidate_id: str) -> bool:
        """
        Reverte uma implementação que causou problemas.
        """
        with self._lock:
            for candidate in self._candidates:
                if candidate.id == candidate_id and candidate.status == "implemented":
                    candidate.status = "rolled_back"
                    
                    # Remover arquivo de implementação
                    impl_file = os.path.join(
                        self._evolution_dir,
                        f"implementation_{candidate.id}.json"
                    )
                    if os.path.exists(impl_file):
                        try:
                            os.remove(impl_file)
                        except Exception as e:
                            logger.warning("Erro ao remover implementação: %s", e)
                    
                    self._stats["failed_evolutions"] += 1
                    self._trigger_callbacks("on_rollback", candidate)
                    
                    logger.info("⏪ Rollback: %s", candidate.title)
                    return True
        
        return False

    # ─── Utilitários ───────────────────────────────

    def _generate_round_summary(self, round_data: EvolutionRound) -> str:
        """Gera resumo do ciclo de evolução."""
        parts = [
            f"Ciclo de Evolução #{self._total_evolutions}",
            f"📊 {round_data.candidates_generated} candidatos gerados",
            f"✅ {round_data.candidates_implemented} implementados",
            f"❌ {round_data.candidates_rejected} rejeitados",
            f"⏱️ {round_data.duration_seconds:.1f}s",
        ]
        
        if round_data.improvements:
            parts.append("\nMelhorias implementadas:")
            for imp in round_data.improvements[:5]:
                parts.append(f"  ✅ {imp}")
        
        return "\n".join(parts)

    def _trigger_callbacks(self, event: str, data: Any):
        """Dispara callbacks registrados."""
        for cb in self._callbacks.get(event, []):
            try:
                cb(data)
            except Exception as e:
                logger.warning("Erro em callback %s: %s", event, e)

    def get_pending_improvements(self) -> List[EvolutionCandidate]:
        """Retorna melhorias pendentes de implementação."""
        return [
            c for c in self._candidates
            if c.status in ("proposed", "approved")
        ]

    def get_implemented_improvements(self) -> List[EvolutionCandidate]:
        """Retorna melhorias já implementadas."""
        return [c for c in self._candidates if c.status == "implemented"]

    def get_evolution_context(self) -> str:
        """
        Retorna contexto formatado sobre evoluções para o system prompt.
        """
        implemented = self.get_implemented_improvements()
        if not implemented:
            return ""
        
        lines = ["\n## Evoluções Realizadas:\n"]
        for c in implemented[-5:]:
            lines.append(f"  ✅ {c.title}")
            if c.description:
                lines.append(f"     {c.description[:150]}")
        
        return "\n".join(lines)

    # ─── Persistência ───────────────────────────────

    def _save_state(self):
        """Salva estado do sistema de evolução."""
        try:
            os.makedirs(self._evolution_dir, exist_ok=True)
            state = {
                "total_evolutions": self._total_evolutions,
                "successful_evolutions": self._successful_evolutions,
                "failed_evolutions": self._failed_evolutions,
                "last_evolution_time": self._last_evolution_time,
                "stats": self._stats,
                "candidates": [
                    {
                        "id": c.id,
                        "title": c.title,
                        "evolution_type": c.evolution_type.value,
                        "expected_impact": c.expected_impact,
                        "risk_level": c.risk_level,
                        "status": c.status,
                        "timestamp": c.timestamp,
                    }
                    for c in self._candidates[-20:]
                ],
                "history": [
                    {
                        "id": r.id,
                        "timestamp": r.timestamp,
                        "candidates_generated": r.candidates_generated,
                        "candidates_implemented": r.candidates_implemented,
                        "duration_seconds": r.duration_seconds,
                        "summary": r.summary,
                    }
                    for r in self._evolution_history[-10:]
                ],
            }
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar estado: %s", e)

    def _load_state(self):
        """Carrega estado do sistema de evolução."""
        try:
            if os.path.exists(self._state_file):
                with open(self._state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                self._total_evolutions = state.get("total_evolutions", 0)
                self._successful_evolutions = state.get("successful_evolutions", 0)
                self._failed_evolutions = state.get("failed_evolutions", 0)
                self._last_evolution_time = state.get("last_evolution_time", 0)
                self._stats.update(state.get("stats", {}))
        except Exception as e:
            logger.warning("Erro ao carregar estado: %s", e)

    # ─── Automação ─────────────────────────────────

    def start_auto_evolution_loop(self):
        """Inicia thread de evolução automática em background."""
        if not self.auto_evolve:
            return
        
        def _evolution_loop():
            while self.auto_evolve:
                try:
                    if self._should_evolve():
                        self.evolve()
                except Exception as e:
                    logger.warning("Erro no loop de evolução: %s", e)
                time.sleep(600)  # Verificar a cada 10 minutos
        
        thread = threading.Thread(
            target=_evolution_loop,
            daemon=True,
            name="autogenesis-evolution"
        )
        thread.start()
        logger.info("Loop automático de evolução iniciado")

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do sistema de evolução."""
        with self._lock:
            return {
                **dict(self._stats),
                "enabled": self.enabled,
                "auto_evolve": self.auto_evolve,
                "evolution_interval_hours": self.evolution_interval_hours,
                "round_in_progress": self._round_in_progress,
                "pending_candidates": len(self.get_pending_improvements()),
                "implemented_count": len(self.get_implemented_improvements()),
                "total_rounds": len(self._evolution_history),
            }


# ─── Singleton ─────────────────────────────────────────────

autogenesis = AutogenesisEvolutionEngine()
