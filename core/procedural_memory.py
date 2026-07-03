"""
╔══════════════════════════════════════════════════════════════╗
║          PROCEDURAL MEMORY - Learned Behaviors               ║
║          Evolve execution patterns from repeated use         ║
╚══════════════════════════════════════════════════════════════╝

O Fable 5 original não tinha Procedural Memory explicitamente.
Este módulo implementa o "quarto nível" de memória proposto pelo
estado da arte em 2026:

1. Working Memory (contexto ativo) - ✓ já existe
2. Episodic Memory (sessões passadas) - ✓ já existe
3. Archival Memory (artefatos completos) - ✓ já existe
4. PROCEDURAL Memory (comportamentos aprendidos) - ✨ NOVO

O que a Procedural Memory faz:
- Aprende workflows/scripts que funcionaram repetidamente
- Armazena "receitas" de como resolver problemas específicos
- Evolui confiança em procedimentos baseado em sucesso/fracasso
- Permite debugging e reexecução de workflows validados
- Adapta procedimentos baseado em feedback
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
import threading
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from enum import Enum

from core import config


class ProcedureStatus(Enum):
    DRAFT = "draft"           # New, untested
    VALIDATED = "validated"   # Worked at least once
    RELIABLE = "reliable"     # Worked multiple times
    MASTERED = "mastered"     # Highly reliable, optimized
    DEPRECATED = "deprecated" # Replaced by better procedure


@dataclass
class ProcedureStep:
    """A single step in a learned procedure."""
    action: str = ""                # Tool name or action type
    params_template: Dict = field(default_factory=dict)
    expected_output: str = ""
    success_count: int = 0
    fail_count: int = 0
    avg_execution_time: float = 0.0
    last_success: float = 0.0


@dataclass
class Procedure:
    """A learned behavioral procedure."""
    id: str = ""
    name: str = ""
    description: str = ""
    category: str = ""  # coding, creative, research, data, etc.
    status: ProcedureStatus = ProcedureStatus.DRAFT

    # Steps
    steps: List[ProcedureStep] = field(default_factory=list)

    # Metrics
    success_count: int = 0
    fail_count: int = 0
    total_executions: int = 0
    confidence: float = 0.3  # 0.0 to 1.0
    avg_execution_time: float = 0.0
    last_executed: float = 0.0
    created_at: float = field(default_factory=time.time)

    # Context
    trigger_keywords: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    source_agent: str = ""

    # Evolution
    parent_id: Optional[str] = None  # If this evolved from another procedure
    child_ids: List[str] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> Dict:
        result = asdict(self)
        result["status"] = self.status.value
        return result

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.fail_count
        if total == 0:
            return 0.0
        return self.success_count / total

    @property
    def is_reliable(self) -> bool:
        return self.status in (ProcedureStatus.RELIABLE, ProcedureStatus.MASTERED)


@dataclass
class BehavioralPattern:
    """A recurring pattern detected in user interactions."""
    id: str = ""
    pattern_type: str = ""  # request_pattern, error_pattern, feedback_pattern
    description: str = ""
    trigger_text: str = ""
    confidence: float = 0.5
    frequency: int = 1
    last_detected: float = field(default_factory=time.time)
    suggested_action: str = ""
    tags: List[str] = field(default_factory=list)


class ProceduralMemory:
    """
    Sistema de memória procedural.

    Aprende e armazena comportamentos que funcionam repetidamente.
    Permite que a IA execute tarefas familiares mais rápido e com
    maior precisão a cada repetição.

    Três níveis de aprendizado:
    1. Pattern Detection: detecta padrões recorrentes nas interações
    2. Procedure Learning: extrai workflows bem-sucedidos
    3. Procedure Optimization: refina procedimentos com uso repetido
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procedures: Dict[str, Procedure] = {}
        self._patterns: List[BehavioralPattern] = []
        self._execution_history: List[Dict] = []

        # Fast lookup: keyword -> procedure IDs
        self._keyword_index: Dict[str, List[str]] = defaultdict(list)

        # Persistence
        self._data_dir = os.path.join(config.DATA_DIR, "procedural_memory")
        os.makedirs(self._data_dir, exist_ok=True)
        self._procedures_file = os.path.join(self._data_dir, "procedures.json")
        self._patterns_file = os.path.join(self._data_dir, "patterns.json")
        self._execution_file = os.path.join(self._data_dir, "executions.json")

        self._load_all()
        self._start_optimization_loop()

    # ─── Learning: Pattern Detection ──────────────────────

    def detect_pattern(self, user_message: str, response: str,
                       success: bool, execution_time: float = 0.0) -> Optional[str]:
        """
        Detecta padrões nas interações do usuário.

        Returns: ID do padrão detectado (ou None)
        """
        msg_lower = user_message.lower()

        # Check against existing patterns
        for pattern in self._patterns:
            if pattern.trigger_text in msg_lower:
                with self._lock:
                    pattern.frequency += 1
                    pattern.last_detected = time.time()
                    pattern.confidence = min(1.0, pattern.confidence + 0.05)
                self._save_patterns()
                return pattern.id

        # Detect new patterns
        new_pattern = self._try_extract_pattern(user_message, response)
        if new_pattern:
            with self._lock:
                self._patterns.append(new_pattern)
                self._save_patterns()
            return new_pattern.id

        return None

    def _try_extract_pattern(self, user_message: str,
                              response: str) -> Optional[BehavioralPattern]:
        """Tenta extrair um novo padrão de uma interação."""
        msg_lower = user_message.lower()

        # Common request patterns
        patterns = [
            ("criar_app", "crie um app", "request_pattern",
             "Usuário pediu criação de aplicativo"),
            ("gerar_prova", "prova", "request_pattern",
             "Usuário pediu geração de prova escolar"),
            ("gerar_certificado", "certificado", "request_pattern",
             "Usuário pediu geração de certificado"),
            ("download_zip", "download", "request_pattern",
             "Usuário pediu download/zip"),
            ("pesquisar_web", "pesquisar", "request_pattern",
             "Usuário pediu pesquisa web"),
            ("analisar_codigo", "analisar código", "request_pattern",
             "Usuário pediu análise de código"),
            ("gerar_relatorio", "relatório", "request_pattern",
             "Usuário pediu geração de relatório"),
            ("editar_foto", "foto", "request_pattern",
             "Usuário pediu edição de foto"),
            ("debug_codigo", "debug", "request_pattern",
             "Usuário pediu debug de código"),
        ]

        for pid, trigger, ptype, desc in patterns:
            # Must have at least some minimum text match
            if trigger in msg_lower and len(msg_lower) > len(trigger) + 3:
                if not success:
                    return None  # Only learn from successful interactions
                return BehavioralPattern(
                    id=pid,
                    pattern_type=ptype,
                    description=desc,
                    trigger_text=trigger,
                    frequency=1,
                )

        return None

    # ─── Learning: Procedure Creation ─────────────────────

    def learn_procedure(self, name: str, description: str,
                         category: str, steps: List[Dict],
                         trigger_keywords: List[str] = None,
                         source_agent: str = "") -> str:
        """
        Aprende um novo procedimento baseado em execução bem-sucedida.

        Args:
            name: Nome do procedimento
            description: Descrição do que faz
            category: Categoria (coding, creative, etc.)
            steps: Lista de passos executados
            trigger_keywords: Palavras que disparam este procedimento
            source_agent: Agente que executou

        Returns: ID do procedimento
        """
        proc_id = self._generate_id(name)

        procedure = Procedure(
            id=proc_id,
            name=name,
            description=description,
            category=category,
            status=ProcedureStatus.DRAFT,
            steps=[ProcedureStep(**s) for s in steps],
            trigger_keywords=trigger_keywords or [],
            source_agent=source_agent,
            success_count=1,
            total_executions=1,
            confidence=0.4,
        )

        with self._lock:
            self._procedures[proc_id] = procedure
            # Update keyword index
            for kw in (trigger_keywords or []):
                self._keyword_index[kw.lower()].append(proc_id)
            self._save_procedures()

        return proc_id

    def _generate_id(self, name: str) -> str:
        """Generate a unique procedure ID."""
        base = name.lower().replace(" ", "_")[:30]
        h = hashlib.md5(f"{name}{time.time()}".encode()).hexdigest()[:6]
        return f"proc_{base}_{h}"

    # ─── Retrieval ────────────────────────────────────────

    def find_procedures(self, query: str, category: str = "",
                         min_confidence: float = 0.0,
                         limit: int = 5) -> List[Procedure]:
        """
        Encontra procedimentos relevantes para uma query.

        Usa:
        1. Match de keywords
        2. Match de categoria
        3. Score por confiança + frequência
        """
        query_lower = query.lower()
        scored = []

        with self._lock:
            for proc in self._procedures.values():
                score = 0.0

                # Keyword match
                for kw in proc.trigger_keywords:
                    if kw.lower() in query_lower:
                        score += 0.4

                # Description match
                if proc.description.lower() in query_lower:
                    score += 0.3

                # Title match
                if proc.name.lower() in query_lower:
                    score += 0.3

                # Category filter
                if category and proc.category != category:
                    continue

                # Confidence filter
                if proc.confidence < min_confidence:
                    continue

                # Bonus for reliability
                if proc.status == ProcedureStatus.RELIABLE:
                    score += 0.2
                elif proc.status == ProcedureStatus.MASTERED:
                    score += 0.3

                # Bonus for frequency
                score += min(proc.total_executions * 0.02, 0.2)

                if score > 0:
                    scored.append((score, proc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:limit]]

    def get_procedure(self, proc_id: str) -> Optional[Procedure]:
        with self._lock:
            return self._procedures.get(proc_id)

    def get_procedures_by_category(self, category: str) -> List[Procedure]:
        with self._lock:
            return [p for p in self._procedures.values() if p.category == category]

    def get_reliable_procedures(self) -> List[Procedure]:
        """Retorna apenas procedimentos confiáveis (validated+)."""
        with self._lock:
            return [p for p in self._procedures.values() if p.is_reliable]

    # ─── Execution & Feedback ────────────────────────────

    def record_execution(self, proc_id: str, success: bool,
                          execution_time: float = 0.0) -> bool:
        """
        Registra o resultado de uma execução de procedimento.
        Isso atualiza a confiança e pode promover o status.
        """
        with self._lock:
            proc = self._procedures.get(proc_id)
            if not proc:
                return False

            proc.total_executions += 1
            proc.last_executed = time.time()

            if success:
                proc.success_count += 1
                # Increase confidence more for early successes
                confidence_boost = 0.1 * (1.0 - proc.confidence)
                proc.confidence = min(1.0, proc.confidence + confidence_boost)
            else:
                proc.fail_count += 1
                proc.confidence = max(0.1, proc.confidence - 0.08)

            # Update execution time average
            if execution_time > 0:
                if proc.avg_execution_time == 0:
                    proc.avg_execution_time = execution_time
                else:
                    proc.avg_execution_time = (
                        proc.avg_execution_time * 0.7 + execution_time * 0.3
                    )

            # Promote status based on success rate
            total = proc.success_count + proc.fail_count
            if total >= 20 and proc.success_rate > 0.9:
                proc.status = ProcedureStatus.MASTERED
            elif total >= 10 and proc.success_rate > 0.8:
                proc.status = ProcedureStatus.RELIABLE
            elif total >= 3 and proc.success_rate > 0.6:
                proc.status = ProcedureStatus.VALIDATED

            # Log execution
            self._execution_history.append({
                "proc_id": proc_id,
                "success": success,
                "time": execution_time,
                "timestamp": time.time(),
            })
            if len(self._execution_history) > 1000:
                self._execution_history = self._execution_history[-1000:]

            self._save_all()

        # Optimize periodically
        if proc.total_executions % 10 == 0:
            self._optimize_procedure(proc_id)

        return True

    def merge_procedures(self, proc_ids: List[str], new_name: str) -> Optional[str]:
        """
        Combina múltiplos procedimentos similares em um só.
        Isso reduz duplicação e cria workflows mais robustos.
        """
        if len(proc_ids) < 2:
            return None

        with self._lock:
            procs = [self._procedures.get(pid) for pid in proc_ids]
            procs = [p for p in procs if p]

            if len(procs) < 2:
                return None

            # Create merged procedure
            merged = Procedure(
                id=self._generate_id(new_name),
                name=new_name,
                description=" | ".join(p.description for p in procs),
                category=procs[0].category,
                status=ProcedureStatus.DRAFT,
                success_count=sum(p.success_count for p in procs),
                fail_count=sum(p.fail_count for p in procs),
                total_executions=sum(p.total_executions for p in procs),
                confidence=min(1.0, sum(p.confidence for p in procs) / len(procs)),
                trigger_keywords=list(set(
                    kw for p in procs for kw in p.trigger_keywords
                )),
                tags=list(set(tag for p in procs for tag in p.tags)),
            )

            # Mark old procedures as deprecated
            for p in procs:
                p.status = ProcedureStatus.DEPRECATED
                p.child_ids.append(merged.id)
                merged.parent_id = p.id

            self._procedures[merged.id] = merged
            self._save_all()
            return merged.id

    # ─── Optimization ────────────────────────────────────

    def _optimize_procedure(self, proc_id: str):
        """
        Otimiza um procedimento baseado no histórico de execução.
        Remove passos que sempre falham, reordena para eficiência.
        """
        with self._lock:
            proc = self._procedures.get(proc_id)
            if not proc or len(proc.steps) < 2:
                return

            # Remove consistently failing steps
            proc.steps = [
                s for s in proc.steps
                if s.fail_count == 0 or s.success_count > s.fail_count
            ]

            # Reorder by success rate (most reliable first)
            proc.steps.sort(
                key=lambda s: s.success_count / max(s.success_count + s.fail_count, 1),
                reverse=True,
            )

    def _start_optimization_loop(self):
        """Auto-optimization runs in background periodically."""
        def _loop():
            while True:
                time.sleep(3600)  # Every hour
                try:
                    with self._lock:
                        for proc in self._procedures.values():
                            if proc.total_executions > 5:
                                self._optimize_procedure(proc.id)
                        # Merge similar procedures
                        self._auto_merge_similar()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

        thread = threading.Thread(target=_loop, daemon=True)
        thread.start()

    def _auto_merge_similar(self):
        """Auto-merge procedures with very similar trigger keywords."""
        kw_to_procs = defaultdict(list)
        for pid, proc in self._procedures.items():
            if proc.status == ProcedureStatus.DEPRECATED:
                continue
            for kw in proc.trigger_keywords:
                kw_to_procs[kw.lower()].append(pid)

        # Find groups with shared keywords
        for kw, pids in kw_to_procs.items():
            if len(pids) >= 3:
                # Check if they're really similar
                procs = [self._procedures[pid] for pid in pids]
                cats = set(p.category for p in procs)
                if len(cats) == 1:  # Same category
                    self.merge_procedures(pids, f"{cats.pop()}_auto_{kw}")

    # ─── Context Building ─────────────────────────────────

    def build_procedural_context(self, query: str) -> str:
        """
        Constrói contexto de procedimentos relevantes para uma query.
        Isso é injetado no system prompt para acelerar execução.
        """
        relevant = self.find_procedures(query, min_confidence=0.3, limit=3)

        if not relevant:
            return ""

        parts = []
        for proc in relevant:
            status_icon = {
                ProcedureStatus.MASTERED: "🏆",
                ProcedureStatus.RELIABLE: "✅",
                ProcedureStatus.VALIDATED: "🟡",
                ProcedureStatus.DRAFT: "📝",
            }.get(proc.status, "📝")

            steps_summary = " → ".join(s.action for s in proc.steps[:5])
            if len(proc.steps) > 5:
                steps_summary += "..."

            parts.append(
                f"{status_icon} **{proc.name}** ({proc.status.value})\n"
                f"   {proc.description}\n"
                f"   Passos: {steps_summary}\n"
                f"   Confiança: {proc.confidence:.0%} | "
                f"Execuções: {proc.total_executions} | "
                f"Sucesso: {proc.success_rate:.0%}"
            )

        return "\n\n".join(parts)

    # ─── Stats ────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            total = len(self._procedures)
            by_status = defaultdict(int)
            by_category = defaultdict(int)
            for p in self._procedures.values():
                by_status[p.status.value] += 1
                by_category[p.category] += 1

            return {
                "total_procedures": total,
                "by_status": dict(by_status),
                "by_category": dict(by_category),
                "total_patterns": len(self._patterns),
                "total_executions": len(self._execution_history),
                "reliable_procedures": sum(
                    1 for p in self._procedures.values() if p.is_reliable
                ),
                "mastered_procedures": sum(
                    1 for p in self._procedures.values()
                    if p.status == ProcedureStatus.MASTERED
                ),
                "avg_confidence": (
                    sum(p.confidence for p in self._procedures.values()) / max(total, 1)
                ) if total > 0 else 0,
            }

    # ─── Persistence ──────────────────────────────────────

    def _save_all(self):
        self._save_procedures()
        self._save_patterns()
        self._save_executions()

    def _save_procedures(self):
        try:
            with open(self._procedures_file, "w", encoding="utf-8") as f:
                json.dump(
                    {pid: p.to_dict() for pid, p in self._procedures.items()},
                    f, ensure_ascii=False, indent=2,
                )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _save_patterns(self):
        try:
            with open(self._patterns_file, "w", encoding="utf-8") as f:
                json.dump(
                    [asdict(p) for p in self._patterns],
                    f, ensure_ascii=False, indent=2,
                )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _save_executions(self):
        try:
            with open(self._execution_file, "w", encoding="utf-8") as f:
                json.dump(
                    self._execution_history[-500:],
                    f, ensure_ascii=False, indent=2,
                )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _load_all(self):
        self._load_procedures()
        self._load_patterns()
        self._load_executions()

    def _load_procedures(self):
        if os.path.exists(self._procedures_file):
            try:
                with open(self._procedures_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for pid, pdata in data.items():
                    pdata["status"] = ProcedureStatus(pdata["status"])
                    procedure = Procedure(**pdata)
                    self._procedures[pid] = procedure
                    for kw in procedure.trigger_keywords:
                        self._keyword_index[kw.lower()].append(pid)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _load_patterns(self):
        if os.path.exists(self._patterns_file):
            try:
                with open(self._patterns_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._patterns = [BehavioralPattern(**p) for p in data]
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _load_executions(self):
        if os.path.exists(self._execution_file):
            try:
                with open(self._execution_file, "r", encoding="utf-8") as f:
                    self._execution_history = json.load(f)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)


# ─── Singleton ────────────────────────────────────────────────

procedural_memory = ProceduralMemory()