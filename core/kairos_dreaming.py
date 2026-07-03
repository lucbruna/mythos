"""
╔══════════════════════════════════════════════════════════════╗
║     KAIROS DREAMING SYSTEM - Nightly Memory Consolidation   ║
╚══════════════════════════════════════════════════════════════╝

Sistema de "sonho" noturno para consolidação de memórias.

Inspirado no Claude Code Kairos:
- Every night at 03:00 UTC, the AI "dreams" to consolidate memories
- Extracts key learnings from conversations
- Updates knowledge graph with new connections
- Prunes redundant memories
- Generates insights from patterns
- Self-improves based on accumulated experience

O nome "Kairos" (καιρός) significa o momento certo, oportuno.
"""

import os
import json
import time
import logging
import threading
import hashlib
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict

logger = logging.getLogger(__name__)

try:
    from core import config
    DATA_DIR = config.DATA_DIR if hasattr(config, 'DATA_DIR') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


@dataclass
class DreamInsight:
    """Um insight gerado durante o ciclo de sonho."""
    id: str = ""
    title: str = ""
    description: str = ""
    category: str = "insight"
    confidence: float = 0.0
    source_patterns: List[str] = field(default_factory=list)
    suggested_action: str = ""
    priority: int = 5
    timestamp: float = field(default_factory=time.time)
    applied: bool = False


@dataclass
class DreamCycle:
    """Registro de um ciclo completo de sonho."""
    id: str = ""
    timestamp: float = field(default_factory=time.time)
    duration_seconds: float = 0.0
    memories_consolidated: int = 0
    memories_pruned: int = 0
    insights_generated: int = 0
    patterns_found: int = 0
    knowledge_edges_added: int = 0
    status: str = "completed"
    insights: List[DreamInsight] = field(default_factory=list)
    summary: str = ""


class KairosDreamingSystem:
    """
    Sistema de sonho noturno para consolidação de memórias.
    
    Funciona como um processo de fundo que:
    1. Consolida memórias episódicas em conhecimento de longo prazo
    2. Identifica padrões entre conversas separadas
    3. Gera insights a partir de correlações
    4. Remove redundâncias e informações obsoletas
    5. Atualiza o grafo de conhecimento com novas conexões
    6. Aprende da experiência acumulada
    
    O ciclo completo de "sonho":
    [Coleta] → [Análise] → [Consolidação] → [Geração de Insights] → [Fim]
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._dream_history: List[DreamCycle] = []
        self._cycle_running = False
        self._cycle_thread: Optional[threading.Thread] = None
        
        # Configuração
        self.enabled = True
        self.auto_dream = True  # Sonho automático periódico
        self.dream_interval_hours = 6  # A cada 6 horas (não apenas noturno)
        self.min_conversations_for_dream = 10
        self.max_insights_per_cycle = 10
        
        # Caminhos de dados
        self._dreams_dir = os.path.join(DATA_DIR, "dreams")
        self._state_file = os.path.join(self._dreams_dir, "dream_state.json")
        os.makedirs(self._dreams_dir, exist_ok=True)
        
        # Estado
        self._last_dream_time = 0
        self._total_dreams = 0
        self._total_insights = 0
        self._conversation_since_last_dream = 0
        
        # Estatísticas
        self._stats = {
            "total_dreams": 0,
            "total_insights": 0,
            "total_memories_consolidated": 0,
            "total_memories_pruned": 0,
            "total_patterns_found": 0,
            "avg_dream_duration": 0.0,
            "last_dream_time": 0,
            "next_dream_time": 0,
        }
        
        self._load_state()
        logger.info("Kairos Dreaming System inicializado")

    # ─── Ciclo Principal de Sonho ─────────────────────

    def dream(self, force: bool = False) -> Optional[DreamCycle]:
        """
        Executa um ciclo completo de sonho.
        
        Returns:
            DreamCycle com resultados ou None se não for hora de sonhar
        """
        with self._lock:
            if self._cycle_running:
                logger.info("Ciclo de sonho já em execução")
                return None
            
            if not force and not self._should_dream():
                return None
            
            self._cycle_running = True
        
        try:
            start_time = time.time()
            cycle = DreamCycle(
                id=f"dream_{int(start_time)}_{self._total_dreams}",
                timestamp=start_time,
            )
            
            logger.info("Iniciando ciclo de sonho #%d...", self._total_dreams + 1)
            
            # Fase 1: Coletar dados
            memories = self._collect_memories()
            
            # Fase 2: Analisar e consolidar
            consolidated, pruned = self._consolidate_memories(memories)
            cycle.memories_consolidated = consolidated
            cycle.memories_pruned = pruned
            
            # Fase 3: Detectar padrões
            patterns = self._detect_patterns(memories)
            cycle.patterns_found = len(patterns)
            
            # Fase 4: Gerar insights
            insights = self._generate_insights(patterns, memories)
            for ins in insights[:self.max_insights_per_cycle]:
                ins.id = f"insight_{int(time.time())}_{len(cycle.insights)}"
                cycle.insights.append(ins)
            cycle.insights_generated = len(cycle.insights)
            
            # Fase 5: Atualizar grafo de conhecimento
            edges_added = self._update_knowledge_graph(insights)
            cycle.knowledge_edges_added = edges_added
            
            # Finalizar
            cycle.duration_seconds = time.time() - start_time
            cycle.summary = self._generate_cycle_summary(cycle)
            
            # Registrar
            with self._lock:
                self._dream_history.append(cycle)
                self._total_dreams += 1
                self._total_insights += len(cycle.insights)
                self._last_dream_time = start_time
                self._conversation_since_last_dream = 0
                
                # Atualizar estatísticas
                self._stats["total_dreams"] = self._total_dreams
                self._stats["total_insights"] = self._total_insights
                self._stats["total_memories_consolidated"] += consolidated
                self._stats["total_memories_pruned"] += pruned
                self._stats["total_patterns_found"] += len(patterns)
                self._stats["avg_dream_duration"] = (
                    (self._stats["avg_dream_duration"] * (self._total_dreams - 1) + cycle.duration_seconds) /
                    max(1, self._total_dreams)
                )
                self._stats["last_dream_time"] = start_time
                self._stats["next_dream_time"] = start_time + (self.dream_interval_hours * 3600)
                
                self._save_state()
            
            logger.info(
                "🌙 Ciclo de sonho #%d concluído em %.1fs: "
                "%d consolidados, %d podados, %d insights, %d padrões",
                self._total_dreams, cycle.duration_seconds,
                consolidated, pruned, cycle.insights_generated, cycle.patterns_found,
            )
            
            return cycle
            
        except Exception as e:
            logger.error("Erro no ciclo de sonho: %s", e, exc_info=True)
            return None
        
        finally:
            with self._lock:
                self._cycle_running = False

    def _should_dream(self) -> bool:
        """Verifica se é hora de sonhar."""
        with self._lock:
            if not self.enabled:
                return False
            
            # Não sonhar se não há conversas suficientes
            if self._conversation_since_last_dream < self.min_conversations_for_dream:
                return False
            
            # Respeitar intervalo mínimo
            if time.time() - self._last_dream_time < self.dream_interval_hours * 3600:
                return False
            
            return True

    def record_conversation(self):
        """Registra uma nova conversa para o contador de sonho."""
        with self._lock:
            self._conversation_since_last_dream += 1

    # ─── Fases do Sonho ──────────────────────────────

    def _collect_memories(self) -> List[Dict[str, Any]]:
        """Coleta memórias de todas as fontes para consolidação."""
        memories = []
        
        # 1. Memórias episódicas
        try:
            episodic_path = os.path.join(DATA_DIR, "episodic_memory.json")
            if os.path.exists(episodic_path):
                with open(episodic_path, "r", encoding="utf-8") as f:
                    episodic_data = json.load(f)
                    if isinstance(episodic_data, dict):
                        working = episodic_data.get("working_memory", [])
                        archival = episodic_data.get("archival_memory", [])
                        memories.extend([
                            {"source": "episodic_working", "data": m}
                            for m in working[-100:]
                        ])
                        memories.extend([
                            {"source": "episodic_archival", "data": m}
                            for m in archival[-200:]
                        ])
        except Exception as e:
            logger.warning("Erro ao coletar memórias episódicas: %s", e)
        
        # 2. Base de conhecimento (learning)
        try:
            knowledge_dir = os.path.join(DATA_DIR, "knowledge")
            entries_file = os.path.join(knowledge_dir, "entries.json")
            if os.path.exists(entries_file):
                with open(entries_file, "r", encoding="utf-8") as f:
                    entries = json.load(f)
                    memories.extend([
                        {"source": "knowledge", "data": e}
                        for e in entries[-100:]
                    ])
        except Exception as e:
            logger.warning("Erro ao coletar conhecimento: %s", e)
        
        # 3. Sessões de conversa
        try:
            sessions_dir = os.path.join(DATA_DIR, "sessions")
            if os.path.exists(sessions_dir):
                session_files = [
                    os.path.join(sessions_dir, f)
                    for f in os.listdir(sessions_dir)
                    if f.endswith(".json")
                ]
                # Últimas 5 sessões
                session_files.sort(key=os.path.getmtime, reverse=True)
                for sf in session_files[:5]:
                    try:
                        with open(sf, "r", encoding="utf-8") as f:
                            session_data = json.load(f)
                            memories.append({
                                "source": "session",
                                "file": sf,
                                "data": session_data[-50:],  # Últimas 50 mensagens
                            })
                    except Exception:
                        pass
        except Exception as e:
            logger.warning("Erro ao coletar sessões: %s", e)
        
        return memories

    def _consolidate_memories(self, memories: List[Dict]) -> Tuple[int, int]:
        """
        Consolida memórias: remove redundâncias e fortalece padrões importantes.
        
        Returns:
            (consolidated_count, pruned_count)
        """
        if not memories:
            return 0, 0
        
        consolidated = 0
        pruned = 0
        
        try:
            # Análise de redundância
            content_hashes = set()
            unique_memories = []
            
            for mem in memories:
                data = mem.get("data", {})
                if isinstance(data, dict):
                    content = str(data.get("content", data.get("text", "")))
                elif isinstance(data, str):
                    content = data
                else:
                    content = str(data)[:200]
                
                content_hash = hashlib.md5(content.encode()).hexdigest()
                
                if content_hash not in content_hashes:
                    content_hashes.add(content_hash)
                    unique_memories.append(mem)
                else:
                    pruned += 1
            
            # Atualizar arquivo de memórias consolidadas
            consolidated_path = os.path.join(self._dreams_dir, "consolidated_memories.json")
            existing = []
            if os.path.exists(consolidated_path):
                try:
                    with open(consolidated_path, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception:
                    pass
            
            # Adicionar novas memórias únicas
            existing_hashes = {
                hashlib.md5(str(e.get("data", "")).encode()).hexdigest()
                for e in existing
            }
            new_consolidated = []
            for mem in unique_memories:
                content = str(mem.get("data", ""))
                ch = hashlib.md5(content.encode()).hexdigest()
                if ch not in existing_hashes:
                    new_consolidated.append({
                        "data": mem,
                        "consolidated_at": time.time(),
                        "dream_cycle": self._total_dreams,
                    })
                    consolidated += 1
            
            existing.extend(new_consolidated)
            
            # Manter apenas os últimos 1000
            if len(existing) > 1000:
                existing = existing[-1000:]
            
            with open(consolidated_path, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
            
        except Exception as e:
            logger.warning("Erro na consolidação: %s", e)
        
        return consolidated, pruned

    def _detect_patterns(self, memories: List[Dict]) -> List[Dict[str, Any]]:
        """
        Detecta padrões entre memórias que antes estavam isoladas.
        
        Returns:
            Lista de padrões encontrados
        """
        patterns = []
        
        if not memories:
            return patterns
        
        try:
            # Extrair tópicos e categorias
            topics = defaultdict(int)
            categories = defaultdict(int)
            
            for mem in memories:
                data = mem.get("data", {})
                if isinstance(data, dict):
                    # Extrair tags
                    tags = data.get("tags", [])
                    if isinstance(tags, list):
                        for tag in tags:
                            topics[tag] += 1
                    
                    # Extrair categoria
                    cat = data.get("category", data.get("type", "unknown"))
                    categories[cat] += 1
            
            # Identificar tópicos frequentes (padrões)
            frequent_topics = {k: v for k, v in topics.items() if v >= 3}
            for topic, count in frequent_topics.items():
                patterns.append({
                    "type": "frequent_topic",
                    "pattern": topic,
                    "frequency": count,
                    "confidence": min(1.0, count / max(len(memories), 10) * 2),
                })
            
            # Identificar categorias dominantes
            total = sum(categories.values())
            for cat, count in categories.items():
                ratio = count / max(total, 1)
                if ratio > 0.2:  # > 20% das memórias
                    patterns.append({
                        "type": "dominant_category",
                        "pattern": cat,
                        "frequency": count,
                        "ratio": ratio,
                        "confidence": min(1.0, ratio * 1.5),
                    })
            
        except Exception as e:
            logger.warning("Erro na detecção de padrões: %s", e)
        
        return patterns

    def _generate_insights(self, patterns: List[Dict], memories: List[Dict]) -> List[DreamInsight]:
        """
        Gera insights a partir dos padrões detectados.
        
        Returns:
            Lista de insights gerados
        """
        insights = []
        
        try:
            for pattern in patterns:
                ptype = pattern.get("type", "")
                pval = pattern.get("pattern", "")
                freq = pattern.get("frequency", 0)
                conf = pattern.get("confidence", 0.5)
                
                if ptype == "frequent_topic":
                    insights.append(DreamInsight(
                        title=f"Tópico recorrente: {pval}",
                        description=f"O tópico '{pval}' apareceu {freq}x nas conversas. "
                                    f"Isso sugere um interesse ou necessidade consistente.",
                        category="topic_pattern",
                        confidence=conf,
                        source_patterns=[pval],
                        suggested_action=f"Considerar aprofundar conhecimento em {pval}",
                        priority=6,
                    ))
                
                elif ptype == "dominant_category":
                    insights.append(DreamInsight(
                        title=f"Categoria principal: {pval}",
                        description=f"A categoria '{pval}' domina {pattern.get('ratio', 0):.0%} "
                                    f"das interações. Vale a pena otimizar para este tipo de tarefa.",
                        category="behavior_pattern",
                        confidence=conf,
                        source_patterns=[pval],
                        suggested_action=f"Otimizar pipeline para tarefas de {pval}",
                        priority=7,
                    ))
            
            # Insight geral se houver muitos padrões
            if len(patterns) >= 3:
                insights.append(DreamInsight(
                    title="Múltiplos padrões identificados",
                    description=f"Identifiquei {len(patterns)} padrões de comportamento. "
                                f"Estou aprendendo e me adaptando aos seus hábitos.",
                    category="meta_learning",
                    confidence=0.8,
                    source_patterns=[p.get("pattern", "") for p in patterns[:3]],
                    suggested_action="Continuar monitorando padrões para melhor adaptação",
                    priority=5,
                ))
            
        except Exception as e:
            logger.warning("Erro na geração de insights: %s", e)
        
        return insights

    def _update_knowledge_graph(self, insights: List[DreamInsight]) -> int:
        """
        Atualiza o grafo de conhecimento com novos insights.
        
        Returns:
            Número de arestas/edges adicionados
        """
        edges = 0
        
        try:
            # Carregar grafo existente
            kg_path = os.path.join(DATA_DIR, "knowledge_graph.json")
            graph = {"nodes": [], "edges": []}
            if os.path.exists(kg_path):
                try:
                    with open(kg_path, "r", encoding="utf-8") as f:
                        graph = json.load(f)
                except Exception:
                    pass
            
            # Adicionar insights como nós
            for insight in insights:
                node_id = f"insight_{hashlib.md5(insight.title.encode()).hexdigest()[:8]}"
                node = {
                    "id": node_id,
                    "type": "insight",
                    "name": insight.title,
                    "description": insight.description[:200],
                    "confidence": insight.confidence,
                    "timestamp": insight.timestamp,
                }
                
                # Verificar duplicatas
                if not any(n.get("id") == node_id for n in graph.get("nodes", [])):
                    graph.setdefault("nodes", []).append(node)
                    
                    # Conectar a padrões relacionados
                    for source in insight.source_patterns:
                        edge = {
                            "source": node_id,
                            "target": f"pattern_{hashlib.md5(source.encode()).hexdigest()[:8]}",
                            "type": "derived_from",
                            "weight": insight.confidence,
                        }
                        graph.setdefault("edges", []).append(edge)
                        edges += 1
            
            # Salvar
            with open(kg_path, "w", encoding="utf-8") as f:
                json.dump(graph, f, ensure_ascii=False, indent=2)
            
        except Exception as e:
            logger.warning("Erro ao atualizar grafo: %s", e)
        
        return edges

    # ─── Utilitários ────────────────────────────────

    def _generate_cycle_summary(self, cycle: DreamCycle) -> str:
        """Gera um resumo legível do ciclo de sonho."""
        parts = [
            f"Ciclo de Sonho #{self._total_dreams}",
            f"📊 {cycle.memories_consolidated} memórias consolidadas, "
            f"{cycle.memories_pruned} podadas",
            f"💡 {cycle.insights_generated} insights gerados",
            f"🔍 {cycle.patterns_found} padrões encontrados",
            f"⏱️ {cycle.duration_seconds:.1f}s de duração",
        ]
        
        if cycle.insights:
            parts.append("\nInsights principais:")
            for ins in cycle.insights[:3]:
                parts.append(f"  • {ins.title} (confiança: {ins.confidence:.0%})")
        
        return "\n".join(parts)

    def get_latest_insights(self, min_confidence: float = 0.7) -> List[DreamInsight]:
        """Retorna os insights mais recentes com confiança mínima."""
        insights = []
        for cycle in reversed(self._dream_history):
            for ins in cycle.insights:
                if ins.confidence >= min_confidence and not ins.applied:
                    insights.append(ins)
            if len(insights) >= 10:
                break
        return insights

    def get_insights_context(self) -> str:
        """
        Retorna contexto formatado dos insights para o system prompt.
        """
        insights = self.get_latest_insights()
        if not insights:
            return ""
        
        lines = ["\n## Insights Recentes (Kairos):\n"]
        for ins in insights[:5]:
            lines.append(f"  💡 {ins.title}")
            if ins.description:
                lines.append(f"     {ins.description[:150]}")
            lines.append("")
        
        return "\n".join(lines)

    def mark_insight_applied(self, insight_title: str) -> bool:
        """Marca um insight como aplicado."""
        for cycle in self._dream_history:
            for ins in cycle.insights:
                if ins.title == insight_title and not ins.applied:
                    ins.applied = True
                    self._save_state()
                    return True
        return False

    def get_next_dream_time(self) -> float:
        """Retorna timestamp do próximo sonho agendado."""
        return self._last_dream_time + (self.dream_interval_hours * 3600)

    def get_time_until_next_dream(self) -> str:
        """Retorna tempo até o próximo sonho em formato legível."""
        next_time = self.get_next_dream_time()
        remaining = next_time - time.time()
        if remaining <= 0:
            return "Pronto para sonhar"
        hours = int(remaining // 3600)
        minutes = int((remaining % 3600) // 60)
        return f"{hours}h {minutes}m"

    # ─── Persistência ───────────────────────────────

    def _save_state(self):
        """Salva estado do sistema de sonho."""
        try:
            os.makedirs(self._dreams_dir, exist_ok=True)
            state = {
                "last_dream_time": self._last_dream_time,
                "total_dreams": self._total_dreams,
                "total_insights": self._total_insights,
                "conversation_since_last_dream": self._conversation_since_last_dream,
                "stats": self._stats,
                "dream_history": [
                    {
                        "id": d.id,
                        "timestamp": d.timestamp,
                        "duration_seconds": d.duration_seconds,
                        "memories_consolidated": d.memories_consolidated,
                        "memories_pruned": d.memories_pruned,
                        "insights_generated": d.insights_generated,
                        "patterns_found": d.patterns_found,
                        "status": d.status,
                        "summary": d.summary,
                    }
                    for d in self._dream_history[-20:]  # Últimos 20 ciclos
                ],
            }
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Erro ao salvar estado: %s", e)

    def _load_state(self):
        """Carrega estado do sistema de sonho."""
        try:
            if os.path.exists(self._state_file):
                with open(self._state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                self._last_dream_time = state.get("last_dream_time", 0)
                self._total_dreams = state.get("total_dreams", 0)
                self._total_insights = state.get("total_insights", 0)
                self._conversation_since_last_dream = state.get("conversation_since_last_dream", 0)
                self._stats.update(state.get("stats", {}))
                
                # Restaurar histórico
                for d in state.get("dream_history", []):
                    cycle = DreamCycle(
                        id=d.get("id", ""),
                        timestamp=d.get("timestamp", 0),
                        duration_seconds=d.get("duration_seconds", 0),
                        memories_consolidated=d.get("memories_consolidated", 0),
                        memories_pruned=d.get("memories_pruned", 0),
                        insights_generated=d.get("insights_generated", 0),
                        patterns_found=d.get("patterns_found", 0),
                        status=d.get("status", "completed"),
                        summary=d.get("summary", ""),
                    )
                    self._dream_history.append(cycle)
        except Exception as e:
            logger.warning("Erro ao carregar estado: %s", e)

    # ─── Automação ─────────────────────────────────

    def start_auto_dream_loop(self):
        """Inicia thread de sonho automático em background."""
        if not self.auto_dream:
            return
        
        def _dream_loop():
            while self.auto_dream:
                try:
                    if self._should_dream():
                        self.dream()
                except Exception as e:
                    logger.warning("Erro no loop de sonho: %s", e)
                time.sleep(300)  # Verificar a cada 5 minutos
        
        thread = threading.Thread(target=_dream_loop, daemon=True, name="kairos-dream")
        thread.start()
        logger.info("Loop automático de sonho iniciado")

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do sistema de sonho."""
        with self._lock:
            return {
                **dict(self._stats),
                "enabled": self.enabled,
                "dream_interval_hours": self.dream_interval_hours,
                "conversation_since_last_dream": self._conversation_since_last_dream,
                "min_conversations_for_dream": self.min_conversations_for_dream,
                "cycle_running": self._cycle_running,
                "next_dream_in": self.get_time_until_next_dream(),
                "total_dream_cycles": len(self._dream_history),
                "pending_insights": len(self.get_latest_insights()),
            }


# ─── Singleton ─────────────────────────────────────────────

kairos = KairosDreamingSystem()
