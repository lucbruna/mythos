"""
MYTHOS AI v4.0 - GraphRAG Engine
Graph-based Retrieval Augmented Generation with entity extraction and relation traversal
Suporta NetworkX (local) e Neo4j (distribuído) como backends de armazenamento.
"""

import os, json, time, re, hashlib, logging, threading
from typing import Optional, List, Dict, Any, Tuple, Set
from dataclasses import dataclass, field

from core import config_v4 as config

logger = logging.getLogger(__name__)

# Neo4j support (optional)
try:
    from core.neo4j_store import Neo4jGraphStore, Neo4jConfig
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    logger.debug("Neo4j não disponível")

@dataclass
class GraphEntity:
    id: str = ""
    name: str = ""
    type: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    embedding: List[float] = field(default_factory=list)

@dataclass
class GraphRelation:
    source_id: str = ""
    target_id: str = ""
    type: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

@dataclass
class GraphPath:
    entities: List[GraphEntity] = field(default_factory=list)
    relations: List[GraphRelation] = field(default_factory=list)
    score: float = 0.0

@dataclass
class GraphRAGResult:
    answer: str = ""
    context: str = ""
    entities: List[GraphEntity] = field(default_factory=list)
    paths: List[GraphPath] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    confidence: float = 0.0
    iterations: int = 0
    time_ms: float = 0.0


class NetworkXGraphStore:
    def __init__(self):
        self._graph = None
        self._initialized = False

    def initialize(self) -> bool:
        try:
            import networkx as nx
            self._graph = nx.MultiDiGraph()
            self._initialized = True
            return True
        except ImportError:
            logger.warning("networkx not installed")
            return False

    def add_entity(self, entity: GraphEntity):
        if self._graph is None:
            return
        self._graph.add_node(
            entity.id,
            name=entity.name,
            type=entity.type,
            properties=entity.properties,
            embedding=entity.embedding,
        )

    def add_relation(self, relation: GraphRelation):
        if self._graph is None:
            return
        self._graph.add_edge(
            relation.source_id,
            relation.target_id,
            key=relation.type,
            type=relation.type,
            properties=relation.properties,
            weight=relation.weight,
        )

    def find_paths(self, source_ids: List[str], target_ids: List[str],
                   max_depth: int = 3) -> List[GraphPath]:
        if self._graph is None or not source_ids or not target_ids:
            return []
        import networkx as nx
        paths = []
        seen = set()
        for sid in source_ids:
            if sid not in self._graph:
                continue
            for tid in target_ids:
                if tid not in self._graph:
                    continue
                try:
                    for path in nx.all_simple_paths(self._graph, sid, tid, cutoff=max_depth):
                        key = tuple(path)
                        if key not in seen:
                            seen.add(key)
                            gp = GraphPath()
                            for i, node_id in enumerate(path):
                                data = self._graph.nodes[node_id]
                                gp.entities.append(GraphEntity(
                                    id=node_id, name=data.get("name", ""),
                                    type=data.get("type", ""),
                                    properties=data.get("properties", {}),
                                ))
                                if i < len(path) - 1:
                                    edge_data = self._graph.get_edge_data(path[i], path[i+1])
                                    if edge_data:
                                        for key, edata in edge_data.items():
                                            gp.relations.append(GraphRelation(
                                                source_id=path[i], target_id=path[i+1],
                                                type=edata.get("type", ""),
                                                properties=edata.get("properties", {}),
                                                weight=edata.get("weight", 1.0),
                                            ))
                            gp.score = 1.0 / (len(path) - 1) if len(path) > 1 else 0
                            paths.append(gp)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
        paths.sort(key=lambda p: p.score, reverse=True)
        return paths[:10]

    def get_entity_neighbors(self, entity_id: str, max_depth: int = 2) -> Set[str]:
        if self._graph is None or entity_id not in self._graph:
            return set()
        import networkx as nx
        neighbors = set()
        for node in nx.single_source_shortest_path(self._graph, entity_id, cutoff=max_depth):
            if node != entity_id:
                neighbors.add(node)
        return neighbors

    def count_entities(self) -> int:
        return len(self._graph) if self._graph else 0

    def count_relations(self) -> int:
        return len(self._graph.edges()) if self._graph else 0


class GraphRAG:
    def __init__(self, backend: str = "networkx", neo4j_config: Neo4jConfig = None) -> None:
        """
        Inicializa o GraphRAG.
        
        Args:
            backend: "networkx" para armazenamento local, "neo4j" para distribuído
            neo4j_config: Configuração Neo4j (opcional)
        """
        self.backend = backend
        self._neo4j_config = neo4j_config
        
        if backend == "neo4j" and NEO4J_AVAILABLE:
            self._graph_store = Neo4jGraphStore(neo4j_config)
        else:
            if backend == "neo4j" and not NEO4J_AVAILABLE:
                logger.warning("Neo4j não disponível, usando NetworkX")
            self._graph_store = NetworkXGraphStore()
        
        self._embedder = None
        self._initialized = False
        self._entity_cache: Dict[str, GraphEntity] = {}
        self._lock = threading.Lock()

    def initialize(self) -> bool:
        if self._initialized:
            return True
        ok = self._graph_store.initialize()
        if ok:
            self._initialized = True
            logger.info("GraphRAG inicializado (backend: %s)", self.backend)
        return ok
    
    def switch_backend(self, backend: str, neo4j_config: Neo4jConfig = None):
        """Muda o backend de armazenamento."""
        if self._initialized:
            self._graph_store.close() if hasattr(self._graph_store, 'close') else None
        
        self.backend = backend
        self._neo4j_config = neo4j_config
        
        if backend == "neo4j" and NEO4J_AVAILABLE:
            self._graph_store = Neo4jGraphStore(neo4j_config)
        else:
            if backend == "neo4j" and not NEO4J_AVAILABLE:
                logger.warning("Neo4j não disponível, usando NetworkX")
            self._graph_store = NetworkXGraphStore()
        
        self._initialized = False
        self.initialize()
        
        logger.info("Backend alterado para: %s", self.backend)

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from core.vector_store_v4 import EmbeddingEngine
                self._embedder = EmbeddingEngine()
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._embedder

    def extract_entities(self, text: str) -> List[GraphEntity]:
        entities = []
        patterns = [
            (r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b', "concept"),
            (r'\b(?:Python|JavaScript|TypeScript|Go|Rust|C\+\+|Java|Kotlin|Swift)\b', "language"),
            (r'\b(?:FastAPI|Flask|Django|React|Vue|Angular|Next\.js|Nuxt)\b', "framework"),
            (r'\b(?:OpenAI|Anthropic|Google|Microsoft|Meta|Amazon|Apple)\b', "organization"),
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', "email"),
            (r'\bhttps?://[^\s<>"]+|www\.[^\s<>"]+\b', "url"),
        ]
        for pattern, etype in patterns:
            for match in re.finditer(pattern, text):
                name = match.group().strip()
                if len(name) < 3:
                    continue
                eid = hashlib.md5(f"{name}:{etype}".encode()).hexdigest()[:16]
                if eid not in self._entity_cache:
                    entity = GraphEntity(id=eid, name=name, type=etype)
                    embedder = self._get_embedder()
                    if embedder:
                        entity.embedding = embedder.encode(name)
                    self._entity_cache[eid] = entity
                    self._graph_store.add_entity(entity)
                entities.append(self._entity_cache[eid])
        return entities

    def extract_relations(self, text: str, entities: List[GraphEntity]) -> List[GraphRelation]:
        relations = []
        relation_patterns = [
            (r'\b(?:uses|uses|utilizes|employs)\b', "uses"),
            (r'\b(?:created|developed|built|made|wrote|designed)\b', "created_by"),
            (r'\b(?:part of|belongs to|member of|component of)\b', "part_of"),
            (r'\b(?:based on|built on|runs on|depends on)\b', "depends_on"),
            (r'\b(?:similar to|related to|like|analogous to)\b', "related_to"),
            (r'\b(?:better than|faster than|stronger than|superior to)\b', "superior_to"),
            (r'\b(?:integrates with|works with|compatible with)\b', "integrates_with"),
        ]

        if len(entities) < 2:
            return relations

        for i, src in enumerate(entities):
            for j, tgt in enumerate(entities):
                if i >= j:
                    continue
                src_pos = text.lower().find(src.name.lower())
                tgt_pos = text.lower().find(tgt.name.lower())
                if src_pos < 0 or tgt_pos < 0:
                    continue

                between = text[min(src_pos, tgt_pos):max(src_pos, tgt_pos)]
                for pattern, rtype in relation_patterns:
                    if re.search(pattern, between.lower()):
                        rel = GraphRelation(
                            source_id=src.id, target_id=tgt.id,
                            type=rtype, weight=0.8,
                        )
                        relations.append(rel)
                        self._graph_store.add_relation(rel)
                        break

        return relations

    def retrieve(self, query: str, max_iterations: int = 3) -> GraphRAGResult:
        start = time.perf_counter()
        result = GraphRAGResult()

        if not self._initialized and not self.initialize():
            return result

        entities = self.extract_entities(query)
        result.entities = entities
        result.iterations = 1

        entity_ids = [e.id for e in entities]
        all_neighbors = set(entity_ids)

        for _ in range(min(max_iterations - 1, 3)):
            new_neighbors = set()
            for eid in all_neighbors:
                neighbors = self._graph_store.get_entity_neighbors(eid, max_depth=2)
                new_neighbors.update(neighbors)
            all_neighbors.update(new_neighbors)

        # Build context from entities and relations
        context_parts = []
        for eid in all_neighbors:
            if eid in self._entity_cache:
                e = self._entity_cache[eid]
                context_parts.append(f"{e.name} ({e.type})")
                result.sources.append(e.name)

        if context_parts:
            result.context = "Entidades relacionadas: " + ", ".join(context_parts[:20])

        # Find paths between query entities
        if len(entity_ids) >= 2:
            paths = self._graph_store.find_paths(entity_ids, entity_ids, max_depth=3)
            result.paths = paths

        result.confidence = min(1.0, len(result.sources) / 10)
        result.time_ms = (time.perf_counter() - start) * 1000
        return result

    def add_knowledge(self, content: str, source: str = ""):
        """Adiciona conhecimento ao grafo."""
        entities = self.extract_entities(content)
        self.extract_relations(content, entities)
        
        logger.debug(
            "Conhecimento adicionado: %d entidades, %d relações",
            len(entities),
            len(self.extract_relations(content, entities))
        )

    def get_stats(self) -> Dict:
        """Retorna estatísticas do grafo."""
        stats = {
            "initialized": self._initialized,
            "backend": self.backend,
            "entities": self._graph_store.count_entities(),
            "relations": self._graph_store.count_relations(),
            "entity_cache": len(self._entity_cache),
        }
        
        if self.backend == "neo4j" and hasattr(self._graph_store, 'export_graph'):
            try:
                graph_data = self._graph_store.export_graph()
                stats["neo4j_entities"] = graph_data.get("entity_count", 0)
                stats["neo4j_relations"] = graph_data.get("relation_count", 0)
            except Exception as e:
                logger.debug("Erro ao obter estatísticas Neo4j: %s", str(e))
        
        return stats
    
    def close(self):
        """Fecha a conexão com o grafo."""
        if hasattr(self._graph_store, 'close'):
            self._graph_store.close()
        self._initialized = False


graph_rag = GraphRAG()

def create_graphrag(backend: str = "networkx", neo4j_config: Neo4jConfig = None) -> GraphRAG:
    """Cria uma instância do GraphRAG."""
    return GraphRAG(backend=backend, neo4j_config=neo4j_config)