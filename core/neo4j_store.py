"""
Neo4j Graph Store for GraphRAG
Implementa armazenamento de grafos usando Neo4j para grafos maiores e mais complexos.
"""
import os
import json
import time
import logging
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Neo4jConfig:
    """Configuração para conexão Neo4j."""
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "password"
    database: str = "neo4j"
    max_connection_pool_size: int = 50
    connection_timeout: int = 30
    encrypted: bool = False


class Neo4jGraphStore:
    """Armazenamento de grafos usando Neo4j."""
    
    def __init__(self, config: Neo4jConfig = None) -> None:
        self.config = config or Neo4jConfig()
        self.driver = None
        self._initialized = False
        self._lock = None
        
        logger.info("Neo4j Graph Store criado (URI: %s)", self.config.uri)
    
    def initialize(self) -> bool:
        """Inicializa a conexão com o Neo4j."""
        try:
            from neo4j import GraphDatabase
            
            self.driver = GraphDatabase.driver(
                self.config.uri,
                auth=(self.config.user, self.config.password),
                max_connection_pool_size=self.config.max_connection_pool_size,
                connection_timeout=self.config.connection_timeout,
                encrypted=self.config.encrypted,
            )
            
            with self.driver.session(database=self.config.database) as session:
                result = session.run("RETURN 1 as num")
                record = result.single()
                if record and record["num"] == 1:
                    self._initialized = True
                    self._create_constraints()
                    logger.info("Neo4j conectado com sucesso")
                    return True
            
            return False
            
        except ImportError:
            logger.warning("neo4j package não instalado. Instale com: pip install neo4j")
            return False
        except Exception as e:
            logger.error("Erro ao conectar com Neo4j: %s", str(e))
            return False
    
    def _create_constraints(self):
        """Cria constraints e índices no Neo4j."""
        try:
            with self.driver.session(database=self.config.database) as session:
                session.run("""
                    CREATE CONSTRAINT entity_id IF NOT EXISTS
                    FOR (e:Entity) REQUIRE e.id IS UNIQUE
                """)
                
                session.run("""
                    CREATE INDEX entity_name IF NOT EXISTS
                    FOR (e:Entity) ON (e.name)
                """)
                
                session.run("""
                    CREATE INDEX entity_type IF NOT EXISTS
                    FOR (e:Entity) ON (e.type)
                """)
                
                logger.debug("Constraints e índices criados no Neo4j")
        except Exception as e:
            logger.warning("Erro ao criar constraints: %s", str(e))
    
    def add_entity(self, entity_id: str, name: str, entity_type: str,
                   properties: Dict[str, Any] = None, embedding: List[float] = None):
        """Adiciona uma entidade ao grafo."""
        if not self._initialized:
            return False
        
        try:
            with self.driver.session(database=self.config.database) as session:
                query = """
                    MERGE (e:Entity {id: $id})
                    SET e.name = $name,
                        e.type = $type,
                        e.properties = $properties,
                        e.embedding = $embedding,
                        e.updated_at = timestamp()
                """
                
                session.run(query,
                    id=entity_id,
                    name=name,
                    type=entity_type,
                    properties=json.dumps(properties or {}),
                    embedding=embedding or [],
                )
                
                return True
                
        except Exception as e:
            logger.error("Erro ao adicionar entidade: %s", str(e))
            return False
    
    def add_relation(self, source_id: str, target_id: str, relation_type: str,
                    properties: Dict[str, Any] = None, weight: float = 1.0):
        """Adiciona uma relação ao grafo."""
        if not self._initialized:
            return False
        
        try:
            with self.driver.session(database=self.config.database) as session:
                query = """
                    MATCH (source:Entity {id: $source_id})
                    MATCH (target:Entity {id: $target_id})
                    MERGE (source)-[r:RELATION {type: $type}]->(target)
                    SET r.properties = $properties,
                        r.weight = $weight,
                        r.updated_at = timestamp()
                """
                
                session.run(query,
                    source_id=source_id,
                    target_id=target_id,
                    type=relation_type,
                    properties=json.dumps(properties or {}),
                    weight=weight,
                )
                
                return True
                
        except Exception as e:
            logger.error("Erro ao adicionar relação: %s", str(e))
            return False
    
    def find_paths(self, source_ids: List[str], target_ids: List[str],
                   max_depth: int = 3, limit: int = 10) -> List[Dict[str, Any]]:
        """Encontra caminhos entre entidades."""
        if not self._initialized:
            return []
        
        try:
            paths = []
            
            with self.driver.session(database=self.config.database) as session:
                for source_id in source_ids:
                    for target_id in target_ids:
                        query = """
                            MATCH path = shortestPath(
                                (source:Entity {id: $source_id})-[*1..%d]->(target:Entity {id: $target_id})
                            )
                            RETURN path, length(path) as path_length
                            LIMIT $limit
                        """ % max_depth
                        
                        result = session.run(query,
                            source_id=source_id,
                            target_id=target_id,
                            limit=limit,
                        )
                        
                        for record in result:
                            path = record["path"]
                            path_data = self._extract_path_data(path)
                            paths.append(path_data)
            
            paths.sort(key=lambda p: p.get("score", 0), reverse=True)
            return paths[:limit]
            
        except Exception as e:
            logger.error("Erro ao encontrar caminhos: %s", str(e))
            return []
    
    def _extract_path_data(self, path) -> Dict[str, Any]:
        """Extrai dados de um caminho do Neo4j."""
        entities = []
        relations = []
        
        for node in path.nodes:
            entity = {
                "id": node.get("id", ""),
                "name": node.get("name", ""),
                "type": node.get("type", ""),
                "properties": json.loads(node.get("properties", "{}")),
            }
            entities.append(entity)
        
        for rel in path.relationships:
            relation = {
                "source_id": rel.start_node.get("id", ""),
                "target_id": rel.end_node.get("id", ""),
                "type": rel.get("type", ""),
                "properties": json.loads(rel.get("properties", "{}")),
                "weight": rel.get("weight", 1.0),
            }
            relations.append(relation)
        
        path_length = len(relations)
        score = 1.0 / (path_length + 1) if path_length > 0 else 0
        
        return {
            "entities": entities,
            "relations": relations,
            "score": score,
            "length": path_length,
        }
    
    def get_entity_neighbors(self, entity_id: str, max_depth: int = 2,
                            limit: int = 50) -> List[Dict[str, Any]]:
        """Obtém vizinhos de uma entidade."""
        if not self._initialized:
            return []
        
        try:
            with self.driver.session(database=self.config.database) as session:
                query = """
                    MATCH (e:Entity {id: $entity_id})-[*1..%d]-(neighbor:Entity)
                    RETURN DISTINCT neighbor
                    LIMIT $limit
                """ % max_depth
                
                result = session.run(query,
                    entity_id=entity_id,
                    limit=limit,
                )
                
                neighbors = []
                for record in result:
                    neighbor = record["neighbor"]
                    neighbors.append({
                        "id": neighbor.get("id", ""),
                        "name": neighbor.get("name", ""),
                        "type": neighbor.get("type", ""),
                        "properties": json.loads(neighbor.get("properties", "{}")),
                    })
                
                return neighbors
                
        except Exception as e:
            logger.error("Erro ao obter vizinhos: %s", str(e))
            return []
    
    def search_entities(self, query: str, entity_type: str = None,
                       limit: int = 20) -> List[Dict[str, Any]]:
        """Busca entidades por nome ou tipo."""
        if not self._initialized:
            return []
        
        try:
            with self.driver.session(database=self.config.database) as session:
                if entity_type:
                    cypher_query = """
                        MATCH (e:Entity)
                        WHERE e.name CONTAINS $query AND e.type = $type
                        RETURN e
                        LIMIT $limit
                    """
                    result = session.run(cypher_query,
                        query=query,
                        type=entity_type,
                        limit=limit,
                    )
                else:
                    cypher_query = """
                        MATCH (e:Entity)
                        WHERE e.name CONTAINS $query
                        RETURN e
                        LIMIT $limit
                    """
                    result = session.run(cypher_query,
                        query=query,
                        limit=limit,
                    )
                
                entities = []
                for record in result:
                    entity = record["e"]
                    entities.append({
                        "id": entity.get("id", ""),
                        "name": entity.get("name", ""),
                        "type": entity.get("type", ""),
                        "properties": json.loads(entity.get("properties", "{}")),
                    })
                
                return entities
                
        except Exception as e:
            logger.error("Erro ao buscar entidades: %s", str(e))
            return []
    
    def count_entities(self) -> int:
        """Conta o número de entidades."""
        if not self._initialized:
            return 0
        
        try:
            with self.driver.session(database=self.config.database) as session:
                result = session.run("MATCH (e:Entity) RETURN count(e) as count")
                record = result.single()
                return record["count"] if record else 0
        except Exception as e:
            logger.error("Erro ao contar entidades: %s", str(e))
            return 0
    
    def count_relations(self) -> int:
        """Conta o número de relações."""
        if not self._initialized:
            return 0
        
        try:
            with self.driver.session(database=self.config.database) as session:
                result = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) as count")
                record = result.single()
                return record["count"] if record else 0
        except Exception as e:
            logger.error("Erro ao contar relações: %s", str(e))
            return 0
    
    def clear_graph(self):
        """Limpa todo o grafo."""
        if not self._initialized:
            return False
        
        try:
            with self.driver.session(database=self.config.database) as session:
                session.run("MATCH (n) DETACH DELETE n")
                logger.info("Grafo limpo com sucesso")
                return True
        except Exception as e:
            logger.error("Erro ao limpar grafo: %s", str(e))
            return False
    
    def export_graph(self) -> Dict[str, Any]:
        """Exporta o grafo completo."""
        if not self._initialized:
            return {}
        
        try:
            with self.driver.session(database=self.config.database) as session:
                entities_result = session.run("MATCH (e:Entity) RETURN e")
                entities = []
                for record in entities_result:
                    entity = record["e"]
                    entities.append({
                        "id": entity.get("id", ""),
                        "name": entity.get("name", ""),
                        "type": entity.get("type", ""),
                        "properties": json.loads(entity.get("properties", "{}")),
                    })
                
                relations_result = session.run("MATCH ()-[r:RELATION]->() RETURN r")
                relations = []
                for record in relations_result:
                    rel = record["r"]
                    relations.append({
                        "source_id": rel.start_node.get("id", ""),
                        "target_id": rel.end_node.get("id", ""),
                        "type": rel.get("type", ""),
                        "properties": json.loads(rel.get("properties", "{}")),
                        "weight": rel.get("weight", 1.0),
                    })
                
                return {
                    "entities": entities,
                    "relations": relations,
                    "entity_count": len(entities),
                    "relation_count": len(relations),
                }
                
        except Exception as e:
            logger.error("Erro ao exportar grafo: %s", str(e))
            return {}
    
    def close(self):
        """Fecha a conexão com o Neo4j."""
        if self.driver:
            self.driver.close()
            self._initialized = False
            logger.info("Conexão Neo4j fechada")


def create_neo4j_store(uri: str = None, user: str = None, password: str = None,
                      database: str = None) -> Neo4jGraphStore:
    """Cria uma instância do Neo4j Graph Store."""
    config = Neo4jConfig()
    
    if uri:
        config.uri = uri
    if user:
        config.user = user
    if password:
        config.password = password
    if database:
        config.database = database
    
    store = Neo4jGraphStore(config)
    return store