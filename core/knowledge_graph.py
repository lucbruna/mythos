"""
Knowledge Graph - Entity and relationship extraction from conversations.
Stores entities as nodes and relationships as edges in a simple JSON graph.
"""
import os, json, time, re, logging, threading
from collections import defaultdict
from core import config

_logger = logging.getLogger(__name__)

class KnowledgeGraph:
    def __init__(self) -> None:
        self._nodes = {}
        self._edges = []
        self._lock = threading.Lock()
        self._file = os.path.join(config.DATA_DIR, "knowledge_graph.json")
        self._load()

    def add_entity(self, name: str, entity_type: str = "concept", properties: dict = None) -> str:
        eid = self._slugify(name)
        with self._lock:
            if eid in self._nodes:
                node = self._nodes[eid]
                node["updated_at"] = time.time()
                node["frequency"] = node.get("frequency", 0) + 1
                if properties:
                    node["properties"].update(properties)
            else:
                self._nodes[eid] = {
                    "id": eid, "name": name, "type": entity_type,
                    "properties": properties or {},
                    "frequency": 1,
                    "created_at": time.time(),
                    "updated_at": time.time(),
                }
            self._save()
        return eid

    def add_relation(self, source: str, target: str, relation: str, properties: dict = None):
        src_id = self._slugify(source)
        tgt_id = self._slugify(target)
        self.add_entity(source)
        self.add_entity(target)
        with self._lock:
            self._edges.append({
                "source": src_id, "target": tgt_id,
                "relation": relation.lower(),
                "properties": properties or {},
                "created_at": time.time(),
            })
            self._save()

    def extract_from_text(self, text: str, llm_chat=None):
        people = re.findall(r'\b([A-Z][a-záéíóúãõç]+ [A-Z][a-záéíóúãõç]+)\b', text)
        for p in people[:10]:
            self.add_entity(p, "person")

        techs = re.findall(r'\b(Python|JavaScript|TypeScript|React|Vue|Angular|Node|Docker|Kubernetes|AWS|GCP|Azure|TensorFlow|PyTorch|CUDA|GPU|API|REST|GraphQL|SQL|NoSQL|MongoDB|PostgreSQL|Redis)\b', text, re.IGNORECASE)
        for t in set(t.lower() for t in techs):
            self.add_entity(t.capitalize(), "technology")

        concepts = re.findall(r'(?:sobre|é um|é uma|conceito de)\s+([A-Za-záéíóúãõç]{3,})', text, re.IGNORECASE)
        for c in set(c.lower() for c in concepts):
            self.add_entity(c.capitalize(), "concept")

        uses = re.findall(r'([A-Za-z]{3,})\s+usa\s+([A-Za-z]{3,})', text, re.IGNORECASE)
        for src, tgt in uses:
            self.add_relation(src, tgt, "uses")

        is_relations = re.findall(r'([A-Za-z]{3,})\s+é\s+(?:um|uma)\s+([A-Za-z]{3,})', text, re.IGNORECASE)
        for src, tgt in is_relations:
            self.add_relation(src, tgt, "is_a")

        if llm_chat:
            prompt = f"""Extraia entidades e relações deste texto em formato JSON:
Texto: {text[:2000]}
Formato: {{"entities": [{{"name": "...", "type": "person/technology/concept/place"}}], "relations": [{{"source": "...", "target": "...", "relation": "..."}}]}}
Apenas JSON, sem explicações."""
            try:
                result = llm_chat([{"role": "user", "content": prompt}], max_tokens=1000)
                if not result or not result.strip():
                    return
                import json as _json
                result = re.sub(r'```json\s*|\s*```', '', result)
                data = _json.loads(result)
                for e in data.get("entities", []):
                    self.add_entity(e["name"], e.get("type", "concept"))
                for r in data.get("relations", []):
                    self.add_relation(r["source"], r["target"], r["relation"])
            except Exception:
                _logger.warning("except Exception suppressed", exc_info=True)

    def query(self, entity: str = None, relation: str = None, limit: int = 50) -> dict:
        with self._lock:
            nodes = list(self._nodes.values())
            if entity:
                eid = self._slugify(entity)
                nodes = [n for n in nodes if eid in n["id"] or entity.lower() in n["name"].lower()]
            nodes = sorted(nodes, key=lambda n: n.get("frequency", 0), reverse=True)[:limit]

            edges = self._edges[:]
            if relation:
                edges = [e for e in edges if relation.lower() in e["relation"]]

            return {"nodes": nodes, "edges": edges[:limit], "total_nodes": len(self._nodes)}

    def get_stats(self) -> dict:
        with self._lock:
            type_counts = defaultdict(int)
            for n in self._nodes.values():
                type_counts[n.get("type", "unknown")] += 1
            return {
                "total_entities": len(self._nodes),
                "total_relations": len(self._edges),
                "by_type": dict(type_counts),
            }

    def to_json(self) -> dict:
        with self._lock:
            return {"nodes": list(self._nodes.values()), "edges": self._edges}

    def _slugify(self, name: str) -> str:
        s = name.lower().strip()
        s = re.sub(r'[^a-z0-9áéíóúãõç\s-]', '', s)
        s = re.sub(r'\s+', '-', s)
        return s[:50]

    def _load(self):
        if os.path.exists(self._file):
            try:
                with open(self._file, encoding='utf-8') as f:
                    data = json.load(f)
                self._nodes = {n["id"]: n for n in data.get("nodes", [])}
                self._edges = data.get("edges", [])
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                corrupted = self._file + ".corrupted"
                try:
                    os.replace(self._file, corrupted)
                except OSError:
                    pass
                _logger.warning("Knowledge graph corrompido em %s: %s. Renomeado para %s.", self._file, e, corrupted)
            except Exception as e:
                _logger.warning("Erro ao carregar knowledge graph de %s: %s", self._file, e)

    def _save(self):
        tmp = self._file + ".tmp"
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({"nodes": list(self._nodes.values()), "edges": self._edges}, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._file)

knowledge_graph = KnowledgeGraph()