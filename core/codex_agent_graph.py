"""
╔══════════════════════════════════════════════════════════════╗
║   CODEX AGENT GRAPH STORE - Execution Trace Graph           ║
╚══════════════════════════════════════════════════════════════╝

Clone do Agent Graph Store do Codex CLI:
- Grafo direcionado de execucao do agente
- Cada tool call, file edit, reasoning step = node
- Arestas = causalidade (por que este node foi criado)
- Query por tipo, duracao, resultado
- Usado para debugging, replay e analise
"""

import time
import json
import uuid
import logging
from typing import Optional, List, Dict, Any, Set
from dataclasses import dataclass, field

logger = logging.getLogger("codex_agent_graph")


@dataclass
class GraphNode:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: str = "thought"  # thought | tool_call | tool_result | file_edit | error | decision
    label: str = ""
    content: str = ""
    metadata: Dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    duration: float = 0.0
    parent_id: Optional[str] = None


@dataclass
class GraphEdge:
    source_id: str
    target_id: str
    relationship: str = "causes"  # causes | continues | responds_to | alternatives
    weight: float = 1.0


class AgentGraphStore:
    """
    Grafo de execucao do agente (clone Agent Graph Store do Codex).
    Armazena e consulta traces de execucao como grafo direcionado.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: List[GraphEdge] = []
        self._current_session: Optional[str] = None
        self._current_parent: Optional[str] = None
        self._depth = 0

    def start_session(self, label: str = "Sessao") -> str:
        node = GraphNode(type="session_start", label=label)
        self._nodes[node.id] = node
        self._current_session = node.id
        self._current_parent = node.id
        self._depth = 0
        return node.id

    def add_node(self, type: str, label: str, content: str = "",
                 metadata: Dict = None, duration: float = 0.0) -> str:
        node = GraphNode(
            type=type, label=label, content=content[:2000],
            metadata=metadata or {}, duration=duration,
            parent_id=self._current_parent,
        )
        self._nodes[node.id] = node

        if self._current_parent:
            self._edges.append(GraphEdge(
                source_id=self._current_parent,
                target_id=node.id,
                relationship=self._get_relationship(type),
            ))
        self._current_parent = node.id
        return node.id

    def add_tool_call(self, name: str, params: Dict, duration: float = 0.0) -> str:
        return self.add_node(
            type="tool_call", label=name,
            content=json.dumps(params, default=str)[:500],
            metadata={"tool": name, "params_count": len(params)},
            duration=duration,
        )

    def add_tool_result(self, name: str, result: Any, duration: float = 0.0) -> str:
        return self.add_node(
            type="tool_result", label=f"Result: {name}",
            content=str(result)[:1000],
            metadata={"tool": name},
            duration=duration,
        )

    def add_file_edit(self, path: str, operation: str, success: bool) -> str:
        return self.add_node(
            type="file_edit", label=f"{operation}: {path}",
            metadata={"path": path, "operation": operation, "success": success},
        )

    def add_decision(self, label: str, reasoning: str = "") -> str:
        return self.add_node(
            type="decision", label=label, content=reasoning,
        )

    def add_error(self, error: str, source: str = "") -> str:
        return self.add_node(
            type="error", label=source or "Error",
            content=str(error)[:500],
        )

    def pop_parent(self):
        self._current_parent = self._nodes.get(self._current_parent, GraphNode()).parent_id

    def _get_relationship(self, node_type: str) -> str:
        return {
            "thought": "continues",
            "tool_call": "causes",
            "tool_result": "responds_to",
            "file_edit": "causes",
            "error": "alternatives",
            "decision": "continues",
        }.get(node_type, "causes")

    def get_path(self, from_id: str = None, to_id: str = None) -> List[GraphNode]:
        """Retorna caminho entre dois nodes (BFS simples)."""
        start = from_id or self._current_session
        if not start:
            return []

        # BFS
        visited = set()
        queue = [[start]]
        while queue:
            path = queue.pop(0)
            node = path[-1]
            if node == to_id:
                return [self._nodes[n] for n in path if n in self._nodes]
            if node in visited:
                continue
            visited.add(node)
            for edge in self._edges:
                if edge.source_id == node and edge.target_id not in visited:
                    queue.append(path + [edge.target_id])
        return []

    def get_children(self, node_id: str) -> List[GraphNode]:
        children_ids = [
            e.target_id for e in self._edges
            if e.source_id == node_id
        ]
        return [self._nodes[n] for n in children_ids if n in self._nodes]

    def query(self, node_type: str = None, label_contains: str = "",
              limit: int = 20) -> List[GraphNode]:
        results = []
        for node in self._nodes.values():
            if node_type and node.type != node_type:
                continue
            if label_contains and label_contains.lower() not in node.label.lower():
                continue
            results.append(node)
        return sorted(results, key=lambda n: n.created_at, reverse=True)[:limit]

    def get_timeline(self) -> List[Dict]:
        sorted_nodes = sorted(self._nodes.values(), key=lambda n: n.created_at)
        return [
            {
                "id": n.id, "type": n.type, "label": n.label,
                "content": n.content[:200],
                "duration": round(n.duration, 2),
                "depth": self._depth_of(n.id),
            }
            for n in sorted_nodes
        ]

    def get_stats(self) -> Dict:
        types = {}
        for n in self._nodes.values():
            types[n.type] = types.get(n.type, 0) + 1
        return {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "by_type": types,
            "tool_calls": types.get("tool_call", 0),
            "errors": types.get("error", 0),
            "file_edits": types.get("file_edit", 0),
        }

    def _depth_of(self, node_id: str) -> int:
        depth = 0
        current = node_id
        visited = set()
        while current and current not in visited:
            visited.add(current)
            parent = self._nodes.get(current, GraphNode()).parent_id
            if parent:
                depth += 1
                current = parent
            else:
                break
        return depth

    def export_json(self) -> Dict:
        return {
            "nodes": [
                {"id": n.id, "type": n.type, "label": n.label,
                 "content": n.content[:200], "duration": n.duration}
                for n in self._nodes.values()
            ],
            "edges": [
                {"source": e.source_id, "target": e.target_id,
                 "relation": e.relationship}
                for e in self._edges
            ],
        }


agent_graph = AgentGraphStore()