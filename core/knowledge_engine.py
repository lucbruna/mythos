from core.rag_pipeline import rag_pipeline, RAGPipeline
from memory.memory_vector import memory_store, MemoryStore
from core.online_manager import online, OnlineManager


class KnowledgeEngine:
    def __init__(self) -> None:
        self.rag = rag_pipeline
        self.memory = memory_store
        self.online = online
        self.cache = {}

    def search(self, query: str, sources: list = None) -> dict:
        sources = sources or ["memory", "rag", "online"]
        results = {}
        if "memory" in sources:
            results["memory"] = self.memory.search(query, top_k=3)
        if "rag" in sources:
            results["rag"] = self.rag.query(query)
        if "online" in sources:
            results["online"] = self.online.search(query)
        return results

    def learn(self, content: str, tags: list = None, importance: float = 0.5) -> bool:
        self.memory.add(content=content, tags=tags or [], importance=importance)
        self.cache[hash(content)] = {"content": content, "tags": tags, "time": __import__("time").time()}
        return True

    def query(self, question: str) -> str:
        rag_result = self.rag.query(question)
        return rag_result

    def get_stats(self) -> dict:
        return {
            "memory_size": len(getattr(self.memory, "entries", [])),
            "cache_size": len(self.cache),
            "rag_ready": hasattr(self.rag, "query"),
            "online_available": hasattr(self.online, "search"),
        }


knowledge_engine = KnowledgeEngine()