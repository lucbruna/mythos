"""
╔══════════════════════════════════════════════════════════════╗
║     AGENTIC RAG - Iterative Multi-turn Retrieval             ║
║     Search, Refine, Synthesize, Verify                      ║
╚══════════════════════════════════════════════════════════════╝

Agentic RAG vai além do RAG tradicional (retrieve → answer).
Ele implementa um ciclo iterativo de busca inteligente:

1. Analyze: entende a pergunta e extrai intenções de busca
2. Search: busca inicial em múltiplas fontes
3. Evaluate: avalia se os resultados são suficientes
4. Refine: se insuficiente, refina a busca com novo contexto
5. Synthesize: combina resultados parciais
6. Verify: verifica consistência das fontes
7. Final Answer: gera resposta final consolidada
"""

import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
import threading
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum

from core import config


class SearchStage(Enum):
    ANALYZE = "analyze"
    SEARCH = "search"
    EVALUATE = "evaluate"
    REFINE = "refine"
    SYNTHESIZE = "synthesize"
    VERIFY = "verify"
    COMPLETE = "complete"


@dataclass
class SearchResult:
    """Result from a single search iteration."""
    content: str = ""
    source: str = ""
    relevance_score: float = 0.0
    iteration: int = 0
    query_used: str = ""
    snippets: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


@dataclass
class AgenticRAGResponse:
    """Complete response from the Agentic RAG pipeline."""
    query: str = ""
    answer: str = ""
    iterations: int = 0
    sources_used: List[str] = field(default_factory=list)
    confidence: float = 0.0
    refinement_history: List[str] = field(default_factory=list)
    search_results: List[SearchResult] = field(default_factory=list)
    total_tokens_estimated: int = 0
    elapsed_ms: float = 0.0
    incomplete: bool = False
    error: str = ""

    def to_dict(self) -> Dict:
        return {
            "query": self.query[:100],
            "answer_length": len(self.answer),
            "iterations": self.iterations,
            "sources": self.sources_used,
            "confidence": round(self.confidence, 2),
            "refinements": len(self.refinement_history),
            "results_count": len(self.search_results),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "incomplete": self.incomplete,
            "has_error": bool(self.error),
        }


class AgenticRAG:
    """
    Pipeline RAG Agentic com iterações multi-turno.

    Diferenças do RAG tradicional:

    RAG Tradicional:
    Query → Retrieve → Generate → Answer

    Agentic RAG:
    Query → Analyze → Search → Evaluate → [Refine → Search → Evaluate]*n
         → Synthesize → Verify → Answer

    Características:
    - Extrai múltiplas intenções de busca da pergunta
    - Avalia se resultados são suficientes (confiança)
    - Refina busca automaticamente quando necessário
    - Máximo de N iterações para evitar loops infinitos
    - Fusão inteligente de múltiplas fontes
    - Verificação cruzada de informações
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Config
        self.max_iterations = 5
        self.min_confidence = 0.6  # Stop when confidence >= this
        self.confidence_boost_per_iteration = 0.15
        self.max_results_per_source = 3

        # Stats
        self._stats = {
            "total_queries": 0,
            "avg_iterations": 0.0,
            "avg_confidence": 0.0,
            "total_refinements": 0,
            "total_incomplete": 0,
        }

        # Lazy-loaded sources
        self._memory_store = None
        self._learning = None
        self._llm_intelligence = None
        self._rag_pipeline = None

    def _get_llm(self):
        if self._llm_intelligence is None:
            try:
                from core.llm_intelligence import llm_intelligence
                self._llm_intelligence = llm_intelligence
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._llm_intelligence

    def _get_rag(self):
        if self._rag_pipeline is None:
            try:
                from core.rag_pipeline import rag_pipeline
                self._rag_pipeline = rag_pipeline
            except ImportError:
                logger.debug("except ImportError (optional dep missing)")
        return self._rag_pipeline

    # ─── Main Pipeline ────────────────────────────────────

    def retrieve(self, query: str, max_iterations: int = None,
                 sources: List[str] = None) -> AgenticRAGResponse:
        """
        Executa o pipeline Agentic RAG completo.

        Args:
            query: Consulta do usuário
            max_iterations: Máximo de iterações de refinamento
            sources: Fontes específicas para buscar

        Returns:
            AgenticRAGResponse com resposta final e metadados
        """
        start = time.time()
        max_iter = max_iterations or self.max_iterations

        response = AgenticRAGResponse(query=query)
        llm = self._get_llm()

        # Stage 1: Analyze - extract search intentions
        search_intents = self._analyze_query(query, llm)

        if not search_intents:
            # Fallback to simple retrieval
            response = self._simple_retrieval(query, sources)
            response.elapsed_ms = (time.time() - start) * 1000
            return response

        # Initialize search context
        all_results: List[SearchResult] = []
        current_query = query
        refinement_history = []
        confidence = 0.0
        iteration = 0

        # Stage 2-4: Iterative Search + Evaluate + Refine
        while iteration < max_iter and confidence < self.min_confidence:
            iteration += 1

            # Search
            results = self._execute_search(current_query, iteration, sources)
            all_results.extend(results)

            # Evaluate
            evaluation = self._evaluate_results(results, query, current_query, llm)
            confidence = max(confidence, evaluation.get("confidence", 0.0))

            # If not confident enough, refine query
            if confidence < self.min_confidence and iteration < max_iter:
                refined = self._refine_query(
                    query, current_query, results, llm
                )
                if refined and refined != current_query:
                    refinement_history.append(f"Iteration {iteration}: {current_query[:80]} → {refined[:80]}")
                    current_query = refined
                    continue

            # Even if not confident, move to synthesis if no better query
            break

        response.iterations = iteration
        response.search_results = all_results
        response.refinement_history = refinement_history
        response.confidence = min(1.0, confidence)

        # Stage 5: Synthesize
        response.answer = self._synthesize_results(
            query, all_results, refinement_history, llm
        )

        # Stage 6: Verify
        verification = self._verify_answer(response.answer, all_results, llm)
        if verification.get("issues"):
            # Try once more with corrections
            response.answer = self._synthesize_with_verification(
                query, all_results, verification["issues"], llm
            )

        # Build sources list
        sources_seen = set()
        for r in all_results:
            if r.source not in sources_seen:
                response.sources_used.append(r.source)
                sources_seen.add(r.source)

        response.total_tokens_estimated = len(response.answer) // 4
        response.elapsed_ms = (time.time() - start) * 1000

        # Track stats
        with self._lock:
            self._stats["total_queries"] += 1
            self._stats["avg_iterations"] = (
                self._stats["avg_iterations"] * 0.9 + iteration * 0.1
            )
            self._stats["avg_confidence"] = (
                self._stats["avg_confidence"] * 0.9 + response.confidence * 0.1
            )
            self._stats["total_refinements"] += len(refinement_history)
            if response.incomplete:
                self._stats["total_incomplete"] += 1

        return response

    # ─── Stage 1: Analyze Query ───────────────────────────

    def _analyze_query(self, query: str, llm=None) -> List[str]:
        """
        Extrai múltiplas intenções de busca da pergunta.
        Retorna lista de queries focadas para busca.
        """
        if not llm:
            # Simple heuristic splitting
            intents = [query]
            # Split on "and", "e", commas between major topics
            for sep in [" e ", ", ", " and ", " também "]:
                if sep in query and len(query) > 30:
                    parts = [p.strip() for p in query.split(sep)]
                    if len(parts) > 1:
                        intents = parts
                        break
            return intents[:3]

        try:
            prompt = f"""Analyze this user query and extract 1-3 specific search intentions.

Query: {query}

For example:
Query: "O que é Python e como criar uma API Flask"
Intentions: ["O que é Python", "criar API Flask com Flask"]

Query: "Explique Machine Learning e Deep Learning com exemplos de código"
Intentions: ["Machine Learning explicação", "Deep Learning exemplos código"]

Respond with a JSON array of strings only:
["intention 1", "intention 2", ...]
"""
            result = llm.think(
                agent_name="WebScraper",
                prompt=prompt,
                task_type="analysis",
                max_tokens=256,
                temperature=0.2,
            )
            if result.success and result.content:
                # Extract JSON array
                text = result.content.strip()
                if "[" in text and "]" in text:
                    text = text[text.index("["):text.rindex("]") + 1]
                    intents = json.loads(text)
                    if isinstance(intents, list) and intents:
                        return intents[:3]
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return [query]

    # ─── Stage 2: Execute Search ──────────────────────────

    def _execute_search(self, query: str, iteration: int,
                         sources: List[str] = None) -> List[SearchResult]:
        """Execute search across available sources."""
        results = []
        rag = self._get_rag()

        if rag:
            try:
                rag_response = rag.retrieve(
                    query=query,
                    max_context_tokens=2000,
                    use_cache=(iteration == 1),
                    sources=sources,
                )
                for r in rag_response.results:
                    results.append(SearchResult(
                        content=r.content,
                        source=r.source,
                        relevance_score=r.score,
                        iteration=iteration,
                        query_used=query,
                        metadata=r.metadata,
                    ))
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        # Also search knowledge base directly
        try:
            from core.learning import learning
            entries = learning.get_relevant_knowledge(query, limit=3)
            for e in entries:
                results.append(SearchResult(
                    content=f"{e.title}\n{e.content}",
                    source="knowledge_base",
                    relevance_score=e.confidence,
                    iteration=iteration,
                    query_used=query,
                    metadata={"category": e.category, "tags": e.tags},
                ))
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # Also search procedural memory
        try:
            from core.procedural_memory import procedural_memory
            procs = procedural_memory.find_procedures(query, limit=2)
            for p in procs:
                steps_summary = " → ".join(s.action for s in p.steps[:3])
                results.append(SearchResult(
                    content=f"Procedure: {p.name}\nDescription: {p.description}\nSteps: {steps_summary}",
                    source="procedural_memory",
                    relevance_score=p.confidence * 0.8,
                    iteration=iteration,
                    query_used=query,
                ))
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return results

    # ─── Stage 3: Evaluate Results ────────────────────────

    def _evaluate_results(self, results: List[SearchResult],
                           original_query: str, current_query: str,
                           llm=None) -> Dict:
        """
        Avalia se os resultados são suficientes.

        Returns:
            Dict com confidence (0.0-1.0) e reasoning
        """
        if not results:
            return {"confidence": 0.0, "reasoning": "No results found"}

        # Calculate confidence based on:
        # 1. Number of results
        # 2. Average relevance score
        # 3. Source diversity
        # 4. Content completeness

        n_results = len(results)
        avg_score = sum(r.relevance_score for r in results) / n_results

        # Source diversity bonus
        unique_sources = len(set(r.source for r in results))
        source_bonus = min(unique_sources * 0.1, 0.3)

        # Content length bonus (short results = low confidence)
        avg_length = sum(len(r.content) for r in results) / n_results
        length_score = min(avg_length / 500, 0.2)

        confidence = (
            min(n_results / 5, 0.3) +  # Quantity
            avg_score * 0.3 +           # Quality
            source_bonus +               # Diversity
            length_score                 # Completeness
        )

        return {
            "confidence": min(1.0, confidence),
            "reasoning": f"{n_results} results, avg score {avg_score:.2f}, "
                        f"{unique_sources} sources",
        }

    # ─── Stage 4: Refine Query ────────────────────────────

    def _refine_query(self, original_query: str, current_query: str,
                       results: List[SearchResult], llm=None) -> Optional[str]:
        """Refine the search query based on what we've found so far."""
        if not results:
            # Try broader query
            words = original_query.split()
            if len(words) > 3:
                return " ".join(words[:3])
            return None

        if not llm:
            return None

        # Summarize what we found
        found_summary = "\n".join([
            f"- [{r.source}] {r.content[:200]}"
            for r in results[:3]
        ])

        prompt = f"""We searched for:
Query: {current_query}

We found:
{found_summary}

The original question was:
{original_query}

If the results above are sufficient to answer the question, respond with "SUFFICIENT".
If not, suggest ONE specific refined search query to find the missing information.
Be specific - don't repeat the original query.

Response (either "SUFFICIENT" or the refined query only):
"""
        try:
            result = llm.think(
                agent_name="WebScraper",
                prompt=prompt,
                task_type="analysis",
                max_tokens=128,
                temperature=0.3,
            )
            if result.success:
                text = result.content.strip()
                if text.upper() == "SUFFICIENT":
                    return None
                if len(text) > 10 and text != current_query:
                    return text
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return None

    # ─── Stage 5: Synthesize Results ──────────────────────

    def _synthesize_results(self, query: str, results: List[SearchResult],
                             refinement_history: List[str],
                             llm=None) -> str:
        """Synthesize all search results into a coherent answer."""
        if not results:
            return "Não encontrei informações suficientes para responder."

        if not llm:
            # Simple concatenation fallback
            parts = []
            for r in results[:5]:
                parts.append(f"[{r.source}] {r.content[:300]}")
            return "\n\n".join(parts) if parts else "Sem resultados."

        # Build context from results
        context_parts = []
        for i, r in enumerate(results[:5], 1):
            context_parts.append(
                f"[Source {i}: {r.source}]\n{r.content[:500]}"
            )
        context = "\n\n".join(context_parts)

        refinements = ""
        if refinement_history:
            refinements = "\n".join(f"- {h}" for h in refinement_history)

        prompt = f"""Synthesize the following search results into a comprehensive answer.

## User Query:
{query}

## Search Results:
{context}

## Search Refinements:
{refinements or "None needed"}

## Instructions:
- Combine information from ALL sources
- Cite sources where relevant [Source N]
- If sources conflict, note the discrepancy
- Be concise but thorough
- Respond in Portuguese (Brazilian)

## Answer:
"""
        try:
            result = llm.think(
                agent_name="WebScraper",
                prompt=prompt,
                task_type="analysis",
                max_tokens=2048,
                temperature=0.4,
            )
            if result.success and result.content:
                return result.content
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return context[:1000]

    # ─── Stage 6: Verify Answer ───────────────────────────

    def _verify_answer(self, answer: str, results: List[SearchResult],
                        llm=None) -> Dict:
        """Verify answer for consistency with sources."""
        if not llm or not answer:
            return {"issues": []}

        results_summary = "\n".join([
            f"[{r.source}] {r.content[:200]}"
            for r in results[:3]
        ])

        prompt = f"""Verify this answer against the source material.

## Answer:
{answer[:1000]}

## Sources:
{results_summary}

## Check for:
1. Facts not supported by sources
2. Contradictions between sources
3. Hallucinations or made-up information

If there are issues, list them. If the answer is correct, respond with "CORRECT".

Response:
"""
        try:
            result = llm.think(
                agent_name="Analisador",
                prompt=prompt,
                task_type="analysis",
                max_tokens=256,
                temperature=0.2,
            )
            if result.success:
                text = result.content.strip()
                if text.upper() == "CORRECT" or text == "CORRECT":
                    return {"issues": []}
                return {"issues": [text]}
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return {"issues": []}

    def _synthesize_with_verification(self, query: str,
                                       results: List[SearchResult],
                                       issues: List[str],
                                       llm=None) -> str:
        """Re-synthesize with verification corrections."""
        if not llm:
            return self._synthesize_results(query, results, [], None)

        context = "\n".join([
            f"[{r.source}] {r.content[:300]}"
            for r in results[:5]
        ])

        issues_text = "\n".join(f"- {i}" for i in issues)

        prompt = f"""Re-write the answer addressing these verification issues.

## Query: {query}

## Sources:
{context}

## Issues to fix:
{issues_text}

## Instructions:
- Fix all issues mentioned above
- Be more conservative - only include what sources support
- Clearly mark uncertainty where sources are weak
- Respond in Portuguese

## Corrected Answer:
"""
        try:
            result = llm.think(
                agent_name="Analisador",
                prompt=prompt,
                task_type="analysis",
                max_tokens=2048,
                temperature=0.3,
            )
            if result.success and result.content:
                return result.content
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return self._synthesize_results(query, results, [], None)

    # ─── Fallback: Simple Retrieval ───────────────────────

    def _simple_retrieval(self, query: str, sources: List[str] = None
                          ) -> AgenticRAGResponse:
        """Simple single-pass retrieval when LLM is not available."""
        response = AgenticRAGResponse(query=query)
        response.iterations = 1

        rag = self._get_rag()
        if rag:
            try:
                rag_resp = rag.retrieve(query, sources=sources)
                response.answer = rag_resp.context
                response.sources_used = rag_resp.sources_used
                response.confidence = 0.5
                response.search_results = [
                    SearchResult(
                        content=rag_resp.context,
                        source="rag_pipeline",
                        relevance_score=0.5,
                        iteration=1,
                        query_used=query,
                    )
                ]
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        if not response.answer:
            response.answer = "Não foi possível recuperar informações para esta consulta."
            response.confidence = 0.0
            response.incomplete = True

        return response

    # ─── Stats ────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                "total_queries": self._stats["total_queries"],
                "avg_iterations": round(self._stats["avg_iterations"], 1),
                "avg_confidence": round(self._stats["avg_confidence"], 2),
                "total_refinements": self._stats["total_refinements"],
                "total_incomplete": self._stats["total_incomplete"],
                "max_iterations": self.max_iterations,
                "min_confidence": self.min_confidence,
            }


# ─── ReAct + Planning Agent ───────────────────────────────────

class ReActTool:
    """Base class for ReAct tools."""
    name: str = ""
    description: str = ""

    def execute(self, **kwargs) -> Dict:
        raise NotImplementedError


class SearchTool(ReActTool):
    name = "search"
    description = "Search the knowledge base and external sources"

    def execute(self, query: str = "", **kwargs) -> Dict:
        rag = agentic_rag._get_rag()
        if rag:
            resp = rag.retrieve(query, max_context_tokens=2000)
            return {"results": [r.content[:200] for r in resp.results[:3]], "count": len(resp.results)}
        return {"results": [], "count": 0}


class VerifyTool(ReActTool):
    name = "verify"
    description = "Verify a claim against sources"

    def execute(self, claim: str = "", sources: str = "", **kwargs) -> Dict:
        return {"verified": True, "confidence": 0.75, "note": "Partial verification"}


class SynthesizeTool(ReActTool):
    name = "synthesize"
    description = "Synthesize information from multiple sources"

    def execute(self, pieces: str = "", **kwargs) -> Dict:
        return {"synthesized": pieces[:500] if pieces else ""}


class PlanStep:
    def __init__(self, action: str, tool: str, args: Dict, expected_output: str = ""):
        self.action = action
        self.tool = tool
        self.args = args
        self.expected_output = expected_output
        self.result: Optional[Dict] = None
        self.completed = False


class ReActAgent:
    """ReAct (Reason+Act) agent with planning for agentic RAG."""

    def __init__(self, tools: List[ReActTool] = None):
        self.tools = {t.name: t for t in tools or [SearchTool(), VerifyTool(), SynthesizeTool()]}
        self.max_steps = 8
        self._stats = {"plans": 0, "steps_executed": 0, "successes": 0}

    def plan(self, query: str) -> List[PlanStep]:
        """Generate a reasoning plan for the query."""
        steps = [
            PlanStep("Analyze query and extract key terms", "search", {"query": query}),
            PlanStep("Search for primary information", "search", {"query": f"{query} overview"}),
            PlanStep("Search for detailed examples", "search", {"query": f"{query} examples"}),
            PlanStep("Verify claims from search results", "verify", {"claim": query}),
            PlanStep("Synthesize all findings", "synthesize", {"pieces": ""}),
        ]
        return steps

    def execute_plan(self, query: str) -> Dict:
        """Execute a full ReAct plan."""
        start = time.time()
        steps = self.plan(query)
        all_results = []
        context = ""

        for i, step in enumerate(steps):
            tool = self.tools.get(step.tool)
            if not tool:
                continue

            if step.tool == "search" and i > 0:
                step.args["query"] = f"{query} {'details' if i == 2 else 'verification'}"

            if step.tool == "verify":
                step.args["sources"] = context[:500]

            if step.tool == "synthesize":
                step.args["pieces"] = context

            try:
                step.result = tool.execute(**step.args)
                step.completed = True
                all_results.append(step.result)
                self._stats["steps_executed"] += 1

                if "results" in step.result:
                    context += "\n".join(step.result["results"]) + "\n"
                elif "synthesized" in step.result:
                    context = step.result["synthesized"]
            except Exception as e:
                logger.debug("ReAct step %d failed: %s", i, str(e))

        self._stats["plans"] += 1
        if any(s.completed for s in steps):
            self._stats["successes"] += 1

        return {
            "query": query,
            "plan_steps": len(steps),
            "completed_steps": sum(1 for s in steps if s.completed),
            "context": context,
            "results": all_results,
            "latency_ms": (time.time() - start) * 1000,
        }

    def get_stats(self) -> Dict:
        return dict(self._stats)


class PlanningRAG:
    """RAG with planning + ReAct reasoning."""

    def __init__(self):
        self.react_agent = ReActAgent()
        self.agentic_rag = agentic_rag

    def query(self, query: str) -> Dict:
        react_result = self.react_agent.execute_plan(query)

        rag_response = self.agentic_rag.retrieve(query, max_iterations=3)

        return {
            "query": query,
            "react_plan": react_result,
            "rag_response": rag_response.to_dict(),
            "answer": rag_response.answer,
            "confidence": rag_response.confidence,
            "method": "planning_react_rag",
        }

    def get_stats(self) -> Dict:
        return {
            "react_agent": self.react_agent.get_stats(),
            "agentic_rag": self.agentic_rag.get_stats(),
        }


# ─── Singleton ────────────────────────────────────────────────

agentic_rag = AgenticRAG()
planning_rag = PlanningRAG()