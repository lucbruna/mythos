"""
╔══════════════════════════════════════════════════════════════╗
║        DEEP RESEARCH - Iterative Search Loop                ║
╚══════════════════════════════════════════════════════════════╝

Clone do Deep Research:
- Planeja busca -> Executa -> Replaneja baseado em findings
- Multiplas fontes de busca em paralelo
- Sintetiza resultados parciais em novo plano de busca
- Ate N iteracoes ate saturar conhecimento
"""

import time
import json
import logging
from typing import Optional, Callable, Dict, List, Any
from dataclasses import dataclass, field

logger = logging.getLogger("deep_research")


@dataclass
class SearchQuery:
    query: str
    source: str = "web"
    results: List[str] = field(default_factory=list)
    findings: List[str] = field(default_factory=list)
    depth: int = 0
    completed: bool = False


@dataclass
class ResearchPlan:
    topic: str
    goal: str
    queries: List[SearchQuery] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    conclusions: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    iteration: int = 0


@dataclass
class ResearchReport:
    topic: str
    summary: str = ""
    findings: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    confidence: float = 0.0
    gaps: List[str] = field(default_factory=list)
    iterations: int = 0
    duration: float = 0.0
    queries_executed: int = 0


class DeepResearchEngine:
    """
    Motor de pesquisa profunda iterativa (clone Deep Research).
    Planeja -> Executa -> Replaneja -> Satura.
    """

    def __init__(self, max_iterations: int = 5, max_queries_per_iter: int = 3) -> None:
        self.max_iterations = max_iterations
        self.max_queries_per_iter = max_queries_per_iter
        self.on_plan: Optional[Callable] = None
        self.on_search: Optional[Callable] = None
        self.on_finding: Optional[Callable] = None
        self.on_gap: Optional[Callable] = None

    def research(
        self,
        topic: str,
        goal: str,
        search_fn: Callable[[str], List[str]],
        plan_fn: Callable[[str, List[str], List[str]], List[str]],
        synthesize_fn: Callable[[str, List[str]], str],
    ) -> ResearchReport:
        start = time.time()
        report = ResearchReport(topic=topic)
        plan = ResearchPlan(topic=topic, goal=goal)
        all_findings: List[str] = []
        all_sources: List[str] = []
        explored_topics: set = set()

        for iteration in range(self.max_iterations):
            plan.iteration = iteration
            logger.info(f"Deep Research iter {iteration + 1}/{self.max_iterations}")

            gaps = plan.gaps if iteration > 0 else [f"Entender: {goal}"]
            current_findings = all_findings[-10:] if all_findings else []

            new_queries = plan_fn(topic, gaps, current_findings)
            new_queries = new_queries[:self.max_queries_per_iter]

            if not new_queries:
                logger.info("Nenhuma nova query gerada, saturando.")
                break

            if self.on_plan:
                self.on_plan(new_queries)

            iter_findings = []
            for q in new_queries:
                if q.lower() in explored_topics:
                    continue
                explored_topics.add(q.lower())

                sq = SearchQuery(query=q)
                plan.queries.append(sq)

                if self.on_search:
                    self.on_search(q)

                try:
                    results = search_fn(q)
                    sq.results = results[:5]
                    sq.completed = True
                    report.queries_executed += 1

                    for r in results:
                        if r not in all_sources:
                            all_sources.append(r)

                    if results:
                        finding = f"{q}: {results[0][:300]}"
                        sq.findings = [results[0][:500]]
                        iter_findings.append(finding)
                        all_findings.append(finding)

                        if self.on_finding:
                            self.on_finding(q, results[0][:200])
                except Exception as e:
                    logger.error(f"Search failed for '{q}': {e}")

            if not iter_findings:
                break

            new_gaps = self._identify_gaps(iter_findings, goal)
            plan.gaps = new_gaps

            if self.on_gap:
                self.on_gap(new_gaps)

            # Check saturation
            if len(new_gaps) <= 1 and iteration >= 2:
                break

        # Synthesize final report
        report.findings = all_findings
        report.sources = all_sources[:20]
        report.iterations = iteration + 1
        report.duration = time.time() - start
        report.summary = synthesize_fn(topic, all_findings)
        report.confidence = min(0.3 + (len(all_findings) * 0.05), 0.95)
        report.gaps = plan.gaps

        return report

    def _identify_gaps(self, findings: List[str], goal: str) -> List[str]:
        gaps = [
            f"Mais detalhes sobre: {goal}",
        ]
        for f in findings:
            if "?" in f or "nao encontrado" in f.lower() or "sem informacao" in f.lower():
                gaps.append(f)
        return gaps[:3]

    def format_report(self, report: ResearchReport) -> str:
        lines = [
            f"# 📊 Deep Research: {report.topic}",
            f"",
            f"**Sumario:** {report.summary[:500]}",
            f"",
            f"**Confianca:** {report.confidence:.0%}",
            f"**Iteracoes:** {report.iterations}",
            f"**Queries executadas:** {report.queries_executed}",
            f"**Fontes:** {len(report.sources)}",
            f"**Duracao:** {report.duration:.1f}s",
            f"",
        ]
        if report.findings:
            lines.append("---")
            lines.append("### Principais descobertas")
            for f in report.findings[:10]:
                lines.append(f"- {f[:250]}")
        if report.gaps:
            lines.append("---")
            lines.append("### Lacunas identificadas")
            for g in report.gaps:
                lines.append(f"- {g}")
        return "\n".join(lines)