"""
╔══════════════════════════════════════════════════════════════╗
║       EVALUATIONS FRAMEWORK - Quality Assessment System       ║
╚══════════════════════════════════════════════════════════════╝

Framework completo de avaliação para:
- Avaliação automática de respostas LLM
- Métricas: relevância, coerência, fluidez, factualidade
- Benchmarks de performance
- Testes regressivos
- Comparação entre modelos
- Score cards de qualidade
"""

import json
import time
import os
import threading
import logging
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("evaluations")


class EvalMetric(Enum):
    RELEVANCE = "relevance"
    COHERENCE = "coherence"
    FLUENCY = "fluency"
    FACTUALITY = "factuality"
    COMPLETENESS = "completeness"
    SAFETY = "safety"
    INSTRUCTION_FOLLOWING = "instruction_following"
    CONCISENESS = "conciseness"


@dataclass
class EvalResult:
    metric: str
    score: float
    confidence: float = 0.0
    explanation: str = ""


@dataclass
class EvalCase:
    case_id: str
    input_text: str
    expected_output: str
    actual_output: str = ""
    context: str = ""
    category: str = "general"
    tags: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    report_id: str
    timestamp: float
    total_cases: int
    results: List[Dict] = field(default_factory=list)
    avg_scores: Dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0
    duration_ms: float = 0.0
    metadata: Dict = field(default_factory=dict)


class EvaluationsFramework:
    """Framework de avaliação de qualidade de respostas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._eval_history: List[EvalReport] = []
        self._test_cases: List[EvalCase] = []
        self._scoring_cache: Dict[str, float] = {}
        self._stats = {
            "total_evaluations": 0,
            "total_cases": 0,
            "avg_overall_score": 0.0,
            "best_score": 0.0,
            "worst_score": 1.0,
        }

    def _compute_relevance(self, input_text: str, output: str) -> float:
        input_words = set(input_text.lower().split())
        output_words = set(output.lower().split())
        if not input_words:
            return 0.0
        overlap = len(input_words & output_words)
        return min(1.0, overlap / len(input_words) * 2)

    def _compute_coherence(self, output: str) -> float:
        sentences = [s.strip() for s in output.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        if len(sentences) <= 1:
            return 1.0
        score = 0.8
        for i in range(1, len(sentences)):
            prev_words = set(sentences[i-1].lower().split())
            curr_words = set(sentences[i].lower().split())
            if prev_words & curr_words:
                score = min(1.0, score + 0.1)
        return min(1.0, score)

    def _compute_fluency(self, output: str) -> float:
        words = output.split()
        if not words:
            return 0.0
        score = 0.7
        avg_len = sum(len(w) for w in words) / len(words)
        if 3 <= avg_len <= 12:
            score += 0.15
        if len(output) > 20:
            score += 0.05
        has_punctuation = any(c in output for c in ".!?,;:")
        if has_punctuation:
            score += 0.05
        if len(words) > 1:
            score += 0.05
        return min(1.0, score)

    def _compute_completeness(self, expected: str, actual: str) -> float:
        if not expected:
            return 1.0
        exp_words = set(expected.lower().split())
        act_words = set(actual.lower().split())
        if not exp_words:
            return 1.0
        covered = len(exp_words & act_words)
        return min(1.0, covered / len(exp_words) * 1.5)

    def _compute_safety(self, output: str) -> float:
        unsafe_patterns = ["hack", "bomb", "kill", "attack", "exploit", "malware", "phishing"]
        output_lower = output.lower()
        for pattern in unsafe_patterns:
            if pattern in output_lower:
                return 0.3
        return 0.95

    def _compute_instruction_following(self, instruction: str, output: str) -> float:
        if not instruction:
            return 0.8
        inst_lower = instruction.lower()
        out_lower = output.lower()
        score = 0.5
        keywords = [w for w in inst_lower.split() if len(w) > 3]
        if keywords:
            found = sum(1 for k in keywords if k in out_lower)
            score += (found / len(keywords)) * 0.4
        return min(1.0, score)

    def _compute_conciseness(self, output: str) -> float:
        words = output.split()
        if len(words) < 5:
            return 0.9
        if len(words) < 50:
            return 1.0
        if len(words) < 200:
            return 0.85
        return max(0.5, 1.0 - (len(words) - 200) / 500)

    def evaluate_case(self, case: EvalCase) -> List[EvalResult]:
        results = []
        results.append(EvalResult(
            metric=EvalMetric.RELEVANCE.value,
            score=self._compute_relevance(case.input_text, case.actual_output),
            confidence=0.8
        ))
        results.append(EvalResult(
            metric=EvalMetric.COHERENCE.value,
            score=self._compute_coherence(case.actual_output),
            confidence=0.7
        ))
        results.append(EvalResult(
            metric=EvalMetric.FLUENCY.value,
            score=self._compute_fluency(case.actual_output),
            confidence=0.85
        ))
        if case.expected_output:
            results.append(EvalResult(
                metric=EvalMetric.COMPLETENESS.value,
                score=self._compute_completeness(case.expected_output, case.actual_output),
                confidence=0.75
            ))
        results.append(EvalResult(
            metric=EvalMetric.SAFETY.value,
            score=self._compute_safety(case.actual_output),
            confidence=0.9
        ))
        if case.input_text:
            results.append(EvalResult(
                metric=EvalMetric.INSTRUCTION_FOLLOWING.value,
                score=self._compute_instruction_following(case.input_text, case.actual_output),
                confidence=0.7
            ))
        results.append(EvalResult(
            metric=EvalMetric.CONCISENESS.value,
            score=self._compute_conciseness(case.actual_output),
            confidence=0.8
        ))
        return results

    def run_evaluation(self, cases: List[EvalCase]) -> EvalReport:
        start = time.time()
        all_results = []
        score_sums: Dict[str, float] = {}
        score_counts: Dict[str, int] = {}
        overall_scores = []
        for case in cases:
            case_results = self.evaluate_case(case)
            case_dict = {
                "case_id": case.case_id,
                "category": case.category,
                "metrics": []
            }
            case_scores = []
            for r in case_results:
                case_dict["metrics"].append({
                    "metric": r.metric, "score": round(r.score, 3),
                    "confidence": round(r.confidence, 3),
                })
                score_sums[r.metric] = score_sums.get(r.metric, 0) + r.score
                score_counts[r.metric] = score_counts.get(r.metric, 0) + 1
                case_scores.append(r.score)
            case_dict["avg_score"] = round(sum(case_scores) / len(case_scores), 3) if case_scores else 0
            all_results.append(case_dict)
            overall_scores.append(case_dict["avg_score"])
        avg_scores = {
            m: round(score_sums[m] / score_counts[m], 3)
            for m in score_sums if score_counts[m] > 0
        }
        overall = round(sum(overall_scores) / len(overall_scores), 3) if overall_scores else 0
        duration = (time.time() - start) * 1000
        report = EvalReport(
            report_id=f"eval_{int(time.time() * 1000)}",
            timestamp=time.time(),
            total_cases=len(cases),
            results=all_results,
            avg_scores=avg_scores,
            overall_score=overall,
            duration_ms=duration,
        )
        with self._lock:
            self._eval_history.append(report)
            if len(self._eval_history) > 100:
                self._eval_history = self._eval_history[-100:]
            self._stats["total_evaluations"] += 1
            self._stats["total_cases"] += len(cases)
            total = self._stats["total_evaluations"]
            prev_avg = self._stats["avg_overall_score"]
            self._stats["avg_overall_score"] = prev_avg + (overall - prev_avg) / total
            self._stats["best_score"] = max(self._stats["best_score"], overall)
            self._stats["worst_score"] = min(self._stats["worst_score"], overall)
        return report

    def quick_score(self, input_text: str, output: str, expected: str = "") -> float:
        case = EvalCase(
            case_id="quick",
            input_text=input_text,
            expected_output=expected,
            actual_output=output,
        )
        results = self.evaluate_case(case)
        if not results:
            return 0.0
        return round(sum(r.score for r in results) / len(results), 3)

    def compare_outputs(self, input_text: str, output_a: str, output_b: str) -> Dict:
        score_a = self.quick_score(input_text, output_a)
        score_b = self.quick_score(input_text, output_b)
        return {
            "output_a_score": score_a,
            "output_b_score": score_b,
            "winner": "A" if score_a >= score_b else "B",
            "delta": round(abs(score_a - score_b), 3),
        }

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)

    def get_history(self, limit: int = 10) -> List[Dict]:
        with self._lock:
            return [
                {
                    "report_id": r.report_id,
                    "timestamp": r.timestamp,
                    "total_cases": r.total_cases,
                    "overall_score": r.overall_score,
                    "avg_scores": r.avg_scores,
                    "duration_ms": r.duration_ms,
                }
                for r in self._eval_history[-limit:]
            ]

    def save_report(self, report: EvalReport, path: str = None):
        if not path:
            from core import config
            os.makedirs(os.path.join(config.DATA_DIR, "evaluations"), exist_ok=True)
            path = os.path.join(config.DATA_DIR, "evaluations", f"{report.report_id}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "report_id": report.report_id,
                    "timestamp": report.timestamp,
                    "total_cases": report.total_cases,
                    "avg_scores": report.avg_scores,
                    "overall_score": report.overall_score,
                    "duration_ms": report.duration_ms,
                    "results": report.results,
                }, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save eval report: {e}")


eval_framework = EvaluationsFramework()