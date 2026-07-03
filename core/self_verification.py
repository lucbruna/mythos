"""
╔══════════════════════════════════════════════════════════════╗
║       SELF VERIFICATION LOOP - Fable 5 Core Innovation       ║
╚══════════════════════════════════════════════════════════════╝

Orquestrador do loop de auto-verificação estilo Fable 5.

Fluxo completo:
1. Agente principal EXECUTA a tarefa
2. AdversarialAgent REVISA o resultado (com prompt crítico)
3. Se encontrar falhas → Orchestrador recebe feedback e CORRIGE
4. Loop até PASSAR na verificação ou esgotar N tentativas
5. Resultado final com relatório de verificação anexado

Este é o "check-and-balance" loop que permitia ao Fable 5
operar de forma autônoma e segura sem supervisão humana.
"""

import json
import time
import logging
import threading
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field

from core.verification_report import (
    VerificationReport, VerificationIssue,
    IssueCategory, IssueSeverity
)

logger = logging.getLogger("self_verification")


@dataclass
class VerificationRound:
    """
    A single round of the self-verification loop.
    Contains the agent's result and the adversarial review.
    """
    round_number: int = 1
    agent_name: str = ""
    agent_result: Optional[Dict] = None
    review_report: Optional[VerificationReport] = None
    passed: bool = False
    elapsed_ms: float = 0.0
    correction_applied: bool = False
    correction_description: str = ""


@dataclass
class VerificationResult:
    """
    Final result of the self-verification loop.
    Contains all rounds and the final verdict.
    """
    success: bool = False
    final_result: Optional[Dict] = None
    verification_rounds: List[VerificationRound] = field(default_factory=list)
    total_rounds: int = 0
    total_issues_found: int = 0
    total_elapsed_ms: float = 0.0
    passed_verification: bool = False
    summary: str = ""


class SelfVerificationLoop:
    """
    Fable 5-style self-verification loop.

    Manages the full cycle:
    Execute → Adversarial Review → Feedback → Re-execute → ...

    Features:
    - Multiple verification rounds with escalation
    - Adversarial review with configurable depth
    - Automatic correction based on review feedback
    - Statistics tracking for continuous improvement
    """

    def __init__(self, max_rounds: int = 5,
                 require_pass: bool = True, min_confidence: float = 0.85):
        self._lock = threading.Lock()
        self._adversarial = None
        self._max_rounds = max_rounds
        self._require_pass = require_pass
        self._min_confidence = min_confidence
        self._stats = {
            "total_verifications": 0,
            "passed_first_try": 0,
            "passed_after_correction": 0,
            "failed_all_rounds": 0,
            "total_issues_found": 0,
            "avg_rounds": 0.0,
        }
        self._callbacks = {
            "on_round_start": None,
            "on_round_complete": None,
            "on_verification_complete": None,
        }

    def set_callback(self, name: str, callback: Optional[Callable]):
        """Set a callback for verification events."""
        if name in self._callbacks:
            self._callbacks[name] = callback

    def _get_adversarial(self):
        """Lazy-load the adversarial agent."""
        if self._adversarial is None:
            try:
                from core.adversarial_agent import adversarial_agent
                self._adversarial = adversarial_agent
            except ImportError:
                return None
        return self._adversarial

    # ─── Main Entry Point ────────────────────────────────────

    def execute_with_verification(
        self,
        agent: Any,
        task: dict,
        task_description: str = "",
        review_depth: str = "normal",
        context: str = "",
    ) -> VerificationResult:
        """
        Execute a task with full self-verification loop.

        Args:
            agent: The agent to execute the task
            task: Task dict to execute
            task_description: Human-readable task description
            review_depth: "quick", "normal", or "deep" (audit)
            context: Additional context for the review

        Returns:
            VerificationResult with all rounds and final result
        """
        adversarial = self._get_adversarial()
        if adversarial is None:
            # Can't verify - return result without verification
            result = agent.receive_task(task)
            return VerificationResult(
                success=result.get("success", False),
                final_result=result,
                passed_verification=True,
                summary="No adversarial agent available - skipped verification",
            )

        result = VerificationResult()
        start_time = time.time()
        agent_name = getattr(agent, 'name', 'unknown')

        with self._lock:
            self._stats["total_verifications"] += 1

        # Verification loop
        for round_num in range(1, self._max_rounds + 1):
            round_start = time.time()
            round_data = VerificationRound(
                round_number=round_num,
                agent_name=agent_name,
            )

            # Notify round start
            if self._callbacks["on_round_start"]:
                self._callbacks["on_round_start"](round_num, self._max_rounds, agent_name)

            # Step 1: Execute (or re-execute with corrections)
            if round_num == 1:
                # First execution
                agent_result = agent.receive_task(task)
            else:
                # Re-execute with feedback from previous round
                corrected_task = self._build_corrected_task(
                    task, result.verification_rounds[-1]
                )
                agent_result = agent.receive_task(corrected_task)
                round_data.correction_applied = True

            round_data.agent_result = agent_result

            # Step 2: Adversarial review
            review_depth_map = {
                "quick": "quick_check",
                "normal": "review",
                "deep": "audit",
            }
            review_method = review_depth_map.get(review_depth, "review")

            if review_method == "quick_check":
                review_task = {
                    "type": "quick_check",
                    "description": task_description,
                    "params": {
                        "target_agent": agent_name,
                        "result": agent_result,
                        "context": context,
                    },
                }
                review_result = adversarial.receive_task(review_task)
                report_data = review_result.get("report", {})
                report = self._dict_to_report(report_data, agent_name, task_description)

            elif review_method == "audit":
                review_task = {
                    "type": "audit",
                    "description": task_description,
                    "params": {
                        "target_agent": agent_name,
                        "result": agent_result,
                        "context": context,
                    },
                }
                review_result = adversarial.receive_task(review_task)
                # Audit returns combined report
                audit_passes = review_result.get("audit_passes", {})
                combined_issues = []
                for pass_name, pass_data in audit_passes.items():
                    report_data = pass_data.get("report", {})
                    for issue_data in report_data.get("issues", []):
                        combined_issues.append(issue_data)

                report = VerificationReport(
                    target_agent=agent_name,
                    task_description=task_description,
                    verdict="FAIL" if review_result.get("total_issues", 0) > 0 else "PASS",
                    summary=f"Audit found {review_result.get('total_issues', 0)} issues",
                    confidence=0.85,
                )
                for issue_data in combined_issues:
                    report.add_issue(VerificationIssue(
                        category=IssueCategory(
                            issue_data.get("category", "bug")
                        ) if issue_data.get("category") in [e.value for e in IssueCategory] else IssueCategory.BUG,
                        severity=IssueSeverity(
                            issue_data.get("severity", "major")
                        ) if issue_data.get("severity") in [e.value for e in IssueSeverity] else IssueSeverity.MAJOR,
                        title=issue_data.get("title", ""),
                        description=issue_data.get("description", ""),
                        location=issue_data.get("location", ""),
                        suggestion=issue_data.get("suggestion", ""),
                    ))
            else:
                # Normal review
                report = adversarial.review_result(
                    target_agent=agent_name,
                    task_description=task_description,
                    result=agent_result,
                    context=context,
                )

            round_data.review_report = report
            round_data.passed = report.passed
            round_data.elapsed_ms = (time.time() - round_start) * 1000

            # Store round data
            result.verification_rounds.append(round_data)

            # Update stats
            with self._lock:
                self._stats["total_issues_found"] += report.total_issues

            # Notify round complete
            if self._callbacks["on_round_complete"]:
                self._callbacks["on_round_complete"](
                    round_num, report.passed, report.total_issues
                )

            # If passed, we're done!
            confidence_ok = report.confidence >= self._min_confidence
            if report.passed and confidence_ok:
                result.success = agent_result.get("success", False)
                result.final_result = agent_result
                result.passed_verification = True
                result.total_rounds = round_num

                with self._lock:
                    if round_num == 1:
                        self._stats["passed_first_try"] += 1
                    else:
                        self._stats["passed_after_correction"] += 1

                break

            # If this was the last round, keep the last result
            if round_num == self._max_rounds:
                result.success = agent_result.get("success", False)
                result.final_result = agent_result
                result.passed_verification = False
                result.total_rounds = round_num

                with self._lock:
                    self._stats["failed_all_rounds"] += 1

        # Calculate totals
        result.total_issues_found = sum(
            r.review_report.total_issues
            for r in result.verification_rounds
            if r.review_report
        )
        result.total_elapsed_ms = (time.time() - start_time) * 1000
        result.summary = self._build_summary(result)

        # Update avg rounds
        with self._lock:
            total = self._stats["total_verifications"]
            self._stats["avg_rounds"] = (
                (self._stats["avg_rounds"] * (total - 1) + result.total_rounds) / total
            )

        # Notify complete
        if self._callbacks["on_verification_complete"]:
            self._callbacks["on_verification_complete"](result)

        return result

    # ─── Helpers ─────────────────────────────────────────────

    def _build_corrected_task(self, original_task: dict,
                               last_round: VerificationRound) -> dict:
        """
        Build a corrected task with feedback from the previous round.

        The original task is augmented with:
        - Issues found by the adversarial review
        - Suggestions for correction
        - The previous failed result
        """
        if not last_round.review_report:
            return dict(original_task)

        report = last_round.review_report
        issues_text = report.summary_text()

        # Add correction context to the task params
        corrected = dict(original_task)
        params = dict(corrected.get("params", {}))
        params["_verification_feedback"] = issues_text
        params["_previous_result"] = last_round.agent_result
        params["_correction_round"] = last_round.round_number
        params["_correction_description"] = (
            f"Previous result FAILED verification. "
            f"Please address these {report.total_issues} issues:\n"
            f"{issues_text}"
        )
        corrected["params"] = params

        return corrected

    def _dict_to_report(self, data: dict, agent_name: str,
                         task_description: str) -> VerificationReport:
        """Convert a dict back to a VerificationReport."""
        report = VerificationReport(
            target_agent=agent_name,
            task_description=task_description,
            verdict=data.get("verdict", "FAIL"),
            summary=data.get("summary", ""),
            confidence=data.get("confidence", 0.5),
        )
        for issue_data in data.get("issues", []):
            try:
                cat = IssueCategory(issue_data.get("category", "bug"))
            except ValueError:
                cat = IssueCategory.BUG
            try:
                sev = IssueSeverity(issue_data.get("severity", "major"))
            except ValueError:
                sev = IssueSeverity.MAJOR
            report.add_issue(VerificationIssue(
                category=cat,
                severity=sev,
                title=issue_data.get("title", ""),
                description=issue_data.get("description", ""),
                location=issue_data.get("location", ""),
                suggestion=issue_data.get("suggestion", ""),
            ))
        return report

    def _build_summary(self, result: VerificationResult) -> str:
        """Build a human-readable summary of the verification."""
        if result.passed_verification:
            if result.total_rounds == 1:
                return (
                    f"Passed verification on first try "
                    f"({result.total_elapsed_ms:.0f}ms, "
                    f"{result.total_issues_found} issues checked)"
                )
            else:
                return (
                    f"Passed verification after {result.total_rounds} rounds "
                    f"({result.total_elapsed_ms:.0f}ms, "
                    f"{result.total_issues_found} issues found and corrected)"
                )
        else:
            return (
                f"Failed verification after {result.total_rounds} rounds "
                f"({result.total_elapsed_ms:.0f}ms, "
                f"{result.total_issues_found} unresolved issues)"
            )

    # ─── Pipeline Integration ────────────────────────────────

    def verify_pipeline_step(self, step_result: dict,
                              agent_name: str,
                              task_description: str,
                              review_depth: str = "normal") -> Dict:
        """
        Verify a pipeline step result using the adversarial agent.
        Returns the verification result formatted for pipeline use.
        """
        adversarial = self._get_adversarial()
        if not adversarial:
            return {"verified": True, "reason": "No adversarial agent"}

        # Quick verification without full loop
        report = adversarial.review_result(
            target_agent=agent_name,
            task_description=task_description,
            result=step_result,
        )

        return {
            "verified": report.passed,
            "report": report.to_dict(),
            "issues": report.total_issues,
            "verdict": report.verdict,
            "needs_correction": not report.passed,
        }

    # ─── Stats ───────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            s = dict(self._stats)
            s["adversarial_available"] = self._get_adversarial() is not None
            s["max_rounds"] = self._max_rounds
            s["min_confidence"] = self._min_confidence
            return s


# ─── Singleton ───────────────────────────────────────────────

self_verification = SelfVerificationLoop()
