"""
╔══════════════════════════════════════════════════════════════╗
║         ADVERSARIAL AGENT - Fable 5 Self-Verification        ║
╚══════════════════════════════════════════════════════════════╝

Agente especializado em PROVAR resultados de outros agentes.

Fable 5 usava este padrão: após um agente executar uma tarefa,
um segundo agente com prompt adversarial revisava o resultado
procurando ATIVAMENTE por erros, bugs, regressões e
vulnerabilidades.

Este é o "check-and-balance" loop que tornava o Fable 5 capaz
de operar de forma autônoma e segura.

Prompts do AdversarialAgent são deliberadamente críticos:
- "Encontre 5 coisas que podem dar errado neste código"
- "Esta resposta resolve COMPLETAMENTE o problema?"
- "Há vazamento de segurança? Performance issue? Edge case?"
"""

import json
import time
import logging
from typing import Optional, List, Dict
from dataclasses import dataclass

from agents.base_agent import BaseAgent
from core.verification_report import (
    VerificationReport, VerificationIssue,
    IssueCategory, IssueSeverity
)

# ─── Fable 5: Safety Classifier Integration ────────────────────
from core.safety_classifier import safety_classifier

logger = logging.getLogger("adversarial")


class AdversarialAgent(BaseAgent):
    """
    Agente adversarial que revisa resultados de outros agentes.

    Usa prompts críticos para PROVAR proativamente o resultado:
    - Segurança: injeção, vazamento de dados, permissões
    - Correção: lógica, edge cases, validação de entrada
    - Performance: N+1 queries, loops infinitos, memory leak
    - Completude: a resposta resolve TUDO o que foi pedido?
    - Qualidade: código idiomático, boas práticas, documentação
    """

    def __init__(self) -> None:
        super().__init__(
            name="Adversarial",
            role="Revisor Crítico (Adversarial)",
            description="Revisa resultados de agentes procurando ATIVAMENTE erros, "
                        "bugs, regressões, vulnerabilidades e edge cases. "
                        "Usa prompt adversarial para encontrar falhas que "
                        "o agente original não detectou."
        )
        self.capabilities = [
            "review", "audit", "security", "code_review",
            "bug_detection", "regression_test", "quality_assurance",
            "code_safety",  # Fable 5: SafetyClassifier integration
        ]
        self._review_history: List[Dict] = []
        self._default_severity = IssueSeverity.MAJOR
        self._safety_classifier = safety_classifier  # Static safety analyzer

    def execute_task(self, task: dict) -> dict:
        """
        Execute a adversarial review task.

        Task types:
        - "review": Review a result from another agent
        - "audit": Deep security/performance audit
        - "quick_check": Fast surface-level check
        """
        task_type = task.get("type", "review")
        description = task.get("description", "")

        if task_type == "review":
            return self._perform_review(task)
        elif task_type == "audit":
            return self._perform_deep_audit(task)
        elif task_type == "quick_check":
            return self._quick_check(task)
        elif task_type == "code_safety":
            return self._perform_code_safety_review(task)
        else:
            return self._perform_review(task)

    def review_result(self, target_agent: str, task_description: str,
                      result: dict, context: str = "") -> VerificationReport:
        """
        Review a result from another agent.
        Returns a VerificationReport with all issues found.

        This is the MAIN method called by SelfVerificationLoop.
        """
        start = time.time()

        # Build adversarial review prompt
        prompt = self._build_review_prompt(
            target_agent, task_description, result, context
        )

        # Use LLM to perform the review
        llm_response = self.think(
            prompt=prompt,
            context=f"Reviewing result from {target_agent}. "
                    f"Task: {task_description[:100]}",
            task_type="analysis",
            max_tokens=4096,
            temperature=0.3,  # Low temperature for analytical precision
        )

        report = self._parse_review_response(
            llm_response, target_agent, task_description
        )
        report.review_time_ms = (time.time() - start) * 1000

        # Record the review
        self._review_history.append({
            "target": target_agent,
            "task": task_description[:100],
            "verdict": report.verdict,
            "issues": report.total_issues,
            "time_ms": report.review_time_ms,
        })

        return report

    def _perform_review(self, task: dict) -> dict:
        """Execute review and return result dict for the orchestrator."""
        params = task.get("params", {})
        target = params.get("target_agent", "unknown")
        task_desc = task.get("description", "")
        result_data = params.get("result", {})
        context = params.get("context", "")

        report = self.review_result(target, task_desc, result_data, context)

        return {
            "success": True,
            "report": report.to_dict(),
            "verdict": report.verdict,
            "issues_found": report.total_issues,
            "passed": report.passed,
            "summary": report.summary_text(),
        }

    def _perform_deep_audit(self, task: dict) -> dict:
        """Deep audit: more thorough, multiple review passes."""
        params = task.get("params", {})
        target = params.get("target_agent", "unknown")

        # Pass 1: Security review
        security_task = {**task, "type": "review",
                         "params": {**params, "review_focus": "security"}}
        security_report = self._perform_review(security_task)

        # Pass 2: Performance review
        perf_task = {**task, "type": "review",
                     "params": {**params, "review_focus": "performance"}}
        perf_report = self._perform_review(perf_task)

        # Pass 3: Correctness review
        correct_task = {**task, "type": "review",
                        "params": {**params, "review_focus": "correctness"}}
        correct_report = self._perform_review(correct_task)

        # Combine all reports
        combined = {
            "success": security_report.get("success", False) or
                       perf_report.get("success", False) or
                       correct_report.get("success", False),
            "audit_passes": {
                "security": security_report,
                "performance": perf_report,
                "correctness": correct_report,
            },
            "passed": all(
                r.get("passed", False)
                for r in [security_report, perf_report, correct_report]
            ),
            "total_issues": (
                security_report.get("issues_found", 0) +
                perf_report.get("issues_found", 0) +
                correct_report.get("issues_found", 0)
            ),
        }

        return combined

    def _quick_check(self, task: dict) -> dict:
        """Fast surface-level check for common issues only."""
        params = task.get("params", {})
        target = params.get("target_agent", "unknown")
        task_desc = task.get("description", "")
        result_data = params.get("result", {})

        prompt = (
            f"Quick adversarial check on result from {target}.\n\n"
            f"Task: {task_desc}\n\n"
            f"Result to check:\n{json.dumps(result_data, ensure_ascii=False)[:2000]}\n\n"
            f"Check for these issues ONLY:\n"
            f"1. Security vulnerabilities\n"
            f"2. Critical bugs\n"
            f"3. Incomplete solution\n\n"
            f"Respond in JSON format:\n"
            f"{{\"verdict\": \"PASS\" or \"FAIL\", "
            f"\"issues\": [{{\"severity\": \"critical\"/\"major\", "
            f"\"title\": \"...\", \"description\": \"...\"}}], "
            f"\"summary\": \"...\"}}"
        )

        response = self.think(prompt, task_type="analysis", max_tokens=2048)
        report = self._parse_review_response(response, target, task_desc)

        return {
            "success": True,
            "report": report.to_dict(),
            "verdict": report.verdict,
            "passed": report.passed,
        }

    # ─── Fable 5: Code Safety Review ─────────────────────────
    # Integrates SafetyClassifier (static) + LLM adversarial review

    def review_code_safety(self, code: str, language: str = "python",
                           task_context: str = "") -> dict:
        """
        Two-layer code safety review:
        Layer 1: SafetyClassifier (static pattern matching)
        Layer 2: LLM-based adversarial review for deep analysis

        Args:
            code: The code to review
            language: Programming language
            task_context: What the code is supposed to do

        Returns:
            dict with: safe (bool), static_result, adversarial_result, summary
        """
        start = time.time()
        result = {
            "safe": True,
            "static_result": {},
            "adversarial_result": None,
            "summary": "Code safety review passed",
        }

        # Layer 1: Static Safety Classification
        static = self._safety_classifier.classify(code, language)
        result["static_result"] = static

        if static.get("blocked"):
            result["safe"] = False
            result["summary"] = f"Static safety check blocked: {static.get('reason', '')}"
            result["adversarial_result"] = {
                "verdict": "FAIL",
                "reason": static.get("reason", "Blocked by static classifier"),
            }
            return result

        # Layer 2: LLM-based adversarial review (for suspicious code or deep scan)
        label = static.get("label", "benign")
        if label in ("suspicious", "unknown"):
            # Build deep safety review prompt
            prompt = self._build_safety_prompt(code, language, task_context, static)
            llm_response = self.think(
                prompt=prompt,
                context=f"Safety review of {language} code: {task_context[:100]}",
                task_type="analysis",
                max_tokens=4096,
                temperature=0.2,
            )

            adv_result = self._parse_safety_response(llm_response)
            result["adversarial_result"] = adv_result

            if not adv_result.get("safe", True):
                result["safe"] = False
                result["summary"] = adv_result.get("reason", "Adversarial review found issues")

        # Record the review
        self._review_history.append({
            "target": "code_safety",
            "task": task_context[:100] if task_context else "code_safety_review",
            "verdict": "FAIL" if not result["safe"] else "PASS",
            "issues": 1 if not result["safe"] else 0,
            "time_ms": (time.time() - start) * 1000,
        })

        return result

    def _perform_code_safety_review(self, task: dict) -> dict:
        """Execute code safety review task for the orchestrator."""
        params = task.get("params", {})
        code = params.get("code", "")
        language = params.get("language", "python")
        context = params.get("context", "")

        result = self.review_code_safety(code, language, context)

        return {
            "success": True,
            "safe": result["safe"],
            "static_result": result["static_result"],
            "adversarial_result": result["adversarial_result"],
            "summary": result["summary"],
        }

    def _build_safety_prompt(self, code: str, language: str,
                              task_context: str, static: dict) -> str:
        """Build an adversarial safety review prompt for code.
        Focuses on security vulnerabilities and dangerous patterns.
        """
        prompt = (
            f"You are a CODE SAFETY REVIEWER. Your ONLY job is to find "
            f"security vulnerabilities and dangerous patterns in code.\n\n"
            f"## Context\n"
            f"Language: {language}\n"
            f"Task: {task_context or 'Execute code'}\n"
        )

        if static.get("matched_rules"):
            prompt += (
                f"\n## Static Analysis Matches\n"
                f"The following patterns were detected:\n"
            )
            for rule in static["matched_rules"]:
                prompt += f"- {rule}\n"
            prompt += (
                f"\nReview if these are false positives or genuine risks.\n"
            )

        prompt += (
            f"\n## Code to Review\n"
            f"```{language}\n{code[:3000]}\n```\n\n"
            f"## Review Focus\n"
            f"1. **Code Injection**: Is user input sanitized?\n"
            f"2. **Path Traversal**: Are file paths validated?\n"
            f"3. **Command Injection**: Are shell commands sanitized?\n"
            f"4. **Data Leaks**: Are secrets/env vars exposed?\n"
            f"5. **Resource Exhaustion**: Infinite loops, large allocs?\n"
            f"6. **System Modification**: Editing critical files?\n"
            f"7. **Network Abuse**: Unauthorized external connections?\n\n"
            f"Respond in this EXACT JSON format:\n"
            f"{{\n"
            f"  \"safe\": true or false,\n"
            f"  \"reason\": \"If not safe, explain why\",\n"
            f"  \"confidence\": 0.0 to 1.0,\n"
            f"  \"issues\": [\n"
            f"    {{\n"
            f"      \"severity\": \"critical|major|minor\",\n"
            f"      \"description\": \"What is the issue\",\n"
            f"      \"line\": \"Approximate line or section\",\n"
            f"      \"suggestion\": \"How to fix\"\n"
            f"    }}\n"
            f"  ]\n"
            f"}}"
        )

        return prompt

    def _parse_safety_response(self, llm_response: str) -> dict:
        """Parse the LLM safety review response.
        
        Defaults to UNSAFE when no valid JSON is returned, ensuring
        that LLM failures don't accidentally allow dangerous code.
        """
        if not llm_response:
            return {"safe": False, "reason": "No response from LLM", "confidence": 0.0}

        try:
            text = llm_response.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            data = json.loads(text)
            return {
                "safe": data.get("safe", False),  # Default safe=False when LLM can't determine
                "reason": data.get("reason", "LLM response validation failed"),
                "confidence": data.get("confidence", 0.3),
                "issues": data.get("issues", []),
            }
        except (json.JSONDecodeError, KeyError, IndexError):
            # Keyword fallback - DEFAULT TO UNSAFE when uncertain
            text_lower = llm_response.lower()
            
            # Check for LLM error messages first
            error_indicators = ["error", "unavailable", "not found", "failed",
                                 "not configured", "no model", "api key",
                                 "nenhum modelo", "indisponível", "sem llm"]
            if any(e in text_lower for e in error_indicators):
                return {
                    "safe": False,
                    "reason": "LLM unavailable for safety review - defaulting to unsafe",
                    "confidence": 0.1,
                    "issues": [],
                }
            
            # Balance keywords, but require strong evidence for safe=True
            unsafe_keywords = ["unsafe", "dangerous", "vulnerability", "injection",
                               "malicious", "risk", "exploit", "backdoor"]
            safe_keywords = ["safe", "no issues", "secure", "clean"]

            unsafe_score = sum(1 for k in unsafe_keywords if k in text_lower)
            safe_score = sum(1 for k in safe_keywords if k in text_lower)

            # Only mark as safe if there's CLEAR evidence
            is_safe = safe_score >= unsafe_score + 2  # Require 2 more safe keywords
            
            return {
                "safe": is_safe,
                "reason": "Keyword-based assessment" if is_safe else "Suspicious patterns detected",
                "confidence": 0.3,
                "issues": [],
            }

    # ─── Prompt Engineering ─────────────────────────────────

    def _build_review_prompt(self, target_agent: str, task_description: str,
                             result: dict, context: str = "") -> str:
        """
        Build an adversarial review prompt.

        The prompt is deliberately CRITICAL and ADVERSARIAL.
        It instructs the LLM to PROACTIVELY find problems rather
        than passively approve.
        """
        result_str = json.dumps(result, ensure_ascii=False, indent=2)[:4000]

        prompt = (
            f"You are an ADVERSARIAL REVIEWER. Your ONLY job is to find "
            f"problems in the result below. Do NOT compliment or approve. "
            f"Actively SEEK bugs, regressions, and issues.\n\n"
            f"## Context\n"
            f"Agent reviewed: {target_agent}\n"
            f"Original task: {task_description}\n"
        )

        if context:
            prompt += f"Additional context: {context}\n"

        prompt += (
            f"\n## Result to Review\n"
            f"```json\n{result_str}\n```\n\n"
            f"## Review Instructions\n"
            f"For each issue you find, include:\n"
            f"- severity: critical (blocking) | major (functional) | "
            f"minor (improvement) | suggestion\n"
            f"- category: bug | regression | security | performance | "
            f"edge_case | incomplete | incorrect | style\n"
            f"- title: Clear, specific title\n"
            f"- description: What exactly is wrong and why\n"
            f"- location: Where in the result the issue is\n"
            f"- suggestion: How to fix it (optional)\n\n"
            f"## Review Focus Areas\n"
            f"1. **Security**: Injection, data leaks, auth bypass, hardcoded secrets\n"
            f"2. **Correctness**: Logic errors, edge cases, race conditions\n"
            f"3. **Completeness**: Does it FULLY solve the original task?\n"
            f"4. **Quality**: Error handling, documentation, best practices\n"
            f"5. **Robustness**: Input validation, error recovery, fallbacks\n\n"
            f"Respond in this EXACT JSON format:\n"
            f"{{\n"
            f"  \"verdict\": \"PASS\" or \"FAIL\",\n"
            f"  \"summary\": \"One-paragraph summary of findings\",\n"
            f"  \"issues\": [\n"
            f"    {{\n"
            f"      \"severity\": \"critical|major|minor|suggestion\",\n"
            f"      \"category\": \"bug|security|performance|...\",\n"
            f"      \"title\": \"Clear title\",\n"
            f"      \"description\": \"Detailed description\",\n"
            f"      \"location\": \"Where in the result\",\n"
            f"      \"suggestion\": \"How to fix\"\n"
            f"    }}\n"
            f"  ]\n"
            f"}}"
        )

        return prompt

    def _parse_review_response(self, llm_response: str,
                                target_agent: str,
                                task_description: str) -> VerificationReport:
        """
        Parse the LLM response into a VerificationReport.
        Falls back gracefully if JSON parsing fails.
        """
        report = VerificationReport(
            target_agent=target_agent,
            task_description=task_description,
        )

        if not llm_response:
            report.verdict = "FAIL"
            report.summary = "Adversarial review failed - no response from LLM"
            report.confidence = 0.0
            return report

        # Try to extract JSON from the response
        try:
            text = llm_response.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            data = json.loads(text)

            report.verdict = data.get("verdict", "FAIL")
            report.summary = data.get("summary", "No summary provided")
            report.confidence = 0.8  # LLM-based review

            for issue_data in data.get("issues", []):
                try:
                    category = IssueCategory(issue_data.get("category", "bug"))
                except ValueError:
                    category = IssueCategory.BUG

                try:
                    severity = IssueSeverity(issue_data.get("severity", "major"))
                except ValueError:
                    severity = IssueSeverity.MAJOR

                issue = VerificationIssue(
                    category=category,
                    severity=severity,
                    title=issue_data.get("title", "Unknown issue"),
                    description=issue_data.get("description", ""),
                    location=issue_data.get("location", ""),
                    suggestion=issue_data.get("suggestion", ""),
                    evidence=issue_data.get("evidence", ""),
                )
                report.add_issue(issue)

        except (json.JSONDecodeError, KeyError, IndexError) as e:
            # Fallback: keyword-based review
            report.verdict = self._keyword_verdict(llm_response)
            report.summary = llm_response[:500]
            report.confidence = 0.3  # Low confidence for keyword fallback

            # Try to extract issues via keywords
            report = self._extract_issues_keywords(report, llm_response)

        # Auto-determine verdict based on issues
        if report.has_critical_issues:
            report.verdict = "FAIL"
        elif report.has_major_issues and report.verdict != "FAIL":
            report.verdict = "FAIL"

        return report

    def _keyword_verdict(self, text: str) -> str:
        """Determine verdict via keywords when JSON parsing fails."""
        text_lower = text.lower()
        fail_keywords = [
            "bug", "error", "vulnerability", "risco", "problema",
            "incorrect", "incomplete", "falha", "issue", "warning",
            "not safe", "not secure", "fails", "crash",
        ]
        pass_keywords = [
            "no issues", "all good", "passed", "aprovado",
            "no problems found", "looks good", "correct",
        ]

        fail_score = sum(1 for kw in fail_keywords if kw in text_lower)
        pass_score = sum(1 for kw in pass_keywords if kw in text_lower)

        if fail_score > pass_score:
            return "FAIL"
        elif pass_score > fail_score:
            return "PASS"
        return "FAIL"  # Default to FAIL for safety

    def _extract_issues_keywords(self, report: VerificationReport,
                                  text: str) -> VerificationReport:
        """Extract issues via keywords when JSON parsing fails."""
        text_lower = text.lower()

        severity_map = {
            "critical": IssueSeverity.CRITICAL,
            "grave": IssueSeverity.CRITICAL,
            "major": IssueSeverity.MAJOR,
            "minor": IssueSeverity.MINOR,
            "suggestion": IssueSeverity.SUGGESTION,
        }

        category_map = {
            "bug": IssueCategory.BUG,
            "security": IssueCategory.SECURITY,
            "performance": IssueCategory.PERFORMANCE,
            "edge": IssueCategory.EDGE_CASE,
            "incomplete": IssueCategory.INCOMPLETE,
        }

        lines = text.split("\n")
        for line in lines:
            line_lower = line.lower()
            for sev_keyword, severity in severity_map.items():
                if sev_keyword in line_lower and len(line) > 20:
                    cat = IssueCategory.BUG
                    for cat_keyword, category in category_map.items():
                        if cat_keyword in line_lower:
                            cat = category
                            break
                    report.add_issue(VerificationIssue(
                        category=cat,
                        severity=severity,
                        title=line.strip()[:80],
                        description=line.strip(),
                    ))
                    break

        return report

    def get_review_stats(self) -> dict:
        """Get statistics about reviews performed."""
        total = len(self._review_history)
        if total == 0:
            return {"total_reviews": 0}

        fails = sum(1 for r in self._review_history if r.get("verdict") == "FAIL")
        total_issues = sum(r.get("issues", 0) for r in self._review_history)
        avg_time = sum(r.get("time_ms", 0) for r in self._review_history) / total

        return {
            "total_reviews": total,
            "failed_reviews": fails,
            "fail_rate": f"{fails/total:.0%}",
            "total_issues_found": total_issues,
            "avg_review_time_ms": round(avg_time, 1),
            "recent_reviews": self._review_history[-5:],
        }

    def get_status(self) -> dict:
        status = super().get_status()
        status["review_stats"] = self.get_review_stats()
        return status


# ─── Singleton ───────────────────────────────────────────────

adversarial_agent = AdversarialAgent()