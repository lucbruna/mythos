"""
╔══════════════════════════════════════════════════════════════╗
║      PROCESS REWARD MODEL - Step-Level Verification         ║
╚══════════════════════════════════════════════════════════════╝

Process Reward Model (PRM) para verificação passo-a-passo:

- Step-level verification: avalia cada passo do raciocínio
- Self-correction: identifica e corrige erros no reasoning path
- Test-time compute scaling: Best-of-N, Tree Search, Iterative Refine
- Confidence scoring: probabilistic confidence per step
- Outcome Reward Model (ORM) complementar
- Verificação generativa (ThinkPRM-style)

Baseado em:
- DeepSeek-R1: Process Reward Models for reasoning
- ThinkPRM: Generative PRMs with chain-of-thought verification
- Math-Shepherd: Step-level verification for math reasoning
"""

import time
import json
import math
import random
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

logger = logging.getLogger(__name__)


class VerificationResult(Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNCERTAIN = "uncertain"
    AMBIGUOUS = "ambiguous"


@dataclass
class ReasoningStep:
    """A single step in the reasoning process."""
    index: int
    content: str
    verification: VerificationResult = VerificationResult.UNCERTAIN
    confidence: float = 0.0  # 0.0 to 1.0
    score: float = 0.0  # PRM score
    feedback: str = ""
    alternatives: List[str] = field(default_factory=list)
    tokens_used: int = 0
    latency_ms: float = 0.0


@dataclass
class PRMConfig:
    """Configuration for the Process Reward Model."""
    enable_generative_verification: bool = True
    enable_majority_voting: bool = True
    verification_temperature: float = 0.3
    max_verification_steps: int = 20
    confidence_threshold: float = 0.7
    min_step_score: float = 0.3
    exploration_bonus: float = 0.1
    num_samples_for_voting: int = 5
    enable_ternary_rewards: bool = True  # Correct/Incorrect/Neutral
    enable_self_consistency: bool = True


class ProcessRewardModel:
    """
    Process Reward Model for step-level verification.
    
    Avalia cada passo do raciocínio, não apenas o resultado final.
    Permite:
    - Identificar erros em estágios intermediários
    - Auto-correção antes de prosseguir
    - Atribuir crédito para passos parciais corretos
    - Explorar múltiplos caminhos de raciocínio
    
    Uso:
        prm = ProcessRewardModel(verifier_func=my_verifier)
        steps = prm.verify(reasoning_steps, problem)
        best_path = prm.search_best_path(problem, generator_func)
    """

    def __init__(self, config: Optional[PRMConfig] = None,
                 verifier_func: Optional[Callable] = None,
                 generator_func: Optional[Callable] = None):
        self.config = config or PRMConfig()
        self._verifier = verifier_func  # step_content, problem → (VerificationResult, confidence, feedback)
        self._generator = generator_func  # problem, context → next_step_content
        self._lock = threading.RLock()
        self._evaluation_history: List[Dict] = []
        self._stats = {
            "total_verifications": 0,
            "verified_correct": 0,
            "verified_incorrect": 0,
            "verified_uncertain": 0,
            "corrections_applied": 0,
            "paths_explored": 0,
            "avg_confidence": 0.0,
        }

    def set_verifier(self, verifier_func: Callable):
        """Set the step verification function."""
        self._verifier = verifier_func

    def set_generator(self, generator_func: Callable):
        """Set the step generation function."""
        self._generator = generator_func

    def verify_step(self, step: ReasoningStep, problem: str,
                    context: Dict = None) -> ReasoningStep:
        """
        Verify a single reasoning step.
        
        Args:
            step: The reasoning step to verify
            problem: The original problem/context
            context: Additional verification context
            
        Returns:
            Updated reasoning step with verification results
        """
        with self._lock:
            self._stats["total_verifications"] += 1

        if self._verifier:
            try:
                result, confidence, feedback = self._verifier(step.content, problem)
                step.verification = result
                step.confidence = confidence
                step.feedback = feedback
            except Exception as e:
                logger.warning("Verification failed for step %d: %s", step.index, e)
                step.verification = VerificationResult.UNCERTAIN
                step.confidence = 0.0
                step.feedback = f"Verification error: {e}"
        else:
            # Default verification: heuristic-based
            step = self._default_verify(step, problem)

        # Assign score based on confidence and result
        if step.verification == VerificationResult.CORRECT:
            step.score = step.confidence
            with self._lock:
                self._stats["verified_correct"] += 1
        elif step.verification == VerificationResult.INCORRECT:
            step.score = -step.confidence
            with self._lock:
                self._stats["verified_incorrect"] += 1
        else:
            step.score = 0.0
            with self._lock:
                self._stats["verified_uncertain"] += 1

        # Update running average confidence
        total = self._stats["verified_correct"] + self._stats["verified_incorrect"] + self._stats["verified_uncertain"]
        self._stats["avg_confidence"] = self._stats["avg_confidence"] + (step.confidence - self._stats["avg_confidence"]) / total

        return step

    def verify_chain(self, steps: List[ReasoningStep], problem: str,
                     context: Dict = None) -> List[ReasoningStep]:
        """Verify an entire chain of reasoning steps."""
        for step in steps:
            self.verify_step(step, problem, context)
        return steps

    def search_best_path(self, problem: str, generator_func: Optional[Callable] = None,
                         num_paths: int = 3, max_steps: int = 10) -> Dict:
        """
        Search for the best reasoning path using test-time compute scaling.
        
        Explora múltiplos caminhos e usa o PRM para selecionar o melhor.
        
        Args:
            problem: The problem to solve
            generator_func: Function to generate next reasoning step
            num_paths: Number of parallel paths to explore
            max_steps: Maximum steps per path
            
        Returns:
            Dict with best path, scores, and exploration results
        """
        gen = generator_func or self._generator
        if not gen:
            logger.warning("No generator function provided, using dummy")
            return self._dummy_search(problem, num_paths, max_steps)

        start = time.time()
        paths: List[List[ReasoningStep]] = []

        for path_idx in range(num_paths):
            path = []
            context = {"path": path_idx, "temperature": _sample_temperature()}

            for step_idx in range(max_steps):
                try:
                    content = gen(problem, {
                        **context,
                        "path_so_far": [s.content for s in path],
                        "step_index": step_idx,
                    })
                except Exception as e:
                    content = f"Generation error: {e}"

                step = ReasoningStep(
                    index=step_idx,
                    content=str(content)[:500] if content else "",
                )

                # Verify this step
                step = self.verify_step(step, problem, context)

                path.append(step)

                # Stop if verification is confident enough
                if self._is_path_complete(step, problem):
                    break

                # Stop if step is clearly wrong
                if (step.verification == VerificationResult.INCORRECT
                        and step.confidence > self.config.confidence_threshold):
                    if self.config.enable_self_consistency:
                        correction = self._attempt_correction(step, problem, context)
                        if correction:
                            step = correction
                        else:
                            break

            paths.append(path)

        # Score paths
        path_scores = []
        for i, path in enumerate(paths):
            score = self._score_path(path)
            path_scores.append((score, i, path))

        path_scores.sort(key=lambda x: x[0], reverse=True)

        best_score, best_idx, best_path = path_scores[0]
        best_final = best_path[-1] if best_path else None

        with self._lock:
            self._stats["paths_explored"] += num_paths

        elapsed = (time.time() - start) * 1000

        # Record evaluation
        evaluation = {
            "timestamp": time.time(),
            "problem": problem[:100],
            "num_paths": num_paths,
            "best_score": best_score,
            "best_path_length": len(best_path),
            "elapsed_ms": round(elapsed, 1),
        }
        with self._lock:
            self._evaluation_history.append(evaluation)
            if len(self._evaluation_history) > 100:
                self._evaluation_history = self._evaluation_history[-100:]

        return {
            "success": best_final and best_final.verification == VerificationResult.CORRECT,
            "best_path": [
                {
                    "step": s.index,
                    "content": s.content[:200],
                    "verification": s.verification.value,
                    "confidence": s.confidence,
                    "score": s.score,
                    "feedback": s.feedback[:100],
                }
                for s in best_path
            ],
            "best_score": best_score,
            "best_path_index": best_idx,
            "paths_evaluated": num_paths,
            "total_steps": sum(len(p) for p in paths),
            "elapsed_ms": round(elapsed, 1),
            "all_paths": [
                {
                    "index": i,
                    "score": score,
                    "length": len(path),
                    "final_verification": path[-1].verification.value if path else "none",
                }
                for score, i, path in path_scores
            ],
        }

    def verify_answer(self, steps: List[Dict], problem: str) -> Dict:
        """
        Verify a complete answer with existing reasoning steps.
        Returns detailed verification report.
        """
        reasoning_steps = [
            ReasoningStep(
                index=i,
                content=s.get("content", str(s)),
            )
            for i, s in enumerate(steps)
        ]

        verified = self.verify_chain(reasoning_steps, problem)

        final_step = verified[-1] if verified else None
        path_score = self._score_path(verified)
        all_correct = all(
            s.verification == VerificationResult.CORRECT
            for s in verified
        )
        any_incorrect = any(
            s.verification == VerificationResult.INCORRECT
            for s in verified
        )

        # Find problematic steps
        problematic = [
            {
                "step": s.index,
                "content": s.content[:200],
                "confidence": s.confidence,
                "feedback": s.feedback,
            }
            for s in verified
            if s.verification in (VerificationResult.INCORRECT, VerificationResult.UNCERTAIN)
        ]

        return {
            "verified": all_correct,
            "has_errors": any_incorrect,
            "path_score": path_score,
            "num_steps": len(verified),
            "num_problematic": len(problematic),
            "final_confidence": final_step.confidence if final_step else 0.0,
            "final_verification": final_step.verification.value if final_step else "none",
            "problematic_steps": problematic,
            "step_details": [
                {
                    "step": s.index,
                    "verification": s.verification.value,
                    "confidence": s.confidence,
                    "score": s.score,
                }
                for s in verified
            ],
            "recommendations": self._generate_recommendations(verified),
        }

    def ensemble_verify(self, solutions: List[Tuple[List[Dict], str]],
                        problem: str) -> Dict:
        """
        Verify multiple solutions and ensemble results.
        
        Uses majority voting and self-consistency scoring.
        """
        if not solutions:
            return {"verified": False, "error": "No solutions provided"}

        verifications = []
        for steps, answer in solutions:
            result = self.verify_answer(steps, problem)
            verifications.append({
                "answer": answer[:200],
                "verified": result["verified"],
                "path_score": result["path_score"],
                "confidence": result["final_confidence"],
            })

        # Majority voting
        verified_count = sum(1 for v in verifications if v["verified"])
        majority = verified_count > len(verifications) / 2
        avg_confidence = sum(v["confidence"] for v in verifications) / len(verifications)
        avg_score = sum(v["path_score"] for v in verifications) / len(verifications)

        # Self-consistency: check if answers agree
        answers = [v["answer"] for v in verifications]
        consistency = self._compute_consistency(answers)

        return {
            "verified": majority and consistency > 0.6,
            "majority": majority,
            "consistency": consistency,
            "avg_confidence": avg_confidence,
            "avg_path_score": avg_score,
            "num_solutions": len(solutions),
            "verified_count": verified_count,
            "individual_results": verifications,
            "recommendation": "Solution passes verification" if (majority and consistency > 0.6)
            else "Solution needs revision",
        }

    def _default_verify(self, step: ReasoningStep, problem: str) -> ReasoningStep:
        """Default heuristic-based step verification."""
        content = step.content.lower()

        # Length-based scoring
        if len(step.content) < 5:
            step.verification = VerificationResult.INCORRECT
            step.confidence = 0.1
            step.feedback = "Step content too short"
            return step

        # Check for error indicators
        error_indicators = ["error", "failed", "incorrect", "wrong", "mistake",
                           "não sei", "não consigo", "not sure"]
        has_errors = any(w in content for w in error_indicators)

        # Check for uncertainty
        uncertainty_indicators = ["maybe", "perhaps", "possibly", "talvez",
                                  "pode ser", "approximately", "roughly"]
        has_uncertainty = any(w in content for w in uncertainty_indicators)

        # Check for definite language
        definite_indicators = ["therefore", "consequently", "thus", "hence",
                              "portanto", "logo", "concluímos",
                              "confirmed", "verified", "proven"]
        has_definite = any(w in content for w in definite_indicators)

        if has_errors:
            step.verification = VerificationResult.INCORRECT
            step.confidence = 0.8
            step.feedback = "Step contains error indicators"
        elif has_uncertainty and not has_definite:
            step.verification = VerificationResult.UNCERTAIN
            step.confidence = 0.4
            step.feedback = "Step shows uncertainty"
        elif has_definite:
            step.verification = VerificationResult.CORRECT
            step.confidence = 0.7
            step.feedback = "Step uses definite language"
        else:
            # Default: slightly positive
            step.verification = VerificationResult.CORRECT
            step.confidence = 0.6
            step.feedback = "No issues detected"

        return step

    def _score_path(self, path: List[ReasoningStep]) -> float:
        """Score an entire reasoning path."""
        if not path:
            return 0.0

        avg_score = sum(s.score for s in path) / len(path)
        final_boost = path[-1].score * 0.3 if path[-1].verification == VerificationResult.CORRECT else -0.2
        length_penalty = max(0, (len(path) - 10) * 0.05)  # Penalize very long paths
        consistency = self._compute_step_consistency(path)

        total = avg_score * 0.5 + final_boost * 0.3 + consistency * 0.2 - length_penalty
        return max(0.0, min(1.0, total))

    def _is_path_complete(self, step: ReasoningStep, problem: str) -> bool:
        """Check if a reasoning path is complete."""
        completion_indicators = [
            "final answer", "conclusion", "summary",
            "resposta final", "conclusão", "portanto",
            "the answer is", "in conclusion",
        ]
        content_lower = step.content.lower()
        return any(w in content_lower for w in completion_indicators)

    def _attempt_correction(self, step: ReasoningStep, problem: str,
                            context: Dict) -> Optional[ReasoningStep]:
        """Attempt to correct a wrong step."""
        if not self._generator:
            return None

        try:
            correction_context = {
                **context,
                "correction_of": step.content,
                "error_feedback": step.feedback,
                "step_index": step.index,
            }
            corrected_content = self._generator(problem, correction_context)
            if not corrected_content:
                return None

            corrected_step = ReasoningStep(
                index=step.index,
                content=str(corrected_content)[:500],
            )
            corrected_step = self.verify_step(corrected_step, problem, context)

            if corrected_step.verification == VerificationResult.CORRECT:
                with self._lock:
                    self._stats["corrections_applied"] += 1
                return corrected_step
        except Exception as e:
            logger.warning("Correction attempt failed: %s", e)

        return None

    def _compute_step_consistency(self, path: List[ReasoningStep]) -> float:
        """Compute consistency between consecutive steps."""
        if len(path) < 2:
            return 1.0

        transitions = 0
        consistent = 0
        for i in range(len(path) - 1):
            curr = path[i]
            next_s = path[i + 1]
            transitions += 1
            # Both steps likely correct or uncertain is consistent
            if (curr.verification == VerificationResult.CORRECT
                    and next_s.verification == VerificationResult.CORRECT):
                consistent += 1
            elif (curr.verification == VerificationResult.INCORRECT
                  and next_s.verification == VerificationResult.INCORRECT):
                consistent += 1

        return consistent / max(transitions, 1)

    def _compute_consistency(self, answers: List[str]) -> float:
        """Compute semantic consistency between answers."""
        if len(answers) < 2:
            return 1.0

        from difflib import SequenceMatcher

        similarities = []
        for i in range(len(answers)):
            for j in range(i + 1, len(answers)):
                if answers[i] and answers[j]:
                    sim = SequenceMatcher(None, answers[i], answers[j]).ratio()
                    similarities.append(sim)

        if not similarities:
            return 0.0
        return sum(similarities) / len(similarities)

    def _generate_recommendations(self, steps: List[ReasoningStep]) -> List[str]:
        """Generate recommendations based on verification results."""
        recs = []
        incorrect_steps = [s for s in steps if s.verification == VerificationResult.INCORRECT]
        uncertain_steps = [s for s in steps if s.verification == VerificationResult.UNCERTAIN]

        if incorrect_steps:
            step_nums = [str(s.index) for s in incorrect_steps]
            recs.append(f"Review steps {', '.join(step_nums)} which contain errors")
        if uncertain_steps:
            step_nums = [str(s.index) for s in uncertain_steps]
            recs.append(f"Re-verify steps {', '.join(step_nums)} which are uncertain")
        if steps and steps[-1].verification != VerificationResult.CORRECT:
            recs.append("The final step is not verified as correct")
        if len(steps) > 15:
            recs.append("Consider consolidating the reasoning path")

        return recs

    def _dummy_search(self, problem: str, num_paths: int, max_steps: int) -> Dict:
        """Dummy search when no generator is available."""
        return {
            "success": False,
            "best_path": [],
            "best_score": 0.0,
            "best_path_index": 0,
            "paths_evaluated": 0,
            "total_steps": 0,
            "elapsed_ms": 0,
            "all_paths": [],
            "error": "No generator function available",
        }

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                **dict(self._stats),
                "total_evaluations": len(self._evaluation_history),
                "config": {
                    "enable_generative_verification": self.config.enable_generative_verification,
                    "enable_majority_voting": self.config.enable_majority_voting,
                    "confidence_threshold": self.config.confidence_threshold,
                    "min_step_score": self.config.min_step_score,
                },
            }


class PRMOrchestrator:
    """
    Orchestrates multiple PRM instances for ensemble verification.
    Integrates with the Intelligence Hub and Self-Verification Loop.
    """

    def __init__(self):
        self._pm: Dict[str, ProcessRewardModel] = {}
        self._lock = threading.RLock()

    def get_prm(self, name: str = "default") -> ProcessRewardModel:
        """Get or create a PRM instance."""
        with self._lock:
            if name not in self._pm:
                self._pm[name] = ProcessRewardModel()
            return self._pm[name]

    def ensemble_check(self, steps: List[Dict], problem: str,
                       num_models: int = 3) -> Dict:
        """Run verification through multiple PRM instances for ensemble."""
        results = []
        for i in range(num_models):
            prm = self.get_prm(f"ensemble_{i}")
            result = prm.verify_answer(steps, problem)
            results.append(result)

        verified_count = sum(1 for r in results if r["verified"])
        avg_score = sum(r["path_score"] for r in results) / len(results)

        return {
            "verified": verified_count > num_models / 2,
            "ensemble_size": num_models,
            "verified_count": verified_count,
            "avg_path_score": avg_score,
            "ensemble_results": results,
        }

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                name: prm.get_statistics()
                for name, prm in self._pm.items()
            }


def _sample_temperature() -> float:
    """Sample a random temperature for exploration."""
    return 0.3 + random.random() * 0.7


# Helper function to create a verifier that uses the LLM
def create_llm_verifier(llm_func: Callable) -> Callable:
    """
    Create a verifier function that uses an LLM to evaluate steps.
    
    Args:
        llm_func: Callable that takes a prompt and returns text
        
    Returns:
        Verifier function compatible with ProcessRewardModel
    """
    def verifier(step_content: str, problem: str) -> Tuple[VerificationResult, float, str]:
        prompt = f"""Evaluate this reasoning step for the given problem.

Problem: {problem}

Reasoning step: {step_content}

Evaluate if this step is:
- CORRECT: logically sound and moving toward the correct solution
- INCORRECT: contains errors or logical fallacies
- UNCERTAIN: not enough information to determine

Respond in this format:
Result: [CORRECT|INCORRECT|UNCERTAIN]
Confidence: [0.0 to 1.0]
Feedback: [brief explanation]"""

        try:
            response = llm_func(prompt)
            if not response:
                return VerificationResult.UNCERTAIN, 0.0, "Empty response from verifier"

            # Parse response
            response_lower = response.lower()
            if "result: correct" in response_lower:
                result = VerificationResult.CORRECT
            elif "result: incorrect" in response_lower:
                result = VerificationResult.INCORRECT
            else:
                result = VerificationResult.UNCERTAIN

            # Extract confidence
            confidence = 0.5
            for line in response.split("\n"):
                if "confidence:" in line.lower():
                    try:
                        confidence = float(line.split(":")[1].strip())
                    except ValueError:
                        pass
                    break

            # Extract feedback
            feedback = ""
            for line in response.split("\n"):
                if "feedback:" in line.lower():
                    feedback = line.split(":", 1)[1].strip() if ":" in line else ""
                    break

            confidence = max(0.0, min(1.0, confidence))
            return result, confidence, feedback

        except Exception as e:
            return VerificationResult.UNCERTAIN, 0.0, f"Verifier error: {e}"

    return verifier


# Singleton
prm_orchestrator = PRMOrchestrator()
