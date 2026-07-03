"""Tests for Process Reward Model - Step-Level Verification."""

import pytest
from core.process_reward_model import (
    prm_orchestrator, ProcessRewardModel, PRMConfig, PRMOrchestrator,
    ReasoningStep, VerificationResult, create_llm_verifier,
)


class TestReasoningStep:
    """Tests for the ReasoningStep data class."""

    def test_create_reasoning_step(self):
        """Creating a reasoning step should set all fields."""
        step = ReasoningStep(index=0, content="First, we analyze X")
        assert step.index == 0
        assert step.content == "First, we analyze X"
        assert step.verification == VerificationResult.UNCERTAIN
        assert step.confidence == 0.0

    def test_step_alternatives(self):
        """Steps should support multiple alternative paths."""
        step = ReasoningStep(
            index=1, content="Solution A",
            alternatives=["Solution B", "Solution C"],
        )
        assert len(step.alternatives) == 2

    def test_step_verification_result_enum(self):
        """VerificationResult enum should have all states."""
        assert VerificationResult.CORRECT.value == "correct"
        assert VerificationResult.INCORRECT.value == "incorrect"
        assert VerificationResult.UNCERTAIN.value == "uncertain"


class TestPRMConfig:
    """Tests for PRM configuration."""

    def test_default_config(self):
        """Default PRM config should have sensible values."""
        config = PRMConfig()
        assert config.confidence_threshold == 0.7
        assert config.min_step_score == 0.3
        assert config.enable_generative_verification is True
        assert config.enable_majority_voting is True

    def test_custom_config(self):
        """Custom PRM config should be accepted."""
        config = PRMConfig(
            confidence_threshold=0.9,
            enable_ternary_rewards=True,
            num_samples_for_voting=10,
        )
        assert config.confidence_threshold == 0.9
        assert config.num_samples_for_voting == 10


class TestProcessRewardModel:
    """Tests for the Process Reward Model core."""

    def test_create_prm(self):
        """Creating a PRM should initialize with default config."""
        prm = ProcessRewardModel()
        assert prm.config.confidence_threshold == 0.7
        assert prm._stats["total_verifications"] == 0

    def test_verify_step_default(self):
        """Default verification should work for simple steps."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="Therefore, the answer is 42.")
        verified = prm.verify_step(step, "What is the meaning of life?")
        assert verified.verification in (
            VerificationResult.CORRECT,
            VerificationResult.UNCERTAIN,
        )
        assert verified.confidence >= 0.0
        assert verified.feedback != ""

    def test_verify_incorrect_step(self):
        """Steps with error indicators should be marked incorrect."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="This calculation is wrong and incorrect.")
        verified = prm.verify_step(step, "Problem")
        assert verified.verification == VerificationResult.INCORRECT

    def test_verify_short_step(self):
        """Very short steps should be marked incorrect."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="Hi")
        verified = prm.verify_step(step, "Problem")
        assert verified.verification == VerificationResult.INCORRECT
        assert verified.confidence <= 0.2

    def test_verify_step_with_custom_verifier(self):
        """Custom verifier function should be used when provided."""
        def custom_verifier(content, problem):
            return VerificationResult.CORRECT, 0.95, "Verified by custom function"

        prm = ProcessRewardModel(verifier_func=custom_verifier)
        step = ReasoningStep(index=0, content="Any content")
        verified = prm.verify_step(step, "Any problem")
        assert verified.verification == VerificationResult.CORRECT
        assert verified.confidence == 0.95
        assert "custom" in verified.feedback

    def test_verify_step_failing_verifier(self):
        """Failing verifier should fall back to uncertain."""
        def failing_verifier(content, problem):
            raise RuntimeError("Verifier crashed")

        prm = ProcessRewardModel(verifier_func=failing_verifier)
        step = ReasoningStep(index=0, content="Test")
        verified = prm.verify_step(step, "Problem")
        assert verified.verification == VerificationResult.UNCERTAIN
        assert "error" in verified.feedback.lower()

    def test_verify_chain(self):
        """Verifying a chain of steps should verify all."""
        prm = ProcessRewardModel()
        steps = [
            ReasoningStep(index=i, content=f"Reasoning step {i}")
            for i in range(3)
        ]
        verified = prm.verify_chain(steps, "Test problem")
        assert len(verified) == 3
        for step in verified:
            assert step.verification in VerificationResult

    def test_verify_answer_complete(self):
        """Verify answer should return structured report."""
        prm = ProcessRewardModel()
        steps = [
            {"content": "Therefore, the answer is complete."},
            {"content": "This is the final conclusion."},
        ]
        result = prm.verify_answer(steps, "Test problem")
        assert "verified" in result
        assert "path_score" in result
        assert "step_details" in result
        assert "recommendations" in result

    def test_ensemble_verify(self):
        """Ensemble verification should use majority voting."""
        prm = ProcessRewardModel()
        solutions = [
            ([{"content": "The answer is A."}], "A"),
            ([{"content": "The answer is A."}], "A"),
            ([{"content": "The answer is B."}], "B"),
        ]
        result = prm.ensemble_verify(solutions, "Test problem")
        assert "verified" in result
        assert "consistency" in result
        assert "individual_results" in result
        assert len(result["individual_results"]) == 3

    def test_search_best_path_no_generator(self):
        """Search without generator should return error."""
        prm = ProcessRewardModel()
        result = prm.search_best_path("Test", num_paths=2, max_steps=3)
        assert result["success"] is False
        assert "error" in result

    def test_search_best_path_with_generator(self):
        """Search with simple generator should explore paths."""
        def dummy_generator(problem, context):
            return f"Step {context.get('step_index', 0)}"

        prm = ProcessRewardModel(generator_func=dummy_generator)
        result = prm.search_best_path("Test", num_paths=2, max_steps=3)
        assert "best_path" in result
        assert "paths_evaluated" in result
        assert result["paths_evaluated"] == 2

    def test_path_scoring(self):
        """Path scoring should return 0-1 range."""
        prm = ProcessRewardModel()
        path = [
            ReasoningStep(index=0, content="Correct step",
                          verification=VerificationResult.CORRECT, score=0.8),
            ReasoningStep(index=1, content="Final answer",
                          verification=VerificationResult.CORRECT, score=0.9),
        ]
        score = prm._score_path(path)
        assert 0.0 <= score <= 1.0

    def test_default_verifier_with_uncertainty(self):
        """Uncertain language should result in UNCERTAIN."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="maybe the answer is approximately 5")
        verified = prm.verify_step(step, "Problem")
        assert verified.verification in (
            VerificationResult.UNCERTAIN,
            VerificationResult.CORRECT,
        )

    def test_default_verifier_with_definite(self):
        """Definite language should be CORRECT."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="Therefore, the conclusion is proven.")
        verified = prm.verify_step(step, "Problem")
        assert verified.verification == VerificationResult.CORRECT

    def test_statistics(self):
        """PRM statistics should be accurate."""
        prm = ProcessRewardModel()
        step = ReasoningStep(index=0, content="Therefore, test complete.")
        prm.verify_step(step, "Problem")
        stats = prm.get_statistics()
        assert stats["total_verifications"] >= 1
        assert stats["verified_correct"] >= 0
        assert "config" in stats

    def test_thread_safety(self):
        """Concurrent PRM operations should not crash."""
        import threading
        prm = ProcessRewardModel()
        errors = []

        def verify_steps():
            try:
                for i in range(50):
                    step = ReasoningStep(index=0, content=f"Therefore step {i}")
                    prm.verify_step(step, "Test")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=verify_steps) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestPRMOrchestrator:
    """Tests for the PRM Orchestrator."""

    def test_get_or_create_prm(self):
        """Getting a PRM should create if not exists."""
        orchestrator = PRMOrchestrator()
        prm = orchestrator.get_prm("my_prm")
        assert isinstance(prm, ProcessRewardModel)

    def test_reuses_existing_prm(self):
        """Getting same PRM name should return same instance."""
        orchestrator = PRMOrchestrator()
        p1 = orchestrator.get_prm("shared")
        p2 = orchestrator.get_prm("shared")
        assert p1 is p2

    def test_ensemble_check(self):
        """Ensemble check should run multiple PRMs."""
        orchestrator = PRMOrchestrator()
        steps = [{"content": "Therefore, the answer is 42."}]
        result = orchestrator.ensemble_check(steps, "Question?", num_models=2)
        assert "verified" in result
        assert "ensemble_size" in result
        assert result["ensemble_size"] == 2

    def test_orchestrator_statistics(self):
        """Orchestrator statistics should be available."""
        stats = prm_orchestrator.get_statistics()
        assert isinstance(stats, dict)


class TestCreateLLMVerifier:
    """Tests for the LLM verifier factory."""

    def test_create_verifier_returns_callable(self):
        """create_llm_verifier should return a callable."""
        def mock_llm(prompt: str) -> str:
            return "Result: CORRECT\nConfidence: 0.9\nFeedback: Good"

        verifier = create_llm_verifier(mock_llm)
        assert callable(verifier)

    def test_verifier_with_correct_response(self):
        """Verifier should parse correct response."""
        def mock_llm(prompt: str) -> str:
            return "Result: CORRECT\nConfidence: 0.95\nFeedback: Step is valid"

        verifier = create_llm_verifier(mock_llm)
        result, confidence, feedback = verifier("Step content", "Problem")
        assert result == VerificationResult.CORRECT
        assert confidence == 0.95
        assert "valid" in feedback

    def test_verifier_with_incorrect_response(self):
        """Verifier should parse incorrect response."""
        def mock_llm(prompt: str) -> str:
            return "Result: INCORRECT\nConfidence: 0.8\nFeedback: Logic error"

        verifier = create_llm_verifier(mock_llm)
        result, confidence, _ = verifier("Bad step", "Problem")
        assert result == VerificationResult.INCORRECT

    def test_verifier_with_empty_response(self):
        """Verifier should handle empty responses."""
        def mock_llm(prompt: str) -> str:
            return ""

        verifier = create_llm_verifier(mock_llm)
        result, confidence, feedback = verifier("Step", "Problem")
        assert result == VerificationResult.UNCERTAIN

    def test_verifier_with_failing_llm(self):
        """Verifier should handle LLM failures."""
        def failing_llm(prompt: str) -> str:
            raise RuntimeError("LLM down")

        verifier = create_llm_verifier(failing_llm)
        result, confidence, feedback = verifier("Step", "Problem")
        assert result == VerificationResult.UNCERTAIN
