"""Tests for DSPy integration - Programmatic Prompt Optimization."""

import pytest
from core.dspy_integration import (
    dspy_engine, DSPyEngine, SignatureCompiler, PromptOptimizer,
    Signature, SignatureField, FieldType, OptimizerConfig, TelemetrySample,
)


class TestSignatureAndFields:
    """Tests for DSPy-style signatures and field definitions."""

    def test_signature_creation(self):
        """Create a signature with input and output fields."""
        sig = Signature(
            name="test_sig",
            inputs=[SignatureField("query", description="The input query")],
            outputs=[SignatureField("response", description="The response")],
            description="A test signature",
        )
        assert sig.name == "test_sig"
        assert len(sig.inputs) == 1
        assert len(sig.outputs) == 1
        assert sig.inputs[0].name == "query"
        assert sig.outputs[0].name == "response"

    def test_signature_field_types(self):
        """All field types should be accessible via FieldType enum."""
        assert FieldType.STRING.value == "string"
        assert FieldType.INTEGER.value == "integer"
        assert FieldType.CODE.value == "code"
        assert FieldType.JSON.value == "json"
        assert FieldType.FLOAT.value == "float"
        assert FieldType.BOOLEAN.value == "boolean"
        assert FieldType.LIST.value == "list"

    def test_signature_default_values(self):
        """Signature fields should support default values."""
        field = SignatureField("count", FieldType.INTEGER, default=0)
        assert field.default == 0
        assert field.required is True

    def test_signature_with_examples(self):
        """Signature fields should support example values."""
        field = SignatureField("code", FieldType.CODE, examples=["print('hello')"])
        assert len(field.examples) == 1
        assert "hello" in field.examples[0]


class TestPromptOptimizer:
    """Tests for the DSPy-style prompt optimizer."""

    def test_initialization(self):
        """Optimizer should initialize with default config."""
        optimizer = PromptOptimizer()
        assert optimizer.config.max_bootstrap_demos == 8
        assert optimizer.config.min_examples_for_optimization == 5

    def test_initialization_with_custom_config(self):
        """Optimizer should accept custom config."""
        config = OptimizerConfig(max_bootstrap_demos=3, min_examples_for_optimization=2)
        optimizer = PromptOptimizer(config)
        assert optimizer.config.max_bootstrap_demos == 3
        assert optimizer.config.min_examples_for_optimization == 2

    def test_record_and_optimize(self):
        """Recording samples should enable optimization."""
        optimizer = PromptOptimizer(OptimizerConfig(min_examples_for_optimization=2))
        sample = TelemetrySample(
            prompt_hash="test_hash",
            input_vars={"q": "hello"},
            output="world",
            latency_ms=100,
            tokens_used=50,
            success=True,
            score=0.9,
        )
        optimizer.record_sample(sample)
        optimizer.record_sample(sample)

        result = optimizer.optimize("test_hash")
        assert result["optimized"] is True
        assert result["current_metrics"]["success_rate"] == 1.0
        assert result["current_metrics"]["total_samples"] == 2

    def test_optimize_insufficient_samples(self):
        """Optimization should not run with too few samples."""
        optimizer = PromptOptimizer()
        sample = TelemetrySample(
            prompt_hash="new_hash", input_vars={}, output="",
            latency_ms=0, tokens_used=0, success=True,
        )
        optimizer.record_sample(sample)
        result = optimizer.optimize("new_hash")
        assert result["optimized"] is False

    def test_select_examples_empty(self):
        """Selecting examples with no data should return empty list."""
        optimizer = PromptOptimizer()
        examples = optimizer.select_examples("unknown_hash", {"q": "test"})
        assert examples == []

    def test_statistics_tracking(self):
        """Optimizer should track statistics."""
        optimizer = PromptOptimizer()
        stats = optimizer.get_statistics()
        assert stats["total_optimizations"] == 0
        assert stats["prompts_tracked"] == 0
        assert stats["total_samples"] == 0

    def test_register_variant(self):
        """Registering variants should work."""
        optimizer = PromptOptimizer()
        optimizer.register_variant("hash1", "variant_a", 0.8)
        assert "hash1" in optimizer._prompt_variants
        assert optimizer._prompt_variants["hash1"] == ["variant_a"]
        assert optimizer._variant_scores["hash1"] == [0.8]

    def test_thread_safety(self):
        """Concurrent access should not crash."""
        import threading
        optimizer = PromptOptimizer()
        errors = []

        def add_samples():
            try:
                for i in range(50):
                    sample = TelemetrySample(
                        prompt_hash=f"hash_{i % 5}", input_vars={}, output="",
                        latency_ms=0, tokens_used=0, success=True, score=0.5,
                    )
                    optimizer.record_sample(sample)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=add_samples) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        stats = optimizer.get_statistics()
        assert stats["total_samples"] == 500


class TestSignatureCompiler:
    """Tests for the signature-to-prompt compiler."""

    def test_compile_registered_signature(self):
        """Compiling a registered signature should return prompt and hash."""
        compiler = SignatureCompiler()
        sig = Signature(
            name="greet",
            inputs=[SignatureField("name", description="Person's name")],
            outputs=[SignatureField("greeting", description="The greeting")],
        )
        compiler.register_signature(sig)
        prompt, prompt_hash = compiler.compile("greet")
        assert "name" in prompt
        assert "greeting" in prompt
        assert len(prompt_hash) == 12

    def test_compile_unknown_signature(self):
        """Compiling an unknown signature should raise ValueError."""
        compiler = SignatureCompiler()
        with pytest.raises(ValueError):
            compiler.compile("nonexistent")

    def test_compile_with_examples(self):
        """Compile with examples should include them when available."""
        compiler = SignatureCompiler()
        sig = Signature(
            name="test_examples",
            inputs=[SignatureField("x")],
            outputs=[SignatureField("y")],
        )
        compiler.register_signature(sig)
        prompt, prompt_hash, examples = compiler.compile_with_examples(
            "test_examples", {"x": "hello"}
        )
        assert isinstance(prompt, str)
        assert isinstance(prompt_hash, str)
        assert isinstance(examples, list)


class TestDSPyEngine:
    """Tests for the main DSPy Engine singleton."""

    def test_default_signatures_registered(self):
        """DSPyEngine should register 6 default signatures."""
        assert len(dspy_engine.compiler._signatures) >= 6

    def test_execute_with_mock_llm(self):
        """Execute with a mock LLM should work end-to-end."""
        def mock_llm(prompt: str) -> str:
            return "Mock answer"

        result = dspy_engine.execute(
            sig_name="qa",
            inputs={"question": "What is AI?"},
            llm_call=mock_llm,
        )
        assert result["success"] is True
        assert result["response"] == "Mock answer"
        assert result["signature"] == "qa"
        assert "examples_used" in result
        assert "latency_ms" in result

    def test_execute_failure(self):
        """Execute with failing LLM should report failure."""
        def failing_llm(prompt: str) -> str:
            raise RuntimeError("LLM unavailable")

        # Use a fresh engine to avoid shared state issues
        engine = DSPyEngine()
        result = engine.execute(
            sig_name="qa",
            inputs={"question": "test"},
            llm_call=failing_llm,
            record_telemetry=False,
        )
        assert result["success"] is False
        assert "Error" in result["response"]

    def test_create_dynamic_signature(self):
        """Creating a signature dynamically should work."""
        sig = dspy_engine.create_signature(
            name="dynamic_test",
            inputs=[{"name": "text", "type": "string", "description": "Input text"}],
            outputs=[{"name": "result", "type": "string", "description": "Output"}],
        )
        assert sig.name == "dynamic_test"
        assert len(sig.inputs) == 1
        assert len(sig.outputs) == 1

    def test_get_statistics(self):
        """Engine statistics should be available."""
        stats = dspy_engine.get_statistics()
        assert "registered_signatures" in stats
        assert stats["registered_signatures"] >= 6

    def test_qa_signature(self):
        """QA signature should work with specific question."""
        def mock_llm(prompt: str) -> str:
            return "42"

        # Use a fresh engine to avoid shared state
        engine = DSPyEngine()
        result = engine.execute(
            sig_name="qa",
            inputs={"question": "What is 6*7?", "context": "Math quiz"},
            llm_call=mock_llm,
            record_telemetry=False,
        )
        assert result["success"] is True
        assert result["response"] == "42"

    def test_code_generation_signature(self):
        """Code generation signature should work."""
        def mock_llm(prompt: str) -> str:
            return "def hello():\n    print('hi')"

        result = dspy_engine.execute(
            sig_name="code_generation",
            inputs={"task": "Print hello", "language": "python"},
            llm_call=mock_llm,
            record_telemetry=False,
        )
        assert result["success"] is True

    def test_classification_signature(self):
        """Classification signature should work."""
        def mock_llm(prompt: str) -> str:
            return "positive"

        result = dspy_engine.execute(
            sig_name="classification",
            inputs={"text": "Great product!", "categories": ["positive", "negative"]},
            llm_call=mock_llm,
            record_telemetry=False,
        )
        assert result["success"] is True


class TestDSPyEngineThreadSafety:
    """Tests for thread safety of the DSPy engine."""

    def test_concurrent_executions(self):
        """Multiple concurrent executions should not crash."""
        import threading

        def mock_llm(prompt: str) -> str:
            return "result"

        errors = []
        def run():
            try:
                dspy_engine.execute(
                    sig_name="qa",
                    inputs={"question": "test"},
                    llm_call=mock_llm,
                    record_telemetry=False,
                )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
