"""
╔══════════════════════════════════════════════════════════════╗
║      DSPY INTEGRATION - Programmatic Prompt Optimization     ║
╚══════════════════════════════════════════════════════════════╝

DSPy-style programmatic prompt engineering:
- Signatures: typed input/output specifications
- Optimizers: automatic prompt improvement via telemetry
- Metrics: evaluation-driven optimization
- Few-shot: automatic example selection and management

Inspirado no DSPy (Stanford) mas implementado nativamente
para integrar com o ecossistema Mythos AI sem dependência externa.
"""

import time
import json
import random
import logging
import threading
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Callable, Type
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

logger = logging.getLogger(__name__)


class FieldType(Enum):
    """Supported field types for DSPy signatures."""
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    LIST = "list"
    DICT = "dict"
    CODE = "code"
    JSON = "json"
    MARKDOWN = "markdown"


@dataclass
class SignatureField:
    """A single field in a DSPy-style signature."""
    name: str
    field_type: FieldType = FieldType.STRING
    description: str = ""
    prefix: str = ""  # e.g., "Question:" or "Answer:"
    required: bool = True
    default: Any = None
    examples: List[str] = field(default_factory=list)


@dataclass
class Signature:
    """
    DSPy-style typed signature for prompt input/output.
    
    Example:
        sig = Signature(
            name="qa",
            inputs=[SignatureField("question", description="The user question")],
            outputs=[SignatureField("answer", description="The answer")]
        )
    """
    name: str
    inputs: List[SignatureField] = field(default_factory=list)
    outputs: List[SignatureField] = field(default_factory=list)
    description: str = ""
    instructions: str = ""


@dataclass
class Example:
    """A DSPy-style example with input/output fields."""
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    metadata: Dict = field(default_factory=dict)
    score: float = 0.0


@dataclass
class TelemetrySample:
    """A single telemetry sample for optimization."""
    prompt_hash: str
    input_vars: Dict[str, Any]
    output: str
    latency_ms: float
    tokens_used: int
    success: bool
    score: float = 0.0
    feedback: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class OptimizerConfig:
    """Configuration for DSPy optimizers."""
    max_bootstrap_demos: int = 8
    min_examples_for_optimization: int = 5
    optimization_interval: int = 50  # Telemetry samples between optimizations
    exploration_rate: float = 0.1
    temperature_range: Tuple[float, float] = (0.3, 1.0)
    max_instruction_length: int = 500


class PromptOptimizer:
    """
    DSPy-style prompt optimizer that improves prompts based on telemetry.
    
    Features:
    - Automatic instruction refinement
    - Optimal temperature selection
    - Few-shot example selection
    - Performance tracking per prompt variant
    """

    def __init__(self, config: Optional[OptimizerConfig] = None):
        self.config = config or OptimizerConfig()
        self._lock = threading.RLock()
        self._telemetry: Dict[str, List[TelemetrySample]] = defaultdict(list)
        self._best_performers: Dict[str, Dict] = {}
        self._prompt_variants: Dict[str, List[str]] = defaultdict(list)
        self._variant_scores: Dict[str, List[float]] = defaultdict(list)
        self._optimization_count = 0

    def record_sample(self, sample: TelemetrySample):
        """Record a telemetry sample for optimization."""
        with self._lock:
            self._telemetry[sample.prompt_hash].append(sample)
            # Keep only last 200 samples per prompt
            if len(self._telemetry[sample.prompt_hash]) > 200:
                self._telemetry[sample.prompt_hash] = \
                    self._telemetry[sample.prompt_hash][-200:]

    def optimize(self, prompt_hash: str) -> Dict:
        """
        Optimize a prompt based on accumulated telemetry.
        Returns optimization suggestions.
        """
        with self._lock:
            samples = self._telemetry.get(prompt_hash, [])
            if len(samples) < self.config.min_examples_for_optimization:
                return {"optimized": False, "reason": "Not enough samples"}

            self._optimization_count += 1

            # Analyze performance
            success_rate = sum(1 for s in samples if s.success) / len(samples)
            avg_latency = sum(s.latency_ms for s in samples) / len(samples)
            avg_score = sum(s.score for s in samples) / len(samples)

            # Score by prompt variant
            variants = self._prompt_variants.get(prompt_hash, [])
            variant_scores = self._variant_scores.get(prompt_hash, [])

            # Find best variant
            best_variant = ""
            best_score = 0.0
            if variant_scores:
                best_idx = max(range(len(variant_scores)), key=lambda i: variant_scores[i])
                if variants:
                    best_variant = variants[best_idx] if best_idx < len(variants) else ""
                    best_score = variant_scores[best_idx]

            # Extract successful examples for few-shot
            successful = [s for s in samples if s.success and s.score > 0.7]
            top_examples = sorted(successful, key=lambda s: s.score, reverse=True)[
                :self.config.max_bootstrap_demos
            ]

            # Suggest optimal temperature
            temp_scores = defaultdict(list)
            for s in samples:
                temp_key = round(s.latency_ms / 1000, 1)
                temp_scores[temp_key].append(s.score)

            best_temp = 0.7
            if temp_scores:
                best_temp = max(
                    temp_scores,
                    key=lambda t: sum(temp_scores[t]) / len(temp_scores[t])
                )

            result = {
                "optimized": True,
                "optimization_round": self._optimization_count,
                "current_metrics": {
                    "success_rate": round(success_rate, 3),
                    "avg_latency_ms": round(avg_latency, 1),
                    "avg_score": round(avg_score, 3),
                    "total_samples": len(samples),
                },
                "suggestions": {
                    "temperature": round(best_temp, 2),
                    "num_examples": len(top_examples),
                    "best_variant": best_variant if variants else "default",
                    "best_variant_score": round(best_score, 3),
                },
                "top_examples": [
                    {
                        "inputs": s.input_vars,
                        "output": s.output[:200],
                        "score": s.score,
                    }
                    for s in top_examples[:5]
                ],
            }

            self._best_performers[prompt_hash] = result
            return result

    def select_examples(
        self,
        prompt_hash: str,
        input_vars: Dict[str, Any],
        max_examples: int = 5
    ) -> List[Dict]:
        """Select the best few-shot examples for a given input."""
        samples = self._telemetry.get(prompt_hash, [])
        successful = [s for s in samples if s.success and s.score > 0.7]

        if not successful:
            return []

        # Score examples by similarity to current input
        scored = []
        for s in successful:
            similarity = self._compute_similarity(s.input_vars, input_vars)
            scored.append((similarity, s))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            {
                "inputs": s.input_vars,
                "output": s.output[:500],
            }
            for _, s in scored[:max_examples]
        ]

    def register_variant(self, prompt_hash: str, variant: str, score: float):
        """Register a prompt variant and its score."""
        with self._lock:
            self._prompt_variants[prompt_hash].append(variant)
            self._variant_scores[prompt_hash].append(score)

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                "total_optimizations": self._optimization_count,
                "prompts_tracked": len(self._telemetry),
                "total_samples": sum(len(v) for v in self._telemetry.values()),
                "best_performers": {
                    k: v["current_metrics"]
                    for k, v in self._best_performers.items()
                },
            }

    @staticmethod
    def _compute_similarity(a: Dict, b: Dict) -> float:
        """Compute similarity between two input dictionaries."""
        if not a or not b:
            return 0.0
        keys = set(a.keys()) | set(b.keys())
        if not keys:
            return 0.0
        matches = sum(1 for k in keys if a.get(k) == b.get(k))
        return matches / len(keys)


class SignatureCompiler:
    """
    Compiles DSPy signatures into optimized prompt templates.
    Manages the full pipeline: signature → template → optimized prompt.
    """

    def __init__(self, optimizer: Optional[PromptOptimizer] = None):
        self.optimizer = optimizer or PromptOptimizer()
        self._signatures: Dict[str, Signature] = {}
        self._lock = threading.RLock()

    def register_signature(self, sig: Signature):
        """Register a DSPy signature."""
        with self._lock:
            self._signatures[sig.name] = sig
            logger.info("Signature registered: %s (%d inputs → %d outputs)",
                        sig.name, len(sig.inputs), len(sig.outputs))

    def compile(self, sig_name: str, **kwargs) -> Tuple[str, str]:
        """
        Compile a signature into a prompt template.
        
        Returns:
            Tuple of (system_prompt, prompt_hash)
        """
        sig = self._signatures.get(sig_name)
        if not sig:
            raise ValueError(f"Unknown signature: {sig_name}")

        # Build input/output descriptions
        input_desc = "\n".join(
            f"  {f.prefix or f.name}: {f.description or f.name}"
            for f in sig.inputs
        )
        output_desc = "\n".join(
            f"  {f.prefix or f.name}: {f.description or f.name}"
            for f in sig.outputs
        )

        system_prompt = f"{sig.description}\n\n"
        if sig.instructions:
            system_prompt += f"Instructions: {sig.instructions}\n\n"

        system_prompt += "Input Fields:\n" + input_desc + "\n\n"
        system_prompt += "Output Fields:\n" + output_desc + "\n\n"

        # Add formatting instructions
        system_prompt += """Responda APENAS com os campos de saída solicitados.
Cada campo deve estar em uma linha separada no formato 'Campo: valor'.
Seja conciso e direto."""

        # Generate hash for tracking
        prompt_hash = hashlib.md5(
            (sig_name + system_prompt + json.dumps(kwargs, sort_keys=True)).encode()
        ).hexdigest()[:12]

        return system_prompt, prompt_hash

    def compile_with_examples(
        self,
        sig_name: str,
        input_vars: Dict[str, Any],
        **kwargs
    ) -> Tuple[str, str, List[Dict]]:
        """Compile signature with optimized few-shot examples."""
        system_prompt, prompt_hash = self.compile(sig_name, **kwargs)
        examples = self.optimizer.select_examples(prompt_hash, input_vars)
        return system_prompt, prompt_hash, examples

    def get_signature(self, name: str) -> Optional[Signature]:
        return self._signatures.get(name)


class DSPyEngine:
    """
    Main DSPy integration engine.
    Orchestrates prompt compilation, optimization, and execution.
    """

    def __init__(self):
        self.compiler = SignatureCompiler()
        self.optimizer = self.compiler.optimizer
        self._lock = threading.RLock()
        self._execution_stats = defaultdict(int)
        self._register_default_signatures()

    def _register_default_signatures(self):
        """Register built-in DSPy signatures for common tasks."""
        default_signatures = [
            Signature(
                name="qa",
                description="Question answering task",
                inputs=[
                    SignatureField("question", description="The question to answer"),
                    SignatureField("context", description="Optional context for the question"),
                ],
                outputs=[
                    SignatureField("answer", description="The answer to the question"),
                ],
                instructions="Answer the question based on the provided context.",
            ),
            Signature(
                name="code_generation",
                description="Code generation task",
                inputs=[
                    SignatureField("task", description="What the code should do"),
                    SignatureField("language", description="Programming language"),
                    SignatureField("constraints", description="Optional constraints"),
                ],
                outputs=[
                    SignatureField("code", FieldType.CODE, description="Generated code"),
                    SignatureField("explanation", description="Brief explanation"),
                ],
                instructions="Generate clean, well-documented code.",
            ),
            Signature(
                name="analysis",
                description="Analysis and reasoning task",
                inputs=[
                    SignatureField("data", description="Data to analyze"),
                    SignatureField("question", description="Analysis question"),
                ],
                outputs=[
                    SignatureField("analysis", description="Detailed analysis"),
                    SignatureField("conclusion", description="Key conclusion"),
                    SignatureField("confidence", FieldType.FLOAT, description="Confidence score 0-1"),
                ],
                instructions="Analyze the data thoroughly and provide insights.",
            ),
            Signature(
                name="translation",
                description="Translation task",
                inputs=[
                    SignatureField("text", description="Text to translate"),
                    SignatureField("source_lang", description="Source language"),
                    SignatureField("target_lang", description="Target language"),
                ],
                outputs=[
                    SignatureField("translated_text", description="The translated text"),
                ],
                instructions="Translate accurately while preserving meaning and tone.",
            ),
            Signature(
                name="summarization",
                description="Text summarization task",
                inputs=[
                    SignatureField("document", description="Document to summarize"),
                    SignatureField("max_length", FieldType.INTEGER, description="Maximum summary length"),
                ],
                outputs=[
                    SignatureField("summary", description="Condensed summary"),
                    SignatureField("key_points", FieldType.LIST, description="Key points extracted"),
                ],
                instructions="Summarize the document while preserving key information.",
            ),
            Signature(
                name="classification",
                description="Text classification task",
                inputs=[
                    SignatureField("text", description="Text to classify"),
                    SignatureField("categories", FieldType.LIST, description="Possible categories"),
                ],
                outputs=[
                    SignatureField("category", description="Selected category"),
                    SignatureField("confidence", FieldType.FLOAT, description="Confidence 0-1"),
                ],
                instructions="Classify the text into the most appropriate category.",
            ),
        ]

        for sig in default_signatures:
            self.compiler.register_signature(sig)

    def execute(
        self,
        sig_name: str,
        inputs: Dict[str, Any],
        llm_call: Callable,
        record_telemetry: bool = True,
        **kwargs
    ) -> Dict:
        """
        Execute a DSPy signature with automatic optimization.
        
        Args:
            sig_name: Name of registered signature
            inputs: Input values for the signature
            llm_call: Function to call LLM (prompt → response)
            record_telemetry: Whether to record for optimization
            
        Returns:
            Dict with prompt, response, examples, and metrics
        """
        start = time.time()

        # Compile prompt with examples
        system_prompt, prompt_hash, examples = self.compiler.compile_with_examples(
            sig_name, inputs, **kwargs
        )

        # Build full prompt
        full_prompt = f"{system_prompt}\n\n"
        if examples:
            full_prompt += "Examples:\n"
            for i, ex in enumerate(examples, 1):
                full_prompt += f"Example {i}:\n"
                for k, v in ex["inputs"].items():
                    full_prompt += f"{k}: {v}\n"
                full_prompt += f"Output: {ex.get('output', '')}\n\n"

        full_prompt += "\nInput:\n"
        for k, v in inputs.items():
            full_prompt += f"{k}: {v}\n"

        full_prompt += "\nOutput:\n"

        # Execute LLM call
        try:
            response = llm_call(full_prompt)
            success = bool(response)
        except Exception as e:
            response = f"Error: {e}"
            success = False

        elapsed = (time.time() - start) * 1000

        # Record telemetry
        if record_telemetry:
            sample = TelemetrySample(
                prompt_hash=prompt_hash,
                input_vars=inputs,
                output=response[:1000] if response else "",
                latency_ms=elapsed,
                tokens_used=int(elapsed / 100),  # Approximate
                success=success,
                score=1.0 if success else 0.0,
            )
            self.optimizer.record_sample(sample)

            # Trigger optimization periodically
            samples = self.optimizer._telemetry.get(prompt_hash, [])
            if len(samples) % self.optimizer.config.optimization_interval == 0:
                self.optimizer.optimize(prompt_hash)

        with self._lock:
            self._execution_stats["total_executions"] += 1
            if success:
                self._execution_stats["successful"] += 1

        return {
            "success": success,
            "response": response,
            "prompt_hash": prompt_hash,
            "examples_used": len(examples),
            "latency_ms": round(elapsed, 1),
            "signature": sig_name,
        }

    def create_signature(
        self,
        name: str,
        inputs: List[Dict],
        outputs: List[Dict],
        description: str = "",
        instructions: str = "",
    ) -> Signature:
        """Create and register a new signature dynamically."""
        sig = Signature(
            name=name,
            inputs=[
                SignatureField(
                    name=i.get("name", f"input_{idx}"),
                    field_type=FieldType(i.get("type", "string")),
                    description=i.get("description", ""),
                    prefix=i.get("prefix", ""),
                )
                for idx, i in enumerate(inputs)
            ],
            outputs=[
                SignatureField(
                    name=o.get("name", f"output_{idx}"),
                    field_type=FieldType(o.get("type", "string")),
                    description=o.get("description", ""),
                    prefix=o.get("prefix", ""),
                )
                for idx, o in enumerate(outputs)
            ],
            description=description,
            instructions=instructions,
        )
        self.compiler.register_signature(sig)
        return sig

    def get_statistics(self) -> Dict:
        with self._lock:
            return {
                **dict(self._execution_stats),
                "registered_signatures": len(self.compiler._signatures),
                "optimizer": self.optimizer.get_statistics(),
            }


# Singleton
dspy_engine = DSPyEngine()
