"""
MYTHOS AI - DSPy Signatures & Modules
Assinaturas DSPy pré-configuradas para tarefas comuns
"""

import logging
from typing import Optional, Dict, List, Any

_logger = logging.getLogger(__name__)

try:
    import dspy
    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False
    # Mock dspy module (nunca executado quando DSPY_AVAILABLE=False)
    class _MockSignature:
        pass

    class _MockDSPy:
        Signature = _MockSignature
        InputField = staticmethod(lambda **kw: None)
        OutputField = staticmethod(lambda **kw: None)
        ChainOfThought = staticmethod(lambda *a, **kw: None)

    import sys
    sys.modules['dspy'] = _MockDSPy()
    import dspy
    _logger.warning("DSPy not available")


# ═══ Code-Related Signatures ═══════════════════════════════════

class CodeGeneration(dspy.Signature):
    """Generate high-quality code based on description."""
    description: str = dspy.InputField(desc="Description of what the code should do")
    language: str = dspy.InputField(desc="Programming language (python, javascript, etc.)")
    context: str = dspy.InputField(desc="Additional context or requirements", default="")
    code: str = dspy.OutputField(desc="Generated code")


class CodeReview(dspy.Signature):
    """Review code for issues and suggest improvements."""
    code: str = dspy.InputField(desc="Code to review")
    language: str = dspy.InputField(desc="Programming language")
    issues: str = dspy.OutputField(desc="List of issues found")
    suggestions: str = dspy.OutputField(desc="Suggestions for improvement")
    score: str = dspy.OutputField(desc="Quality score (1-10)")


class CodeRefactor(dspy.Signature):
    """Refactor code for better quality and maintainability."""
    code: str = dspy.InputField(desc="Code to refactor")
    goals: str = dspy.InputField(desc="Refactoring goals (readability, performance, etc.)")
    refactored_code: str = dspy.OutputField(desc="Refactored code")
    changes: str = dspy.OutputField(desc="Summary of changes made")


class DebugCode(dspy.Signature):
    """Debug code and fix issues."""
    code: str = dspy.InputField(desc="Code with issues")
    error: str = dspy.InputField(desc="Error message or description of the problem")
    fixed_code: str = dspy.OutputField(desc="Fixed code")
    explanation: str = dspy.OutputField(desc="Explanation of the fix")


# ═══ Analysis Signatures ═══════════════════════════════════════

class TextAnalysis(dspy.Signature):
    """Analyze text and extract key information."""
    text: str = dspy.InputField(desc="Text to analyze")
    analysis_type: str = dspy.InputField(desc="Type of analysis (sentiment, summary, etc.)")
    result: str = dspy.OutputField(desc="Analysis result")
    confidence: str = dspy.OutputField(desc="Confidence score (0-1)")


class CodeAnalysis(dspy.Signature):
    """Analyze code and provide insights."""
    code: str = dspy.InputField(desc="Code to analyze")
    analysis_type: str = dspy.InputField(desc="Type of analysis (complexity, security, etc.)")
    result: str = dspy.OutputField(desc="Analysis result")
    metrics: str = dspy.OutputField(desc="Relevant metrics")


class DataExtraction(dspy.Signature):
    """Extract structured data from unstructured text."""
    text: str = dspy.InputField(desc="Text to extract data from")
    schema: str = dspy.InputField(desc="Expected output schema/format")
    extracted_data: str = dspy.OutputField(desc="Extracted structured data")


# ═══ Translation & Conversion Signatures ══════════════════════

class CodeTranslation(dspy.Signature):
    """Translate code from one language to another."""
    source_code: str = dspy.InputField(desc="Source code to translate")
    source_language: str = dspy.InputField(desc="Source programming language")
    target_language: str = dspy.InputField(desc="Target programming language")
    translated_code: str = dspy.OutputField(desc="Translated code")
    notes: str = dspy.OutputField(desc="Translation notes")


class JSONToSchema(dspy.Signature):
    """Convert JSON data to schema definition."""
    json_data: str = dspy.InputField(desc="JSON data")
    schema_type: str = dspy.InputField(desc="Schema type (JSON Schema, Pydantic, etc.)")
    schema: str = dspy.OutputField(desc="Generated schema")


# ═══ Q&A Signatures ════════════════════════════════════════════

class TechnicalQA(dspy.Signature):
    """Answer technical questions accurately."""
    question: str = dspy.InputField(desc="Technical question")
    context: str = dspy.InputField(desc="Additional context", default="")
    answer: str = dspy.OutputField(desc="Detailed answer")
    sources: str = dspy.OutputField(desc="Sources or references")


class CodeExplanation(dspy.Signature):
    """Explain code in detail."""
    code: str = dspy.InputField(desc="Code to explain")
    language: str = dspy.InputField(desc="Programming language")
    explanation: str = dspy.OutputField(desc="Detailed explanation")
    key_concepts: str = dspy.OutputField(desc="Key concepts used")


# ═══ DSPy Modules ══════════════════════════════════════════════

class DSPyModules:
    def __init__(self):
        self._modules = {}
        self._init_modules()

    def _init_modules(self):
        if not DSPY_AVAILABLE:
            return
        try:
            self._modules["code_gen"] = dspy.ChainOfThought(CodeGeneration)
            self._modules["code_review"] = dspy.ChainOfThought(CodeReview)
            self._modules["code_refactor"] = dspy.ChainOfThought(CodeRefactor)
            self._modules["debug"] = dspy.ChainOfThought(DebugCode)
            self._modules["text_analysis"] = dspy.ChainOfThought(TextAnalysis)
            self._modules["code_analysis"] = dspy.ChainOfThought(CodeAnalysis)
            self._modules["data_extraction"] = dspy.ChainOfThought(DataExtraction)
            self._modules["code_translation"] = dspy.ChainOfThought(CodeTranslation)
            self._modules["json_schema"] = dspy.ChainOfThought(JSONToSchema)
            self._modules["tech_qa"] = dspy.ChainOfThought(TechnicalQA)
            self._modules["code_explanation"] = dspy.ChainOfThought(CodeExplanation)
            _logger.info("DSPy modules initialized: %s", list(self._modules.keys()))
        except Exception as e:
            _logger.warning("DSPy modules init failed: %s", e)

    def generate_code(self, description: str, language: str = "python", context: str = "") -> dict:
        if not DSPY_AVAILABLE or "code_gen" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["code_gen"](
                description=description,
                language=language,
                context=context,
            )
            return {"code": result.code, "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}

    def review_code(self, code: str, language: str = "python") -> dict:
        if not DSPY_AVAILABLE or "code_review" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["code_review"](code=code, language=language)
            return {
                "issues": result.issues,
                "suggestions": result.suggestions,
                "score": result.score,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def refactor_code(self, code: str, goals: str = "readability") -> dict:
        if not DSPY_AVAILABLE or "code_refactor" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["code_refactor"](code=code, goals=goals)
            return {
                "refactored_code": result.refactored_code,
                "changes": result.changes,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def debug_code(self, code: str, error: str) -> dict:
        if not DSPY_AVAILABLE or "debug" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["debug"](code=code, error=error)
            return {
                "fixed_code": result.fixed_code,
                "explanation": result.explanation,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def analyze_text(self, text: str, analysis_type: str = "sentiment") -> dict:
        if not DSPY_AVAILABLE or "text_analysis" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["text_analysis"](text=text, analysis_type=analysis_type)
            return {
                "result": result.result,
                "confidence": result.confidence,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def extract_data(self, text: str, schema: str = "json") -> dict:
        if not DSPY_AVAILABLE or "data_extraction" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["data_extraction"](text=text, schema=schema)
            return {"extracted_data": result.extracted_data, "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}

    def translate_code(self, source_code: str, source_lang: str, target_lang: str) -> dict:
        if not DSPY_AVAILABLE or "code_translation" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["code_translation"](
                source_code=source_code,
                source_language=source_lang,
                target_language=target_lang,
            )
            return {
                "translated_code": result.translated_code,
                "notes": result.notes,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def answer_question(self, question: str, context: str = "") -> dict:
        if not DSPY_AVAILABLE or "tech_qa" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["tech_qa"](question=question, context=context)
            return {
                "answer": result.answer,
                "sources": result.sources,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def explain_code(self, code: str, language: str = "python") -> dict:
        if not DSPY_AVAILABLE or "code_explanation" not in self._modules:
            return {"error": "DSPy not available"}
        try:
            result = self._modules["code_explanation"](code=code, language=language)
            return {
                "explanation": result.explanation,
                "key_concepts": result.key_concepts,
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}

    def get_stats(self) -> dict:
        return {
            "available": DSPY_AVAILABLE,
            "modules": list(self._modules.keys()),
            "count": len(self._modules),
        }


# ═══ Singleton ══════════════════════════════════════════════════

dspy_modules = DSPyModules()
