"""
╔══════════════════════════════════════════════════════════════╗
║       CONTEXT SUMMARIZER - Auto-Compression for Long        ║
║       Conversations (Fable 5 / ChatGPT-style)               ║
╚══════════════════════════════════════════════════════════════╝

Three-tier summarization strategy:
1. Extractive: Pull key sentences, decisions, and facts
2. Abaptive: Merge related topics into compressed blocks
3. LLM-enhanced: Use available LLM for high-quality summaries

Auto-triggers when context usage hits 70% threshold.
Preserves: user requests, tool results, decisions, code blocks.
Compresses: greetings, acknowledgments, verbose explanations.
"""

import re
import time
import json
import logging
import threading
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class SummaryResult:
    """Result of a summarization operation."""
    summary_text: str = ""
    original_tokens: int = 0
    compressed_tokens: int = 0
    compression_ratio: float = 1.0
    key_decisions: List[str] = field(default_factory=list)
    key_facts: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    messages_consumed: int = 0
    method: str = "extractive"  # extractive | adaptive | llm_enhanced


# ─── Portuguese Stop Words (lightweight) ──────────────────────

_PT_STOP_WORDS = frozenset([
    'o', 'a', 'os', 'as', 'um', 'uma', 'uns', 'umas',
    'de', 'do', 'da', 'dos', 'das', 'no', 'na', 'nos', 'nas',
    'por', 'para', 'com', 'sem', 'sob', 'entre',
    'e', 'ou', 'mas', 'porém', 'contudo', 'todavia',
    'que', 'se', 'como', 'quando', 'onde', 'porque', 'por que',
    'eu', 'tu', 'ele', 'ela', 'nós', 'vocês', 'eles', 'elas',
    'me', 'te', 'lhe', 'nos', 'vos', 'lhes',
    'isso', 'isto', 'aquele', 'aquela', 'este', 'esta',
    'muito', 'mais', 'menos', 'bem', 'mal', 'já',
    'ser', 'estar', 'ter', 'fazer', 'poder', 'querer',
    'sim', 'não', 'obrigado', 'obrigada', 'por favor',
    'ok', 'blz', 'beleza', 'valeu', 'thanks',
])


class ContextSummarizer:
    """
    Intelligent conversation summarizer.

    Uses multi-tier compression:
    - Tier 1 (Extractive): Extract key sentences by importance scoring
    - Tier 2 (Adaptive): Group related messages and compress clusters
    - Tier 3 (Structural): Preserve code blocks, decisions, tool results
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summarization_cache: Dict[str, str] = {}
        self._stats = {
            "total_summarizations": 0,
            "total_messages_compressed": 0,
            "total_tokens_saved": 0,
            "avg_compression_ratio": 1.0,
        }

    # ─── Main Entry Point ────────────────────────────────────

    def summarize_messages(
        self,
        messages: list,
        target_tokens: int = 2000,
        estimate_fn=None,
    ) -> SummaryResult:
        """
        Summarize a batch of old messages to fit within target_tokens.

        Args:
            messages: List of Message dataclass instances
            target_tokens: Target token budget for the summary
            estimate_fn: Function to estimate token count (str -> int)

        Returns:
            SummaryResult with compressed text and metadata
        """
        if not messages:
            return SummaryResult()

        estimate = estimate_fn or self._default_estimate

        # Calculate total tokens
        total_tokens = sum(estimate(m.content) + 10 for m in messages)

        if total_tokens <= target_tokens:
            # No compression needed
            return SummaryResult(
                summary_text=self._rebuild_text(messages),
                original_tokens=total_tokens,
                compressed_tokens=total_tokens,
                compression_ratio=1.0,
                messages_consumed=len(messages),
                method="none",
            )

        # Tier 1: Extractive summarization
        result = self._extractive_summarize(messages, target_tokens, estimate)

        # Tier 2: If still too long, do adaptive compression
        if result.compressed_tokens > target_tokens:
            result = self._adaptive_compress(result, target_tokens, estimate)

        with self._lock:
            self._stats["total_summarizations"] += 1
            self._stats["total_messages_compressed"] += result.messages_consumed
            self._stats["total_tokens_saved"] += (
                result.original_tokens - result.compressed_tokens
            )
            total = self._stats["total_summarizations"]
            self._stats["avg_compression_ratio"] = (
                (self._stats["avg_compression_ratio"] * (total - 1) + result.compression_ratio)
                / total
            )

        return result

    # ─── Tier 1: Extractive Summarization ────────────────────

    def _extractive_summarize(
        self,
        messages: list,
        target_tokens: int,
        estimate_fn,
    ) -> SummaryResult:
        """
        Extract key sentences from messages using importance scoring.

        Scoring factors:
        - Contains decision keywords (decidiu, escolheu, confirmou)
        - Contains code blocks
        - Contains tool results with success/failure
        - User request or question
        - Contains numbers, URLs, file paths
        - Novel content (not repeated)
        """
        scored_sentences: List[Tuple[float, str, str]] = []  # (score, sentence, role)
        all_topics = []
        all_decisions = []
        all_facts = []

        seen_content = set()

        for msg in messages:
            role = msg.role
            content = msg.content.strip()
            if not content:
                continue

            # Detect special structural blocks
            if role == "tool":
                # Keep tool results concise but present
                summary = self._compress_tool_result(content)
                scored_sentences.append((0.8, summary, "tool"))
                continue

            # Check for code blocks - preserve them
            code_blocks = re.findall(r'```[\s\S]*?```', content)
            for block in code_blocks:
                scored_sentences.append((0.9, block, "code"))
                # Extract topics from code
                all_topics.extend(self._extract_code_topics(block))

            # Split into sentences
            sentences = self._split_sentences(content)

            for sentence in sentences:
                sent = sentence.strip()
                if not sent or len(sent) < 5:
                    continue

                # Deduplicate
                sent_hash = sent.lower()[:120]
                if sent_hash in seen_content:
                    continue
                seen_content.add(sent_hash)

                score = self._score_sentence(sent, role)

                # Categorize
                if self._is_decision(sent):
                    score += 0.3
                    all_decisions.append(sent[:100])
                if self._is_fact(sent):
                    score += 0.2
                    all_facts.append(sent[:100])
                if self._is_topic_header(sent):
                    score += 0.15
                    all_topics.append(sent[:60])

                scored_sentences.append((score, sent, role))

        # Sort by score and select top sentences within budget
        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        selected = []
        used_tokens = 0
        for score, sent, role in scored_sentences:
            sent_tokens = estimate_fn(sent) + 10
            if used_tokens + sent_tokens > target_tokens:
                break
            selected.append((role, sent))
            used_tokens += sent_tokens

        # Reconstruct in chronological order
        # Build a lookup for selected sentences
        selected_set = {s[1][:80] for s in selected}
        ordered = []
        for msg in messages:
            if msg.role == "tool":
                summary = self._compress_tool_result(msg.content.strip())
                if any(s[1][:80] == summary[:80] for s in selected):
                    ordered.append(("tool", summary))
                continue
            sentences = self._split_sentences(msg.content)
            for sent in sentences:
                if sent.strip()[:80] in selected_set:
                    ordered.append((msg.role, sent.strip()))

        # Build summary text
        summary_parts = []
        if all_decisions:
            summary_parts.append("## Decisões tomadas:")
            for d in all_decisions[:5]:
                summary_parts.append(f"- {d}")
        if all_facts:
            summary_parts.append("\n## Fatos importantes:")
            for f in all_facts[:5]:
                summary_parts.append(f"- {f}")
        if all_topics:
            summary_parts.append("\n## Tópicos discutidos:")
            for t in list(dict.fromkeys(all_topics))[:8]:  # dedupe, keep order
                summary_parts.append(f"- {t}")
        if ordered:
            summary_parts.append("\n## Resumo da conversa:")
            for role, sent in ordered[:15]:
                prefix = "👤" if role == "user" else "🤖"
                summary_parts.append(f"{prefix} {sent[:200]}")

        summary_text = "\n".join(summary_parts)
        compressed_tokens = estimate_fn(summary_text)

        return SummaryResult(
            summary_text=summary_text,
            original_tokens=sum(estimate_fn(m.content) + 10 for m in messages),
            compressed_tokens=compressed_tokens,
            compression_ratio=max(0.01, compressed_tokens / max(1, sum(estimate_fn(m.content) + 10 for m in messages))),
            key_decisions=all_decisions[:5],
            key_facts=all_facts[:5],
            topics=list(dict.fromkeys(all_topics))[:10],
            messages_consumed=len(messages),
            method="extractive",
        )

    # ─── Tier 2: Adaptive Compression ────────────────────────

    def _adaptive_compress(
        self,
        result: SummaryResult,
        target_tokens: int,
        estimate_fn,
    ) -> SummaryResult:
        """Further compress an extractive summary that's still too long."""
        text = result.summary_text
        current_tokens = result.compressed_tokens

        if current_tokens <= target_tokens:
            return result

        # Strategy 1: Truncate verbose sections
        lines = text.split("\n")
        compressed_lines = []
        in_code_block = False

        for line in lines:
            if line.startswith("```"):
                in_code_block = not in_code_block
                compressed_lines.append(line)
                continue

            if in_code_block:
                compressed_lines.append(line)
                continue

            # Keep section headers
            if line.startswith("#"):
                compressed_lines.append(line)
                continue

            # Keep short lines (< 150 chars)
            if len(line) < 150:
                compressed_lines.append(line)
                continue

            # Truncate long lines
            compressed_lines.append(line[:120] + "...")

        # Strategy 2: Limit items per section
        compressed_text = "\n".join(compressed_lines)
        compressed_text = self._limit_list_items(compressed_text, max_items=3)

        compressed_tokens = estimate_fn(compressed_text)

        result.summary_text = compressed_text
        result.compressed_tokens = compressed_tokens
        result.compression_ratio = max(0.01, compressed_tokens / max(1, result.original_tokens))
        result.method = "adaptive"

        return result

    # ─── Helper: Sentence Splitting ──────────────────────────

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences, preserving code blocks."""
        # Remove code blocks first
        clean = re.sub(r'```[\s\S]*?```', '', text)
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Úa-zà-ú])', clean)
        # Also split on newlines for list items
        result = []
        for s in sentences:
            parts = s.split('\n')
            result.extend(parts)
        return [s.strip() for s in result if s.strip()]

    # ─── Helper: Sentence Scoring ────────────────────────────

    def _score_sentence(self, sentence: str, role: str) -> float:
        """Score a sentence by importance for summarization."""
        score = 0.0
        lower = sentence.lower()

        # User questions are important
        if role == "user":
            score += 0.3
            if any(lower.startswith(q) for q in [
                'como', 'qual', 'quais', 'o que', 'onde', 'por que',
                'explique', 'descreva', 'crie', 'faça', 'implemente',
            ]):
                score += 0.2

        # Decision keywords
        if any(w in lower for w in [
            'decidiu', 'escolheu', 'confirmou', 'aprovou', 'definiu',
            'decidido', 'escolhido', 'confirmado', 'aprovado',
        ]):
            score += 0.4

        # Contains code
        if '```' in sentence or 'def ' in sentence or 'class ' in sentence:
            score += 0.3

        # Contains numbers/data
        if re.search(r'\d+[.,]?\d*', sentence):
            score += 0.1

        # Contains URLs
        if re.search(r'https?://', sentence):
            score += 0.2

        # Contains file paths
        if re.search(r'[/\\]\w+[/\\]', sentence) or '.' in sentence.split()[-1:]:
            score += 0.15

        # Contains error/warning
        if any(w in lower for w in ['erro', 'error', 'bug', 'falha', 'aviso', 'atenção']):
            score += 0.2

        # Contains success
        if any(w in lower for w in ['sucesso', 'concluído', 'pronto', 'ok']):
            score += 0.1

        # Penalty for very short or trivial content
        if len(sentence) < 10:
            score -= 0.3

        # Penalty for stop-word-heavy sentences
        words = lower.split()
        if words:
            stop_count = sum(1 for w in words if w in _PT_STOP_WORDS)
            if stop_count / len(words) > 0.6:
                score -= 0.2

        return max(0.0, score)

    # ─── Helper: Content Classification ──────────────────────

    def _is_decision(self, text: str) -> bool:
        lower = text.lower()
        return any(w in lower for w in [
            'decidiu', 'escolheu', 'confirmou', 'vou usar', 'vou implementar',
            'decidido', 'escolhido', 'vamos com', 'prefiro', 'melhor opção',
        ])

    def _is_fact(self, text: str) -> bool:
        lower = text.lower()
        return any(w in lower for w in [
            'é um', 'é uma', 'são', 'tem', 'possui', 'contém',
            'requer', 'necessita', 'usa', 'utiliza', 'funciona',
            'custa', 'pesa', 'mede', 'tem tamanho',
        ])

    def _is_topic_header(self, text: str) -> bool:
        return text.startswith('#') or text.startswith('##') or text.isupper()

    def _extract_code_topics(self, block: str) -> List[str]:
        topics = []
        # Extract function/class names
        for match in re.finditer(r'(?:def|class)\s+(\w+)', block):
            topics.append(f"código: {match.group(1)}()")
        # Extract imports
        for match in re.finditer(r'import\s+(\w+)', block):
            topics.append(f"usou: {match.group(1)}")
        return topics

    # ─── Helper: Tool Result Compression ─────────────────────

    def _compress_tool_result(self, content: str) -> str:
        """Compress a tool result to essential information."""
        # Try to parse as JSON
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                if data.get("success"):
                    # Keep key output fields
                    parts = ["✅ Sucesso"]
                    for key in ["output", "message", "result", "content", "dest", "filepath"]:
                        if key in data and data[key]:
                            val = str(data[key])[:100]
                            parts.append(f"  {key}: {val}")
                    return " | ".join(parts)
                else:
                    error = data.get("error", "Erro desconhecido")[:100]
                    return f"❌ Erro: {error}"
        except (json.JSONDecodeError, TypeError):
            logger.warning("except (json.JSONDecodeError, TypeError) suppressed", exc_info=True)

        # Plain text: truncate
        if len(content) > 200:
            return content[:150] + f"... [{len(content)} chars]"
        return content

    # ─── Helper: List Item Limiting ──────────────────────────

    def _limit_list_items(self, text: str, max_items: int = 3) -> str:
        """Limit bullet list items per section."""
        lines = text.split("\n")
        result = []
        current_list_count = 0
        in_list = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("- ") or stripped.startswith("• "):
                if not in_list:
                    in_list = True
                    current_list_count = 0
                current_list_count += 1
                if current_list_count <= max_items:
                    result.append(line)
                elif current_list_count == max_items + 1:
                    result.append(f"  ... (mais {current_list_count - max_items} itens omitidos)")
            else:
                in_list = False
                current_list_count = 0
                result.append(line)

        return "\n".join(result)

    # ─── Helper: Text Rebuild ────────────────────────────────

    def _rebuild_text(self, messages: list) -> str:
        """Rebuild a text summary from messages."""
        parts = []
        for msg in messages:
            if msg.role == "tool":
                parts.append(f"[Tool {msg.tool_name}]: {msg.content[:200]}")
            elif msg.role == "user":
                parts.append(f"👤 {msg.content[:300]}")
            elif msg.role == "assistant":
                parts.append(f"🤖 {msg.content[:300]}")
        return "\n".join(parts)

    # ─── Default Token Estimator ─────────────────────────────

    @staticmethod
    def _default_estimate(text: str) -> int:
        """Estimate token count (~4 chars per token for Portuguese)."""
        return max(1, len(text) // 4)

    # ─── Stats ───────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)


# ─── Singleton ───────────────────────────────────────────────

context_summarizer = ContextSummarizer()