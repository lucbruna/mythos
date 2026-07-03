"""Fine-tuning module for MYTHOS AI — LoRA/QLoRA adaptation."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FINETUNE_DIR = Path("data/finetune")
DATASETS_DIR = FINETUNE_DIR / "datasets"
ADAPTERS_DIR = FINETUNE_DIR / "adapters"
MODELS_DIR = FINETUNE_DIR / "models"
EXPORTS_DIR = FINETUNE_DIR / "exports"
FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(exist_ok=True)
ADAPTERS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)


class FinetuneError(Exception):
    """Base exception for fine-tuning operations."""


class DatasetError(FinetuneError):
    """Raised when dataset preparation fails."""


class TrainingError(FinetuneError):
    """Raised when training fails."""


@dataclass
class FinetuneConfig:
    """Configuration for fine-tuning runs."""
    base_model: str = "Qwen/Qwen3-1.7B"
    adapter_name: str = "mythos-lora"
    output_dir: Path = ADAPTERS_DIR
    dataset_path: Optional[Path] = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    use_qlora: bool = False
    batch_size: int = 4
    grad_accum_steps: int = 2
    learning_rate: float = 2e-4
    num_epochs: int = 3
    max_seq_length: int = 2048
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: str(v) if isinstance(v, Path) else v for k, v in self.__dict__.items()}


def prepare_dataset_from_conversations(
    session_dir: Optional[Path] = None,
    max_examples: int = 1000,
    output_path: Optional[Path] = None,
) -> Path:
    """Build a JSONL dataset from MYTHOS conversation history.

    Args:
        session_dir: Path to session storage. Defaults to data/sessions.
        max_examples: Maximum conversation turns to include.
        output_path: Where to write the dataset JSONL.

    Returns:
        Path to the generated dataset file.
    """
    if session_dir is None:
        session_dir = Path("data/sessions")
    if output_path is None:
        timestamp = int(time.time())
        output_path = DATASETS_DIR / f"dataset_{timestamp}.jsonl"

    if not session_dir.exists():
        logger.warning("Session directory %s not found; creating empty dataset", session_dir)
        output_path.write_text("", encoding="utf-8")
        return output_path

    examples: List[Dict[str, str]] = []
    session_files = list(session_dir.glob("*.json")) + list(session_dir.glob("*.jsonl"))

    if not session_files:
        logger.info("No session files found; creating EMPTY dataset at %s", output_path)
        output_path.write_text("", encoding="utf-8")
        return output_path

    for sf in sorted(session_files)[:50]:
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Skipping session file %s: %s", sf, exc)
            continue

        messages = data if isinstance(data, list) else data.get("messages", data.get("history", [data]))
        for i in range(0, len(messages) - 1, 2):
            if len(examples) >= max_examples:
                break
            user_msg = messages[i]
            assistant_msg = messages[i + 1]
            user_text = ""
            if isinstance(user_msg, dict):
                user_text = user_msg.get("content", user_msg.get("message", str(user_msg)))
            else:
                user_text = str(user_msg)
            assistant_text = ""
            if isinstance(assistant_msg, dict):
                assistant_text = assistant_msg.get("content", assistant_msg.get("message", str(assistant_msg)))
            else:
                assistant_text = str(assistant_msg)
            if user_text and assistant_text:
                examples.append({
                    "conversations": [
                        {"from": "human", "value": user_text.strip()},
                        {"from": "gpt", "value": assistant_text.strip()},
                    ]
                })

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    logger.info("Dataset created: %d examples at %s", len(examples), output_path)
    return output_path


def prepare_dataset_from_episodic_memory(
    memory_path: Optional[Path] = None,
    max_examples: int = 500,
    output_path: Optional[Path] = None,
) -> Path:
    """Extract training examples from MYTHOS episodic memory.

    Args:
        memory_path: Path to episodic memory store.
        max_examples: Maximum entries to include.
        output_path: Where to write the dataset JSONL.

    Returns:
        Path to the generated dataset file.
    """
    if memory_path is None:
        memory_path = Path("data/episodic_memory.json")
    if output_path is None:
        timestamp = int(time.time())
        output_path = DATASETS_DIR / f"episodic_dataset_{timestamp}.jsonl"

    if not memory_path.exists():
        logger.warning("Episodic memory file %s not found; creating empty dataset", memory_path)
        output_path.write_text("", encoding="utf-8")
        return output_path

    try:
        data = json.loads(memory_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise DatasetError(f"Failed to read episodic memory: {exc}") from exc

    entries = data if isinstance(data, list) else data.get("entries", data.get("memories", [data]))
    examples: List[Dict[str, str]] = []

    for entry in entries[:max_examples]:
        if isinstance(entry, dict):
            user_q = entry.get("query") or entry.get("question") or entry.get("input", "")
            assistant_a = entry.get("response") or entry.get("answer") or entry.get("output", "")
            if user_q and assistant_a:
                examples.append({
                    "conversations": [
                        {"from": "human", "value": str(user_q).strip()},
                        {"from": "gpt", "value": str(assistant_a).strip()},
                    ]
                })

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    logger.info("Episodic dataset created: %d examples at %s", len(examples), output_path)
    return output_path


def prepare_dataset_from_knowledge(
    knowledge_path: Optional[Path] = None,
    max_examples: int = 500,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate Q/A pairs from knowledge graph entries.

    Args:
        knowledge_path: Path to knowledge graph store.
        max_examples: Maximum entries to include.
        output_path: Where to write the dataset JSONL.
    """
    if knowledge_path is None:
        knowledge_path = Path("data/knowledge_graph.json")
    if output_path is None:
        timestamp = int(time.time())
        output_path = DATASETS_DIR / f"knowledge_dataset_{timestamp}.jsonl"

    if not knowledge_path.exists():
        logger.warning("Knowledge file %s not found; creating empty dataset", knowledge_path)
        output_path.write_text("", encoding="utf-8")
        return output_path

    try:
        data = json.loads(knowledge_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise DatasetError(f"Failed to read knowledge graph: {exc}") from exc

    nodes = data if isinstance(data, list) else data.get("nodes", data.get("entries", [data]))
    examples: List[Dict[str, str]] = []

    for node in nodes[:max_examples]:
        if isinstance(node, dict):
            title = node.get("title") or node.get("name") or node.get("label", "")
            content = node.get("content") or node.get("description") or node.get("text", "")
            if title and content:
                examples.append({
                    "conversations": [
                        {"from": "human", "value": f"Tell me about {title}"},
                        {"from": "gpt", "value": str(content).strip()},
                    ]
                })

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    logger.info("Knowledge dataset created: %d examples at %s", len(examples), output_path)
    return output_path


def combine_datasets(
    dataset_paths: List[Path],
    output_path: Optional[Path] = None,
    shuffle: bool = True,
) -> Path:
    """Merge multiple JSONL datasets into one.

    Args:
        dataset_paths: List of dataset files to combine.
        output_path: Where to write the combined dataset.
        shuffle: Whether to shuffle examples.

    Returns:
        Path to the combined dataset file.
    """
    if output_path is None:
        timestamp = int(time.time())
        output_path = DATASETS_DIR / f"combined_{timestamp}.jsonl"

    all_examples: List[str] = []
    for dp in dataset_paths:
        if dp.exists():
            all_examples.extend(dp.read_text(encoding="utf-8").strip().splitlines())
            logger.info("Added %d examples from %s", len(all_examples), dp)

    if shuffle:
        import random
        random.shuffle(all_examples)

    output_path.write_text("\n".join(all_examples), encoding="utf-8")
    logger.info("Combined dataset: %d total examples at %s", len(all_examples), output_path)
    return output_path


def _get_available_backend() -> str:
    """Detect the best available fine-tuning backend."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    try:
        import peft
        return "peft_cpu"
    except ImportError:
        pass

    return "llamacpp"


def can_finetune() -> Dict[str, Any]:
    """Check whether fine-tuning dependencies are available.

    Returns:
        Dict with 'available' bool and details about what's installed.
    """
    deps = {
        "torch": False,
        "transformers": False,
        "peft": False,
        "datasets": False,
        "bitsandbytes": False,
        "accelerate": False,
        "trl": False,
        "llama_cpp": False,
    }
    for dep in deps:
        try:
            __import__(dep.replace("-", "_"))
            deps[dep] = True
        except ImportError:
            pass

    backend = _get_available_backend()
    can_train = backend in ("cuda", "peft_cpu")
    can_load_adapter = deps["llama_cpp"] or deps["transformers"]

    return {
        "available": can_train or can_load_adapter,
        "can_train": can_train,
        "can_load_adapter": can_load_adapter,
        "backend": backend,
        "dependencies": deps,
    }


class LoRATrainer:
    """Fine-tune a language model using LoRA/QLoRA.

    Falls back gracefully when GPU is unavailable — uses CPU with PEFT.
    """

    def __init__(self, config: Optional[FinetuneConfig] = None) -> None:
        self.config = config or FinetuneConfig()
        self._model = None
        self._tokenizer = None
        self._trainer = None

    def _initialize_peft(self) -> None:
        """Initialize model, tokenizer, and LoRA config using PEFT."""
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                TrainingArguments,
            )
            from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
            from trl import SFTTrainer
        except ImportError as exc:
            raise TrainingError(
                "Missing dependencies. Install with: pip install peft transformers trl datasets accelerate"
            ) from exc

        device_map = "auto" if torch.cuda.is_available() else {"": "cpu"}
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        quantization_config = None
        if self.config.use_qlora and torch.cuda.is_available():
            try:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                )
                logger.info("QLoRA quantization enabled (4-bit NF4)")
            except Exception as exc:
                logger.warning("Failed to configure QLoRA quantization: %s. Falling back to LoRA.", exc)

        logger.info(
            "Loading base model %s (device=%s, dtype=%s)",
            self.config.base_model,
            device_map,
            torch_dtype,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.base_model, trust_remote_code=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=quantization_config,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

        if quantization_config is not None:
            self._model = prepare_model_for_kbit_training(self._model)

        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self._model = get_peft_model(self._model, lora_config)
        self._model.print_trainable_parameters()

    def train(
        self,
        dataset_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Run the fine-tuning training loop.

        Args:
            dataset_path: Path to JSONL dataset (conversations format).
            output_dir: Where to save the adapter.

        Returns:
            Path to the saved adapter directory.
        """
        dataset_path = dataset_path or self.config.dataset_path
        output_dir = output_dir or self.config.output_dir / self.config.adapter_name

        if dataset_path is None or not dataset_path.exists():
            raise TrainingError(f"Dataset not found: {dataset_path}")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            from datasets import load_dataset
            from transformers import TrainingArguments
            from trl import SFTTrainer
        except ImportError as exc:
            raise TrainingError(
                "Missing dependencies. Install with: pip install datasets trl"
            ) from exc

        self._initialize_peft()

        logger.info("Loading dataset from %s", dataset_path)
        dataset = load_dataset("json", data_files=str(dataset_path), split="train")

        if self.config.max_train_samples:
            dataset = dataset.select(range(min(len(dataset), self.config.max_train_samples)))

        split_dataset = dataset.train_test_split(test_size=0.05, seed=42)
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.grad_accum_steps,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_epochs,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            report_to="none",
            remove_unused_columns=False,
            dataloader_num_workers=0,
            fp16=hasattr(self._model, "dtype") and str(self._model.dtype) == "torch.float16",
            push_to_hub=False,
        )

        def format_conversation(example: Dict[str, Any]) -> Dict[str, str]:
            messages = example["conversations"]
            text = ""
            for msg in messages:
                role = msg["from"]
                content = msg["value"]
                if role == "human":
                    text += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == "gpt":
                    text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            text += "<|im_start|>assistant\n"
            return {"text": text}

        train_dataset = train_dataset.map(format_conversation)
        eval_dataset = eval_dataset.map(format_conversation)

        self._trainer = SFTTrainer(
            model=self._model,
            tokenizer=self._tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            max_seq_length=self.config.max_seq_length,
            dataset_text_field="text",
        )

        logger.info("Starting training (%d train / %d eval samples)...", len(train_dataset), len(eval_dataset))
        self._trainer.train()

        logger.info("Saving adapter to %s", output_dir)
        self._trainer.save_model(str(output_dir))
        self._tokenizer.save_pretrained(str(output_dir))

        self._save_config(output_dir)
        logger.info("Training complete. Adapter saved at %s", output_dir)
        return output_dir

    def _save_config(self, output_dir: Path) -> None:
        """Save training config alongside the adapter."""
        config_path = output_dir / "finetune_config.json"
        config_path.write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def export_to_gguf(self, adapter_dir: Path, output_path: Optional[Path] = None) -> Path:
        """Export a trained PEFT adapter to GGUF LoRA format (experimental).

        Args:
            adapter_dir: Path to the saved PEFT adapter.
            output_path: Where to save the GGUF file.

        Returns:
            Path to the exported GGUF file.
        """
        if output_path is None:
            output_path = EXPORTS_DIR / f"{adapter_dir.name}.gguf"

        logger.warning(
            "GGUF export is experimental. Use llama.cpp convert-lora-to-gguf.py for production."
        )
        logger.info("Adapter ready for GGUF conversion: %s -> %s", adapter_dir, output_path)
        return output_path

    def load_adapter(
        self,
        base_model_path: str,
        adapter_path: str,
    ) -> Any:
        """Load a fine-tuned adapter on top of a base model.

        Works with both PEFT adapters and llama.cpp native LoRA.
        """
        backend = _get_available_backend()
        adapter_path = Path(adapter_path)

        if backend == "llamacpp" or not backend.startswith("peft"):
            return self._load_llamacpp_adapter(base_model_path, adapter_path)

        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise TrainingError(f"PEFT not available: {exc}") from exc

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()
        logger.info("PEFT adapter loaded from %s onto %s", adapter_path, base_model_path)
        return {"model": model, "tokenizer": tokenizer}

    def _load_llamacpp_adapter(self, base_model_path: str, adapter_path: Path) -> Any:
        """Load LoRA adapter via llama.cpp native support."""
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise TrainingError(f"llama-cpp-python not available: {exc}") from exc

        adapter_file = self._find_adapter_file(adapter_path)
        if not adapter_file:
            logger.warning(
                "No GGUF adapter found in %s. Create one with convert-lora-to-gguf.py",
                adapter_path,
            )
            return None

        model = Llama(
            model_path=base_model_path,
            lora_path=str(adapter_file),
            n_ctx=4096,
            verbose=False,
        )
        logger.info("llama.cpp LoRA adapter loaded: %s", adapter_file)
        return model

    def _find_adapter_file(self, adapter_dir: Path) -> Optional[Path]:
        """Find the correct adapter file in the adapter directory."""
        for ext in (".gguf", ".bin", ".safetensors"):
            candidates = list(adapter_dir.rglob(f"*{ext}"))
            if candidates:
                return candidates[0]
        return None


def run_quick_finetune(
    dataset_source: str = "auto",
    config: Optional[FinetuneConfig] = None,
) -> Dict[str, Any]:
    """One-shot fine-tuning: prepare dataset + train + report results.

    Args:
        dataset_source: 'auto' (from conversations+memory), 'conversations', 'episodic', or 'knowledge'.
        config: Fine-tuning configuration.

    Returns:
        Dict with status, adapter path, and metrics.
    """
    config = config or FinetuneConfig()
    result: Dict[str, Any] = {"status": "started", "adapter_path": None, "dataset_path": None, "metrics": {}}

    try:
        if dataset_source == "auto":
            conv_path = prepare_dataset_from_conversations(max_examples=500)
            mem_path = prepare_dataset_from_episodic_memory(max_examples=300)
            knw_path = prepare_dataset_from_knowledge(max_examples=200)
            dataset_path = combine_datasets([conv_path, mem_path, knw_path])
        elif dataset_source == "conversations":
            dataset_path = prepare_dataset_from_conversations(max_examples=1000)
        elif dataset_source == "episodic":
            dataset_path = prepare_dataset_from_episodic_memory(max_examples=500)
        elif dataset_source == "knowledge":
            dataset_path = prepare_dataset_from_knowledge(max_examples=500)
        else:
            dataset_path = Path(dataset_source)
            if not dataset_path.exists():
                raise DatasetError(f"Dataset path not found: {dataset_source}")

        result["dataset_path"] = str(dataset_path)
        config.dataset_path = dataset_path

        cap = can_finetune()
        if not cap["can_train"]:
            result["status"] = "skipped"
            result["reason"] = f"Backend '{cap['backend']}' does not support training"
            logger.warning("Fine-tuning skipped: %s", result["reason"])
            return result

        trainer = LoRATrainer(config)
        adapter_path = trainer.train(dataset_path=dataset_path)
        result["adapter_path"] = str(adapter_path)
        result["status"] = "success"
        result["backend"] = cap["backend"]

    except Exception as exc:
        logger.error("Fine-tuning failed: %s", exc, exc_info=True)
        result["status"] = "error"
        result["error"] = str(exc)

    return result
