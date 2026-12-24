"""JOJO Mini training pipeline.

Supports:
- Ordinary text pretraining.
- Structured conversational training.
- Assistant-only loss masking.
- Separate validation datasets.
- Compatible model-weight initialization from checkpoints.
- External tokenizer loading for fresh model training.
- Safe experimental training without automatic production publishing.

Production publishing requires the explicit --publish flag.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import yaml

from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm


# ============================================================
# PROJECT PATHS
# ============================================================

AI_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = AI_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# JOJO IMPORTS
# ============================================================

from ai.architecture.model import JojoConfig, JojoLMHeadModel
from ai.tokenizer.jojo_tokenizer import JojoTokenizer

from ai.training.sequence_dataset import (
    ARTICLE_HEADING,
    ConversationDataset,
    PackedTextDataset,
    reconstruct_wikitext_articles,
)


SUPPORTED_EXTENSIONS = {".txt", ".md", ".jsonl"}


# ============================================================
# DATA CLEANING
# ============================================================

def clean_text(text: str) -> str:
    """Normalize whitespace without changing the language."""
    return " ".join(text.strip().split())


def normalize_conversation(
    messages: Any,
) -> list[dict[str, str]]:
    """Validate and normalize structured conversation messages."""

    if not isinstance(messages, list):
        return []

    normalized = []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if not isinstance(role, str):
            continue

        if not isinstance(content, str):
            continue

        role = role.strip().lower()
        content = content.strip()

        if not role or not content:
            continue

        normalized.append({
            "role": role,
            "content": content,
        })

    return normalized


def serialize_conversation(
    conversation: list[dict[str, str]],
) -> str:
    """Create role-labelled text for tokenizer training."""

    parts = []

    for message in conversation:
        role = message["role"].capitalize()
        content = clean_text(message["content"])

        if content:
            parts.append(f"{role}: {content}")

    return "\n".join(parts)


# ============================================================
# DATA LOADING
# ============================================================

def load_training_data(
    data_path: str | Path,
) -> tuple[list[str], list[list[dict[str, str]]]]:
    """Load ordinary documents and structured conversations."""

    path = Path(data_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset path does not exist: {path}"
        )

    files = (
        [path]
        if path.is_file()
        else sorted(
            file
            for file in path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    documents: list[str] = []
    conversations: list[list[dict[str, str]]] = []

    for file_path in files:
        suffix = file_path.suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            continue

        print(f"Reading: {file_path.name}")

        if suffix == ".txt":
            with file_path.open(
                "r",
                encoding="utf-8-sig",
            ) as file:
                is_wikitext = any(
                    ARTICLE_HEADING.match(line.strip())
                    for line in file
                )

            if is_wikitext:
                articles = reconstruct_wikitext_articles(
                    file_path
                )

                print(
                    f"Reconstructed WikiText articles: "
                    f"{len(articles):,}"
                )

                documents.extend(articles)
                continue

        with file_path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            if suffix == ".jsonl":
                for line_number, line in enumerate(
                    file,
                    start=1,
                ):
                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)

                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSONL in {file_path}, "
                            f"line {line_number}."
                        ) from exc

                    if not isinstance(record, dict):
                        continue

                    messages = normalize_conversation(
                        record.get("messages")
                    )

                    if messages:
                        conversations.append(messages)
                        continue

                    text = record.get("text")

                    if isinstance(text, str) and text.strip():
                        documents.append(text.strip())

            else:
                for line in file:
                    cleaned = clean_text(line)

                    if cleaned:
                        documents.append(cleaned)

    # Deduplicate ordinary documents.
    unique_documents = []
    seen_documents = set()

    for document in documents:
        key = document.casefold()

        if key not in seen_documents:
            seen_documents.add(key)
            unique_documents.append(document)

    # Deduplicate conversations.
    unique_conversations = []
    seen_conversations = set()

    for conversation in conversations:
        key = json.dumps(
            conversation,
            ensure_ascii=False,
            sort_keys=True,
        )

        if key not in seen_conversations:
            seen_conversations.add(key)
            unique_conversations.append(conversation)

    if len(unique_documents) + len(unique_conversations) < 2:
        raise ValueError(
            "At least two unique documents or conversations "
            "are required."
        )

    return unique_documents, unique_conversations


def split_records(
    documents: list[str],
    conversations: list[list[dict[str, str]]],
    validation_ratio: float = 0.1,
    seed: int = 42,
):
    """Split documents and conversations without mixing records."""

    if not 0 < validation_ratio < 1:
        raise ValueError(
            "validation_ratio must be between 0 and 1."
        )

    records = (
        [("text", item) for item in documents]
        + [("conversation", item) for item in conversations]
    )

    if len(records) < 2:
        raise ValueError(
            "At least two records are required for splitting."
        )

    random.Random(seed).shuffle(records)

    validation_size = max(
        1,
        int(len(records) * validation_ratio),
    )

    if validation_size >= len(records):
        validation_size = len(records) - 1

    validation_records = records[:validation_size]
    training_records = records[validation_size:]

    return training_records, validation_records


def separate_records(records):
    """Separate tagged records into documents and conversations."""

    documents = []
    conversations = []

    for record_type, content in records:
        if record_type == "text":
            documents.append(content)

        elif record_type == "conversation":
            conversations.append(content)

    return documents, conversations


def load_dataset_pair(data_path: str | Path):
    """Load a dataset and return tagged records."""

    documents, conversations = load_training_data(data_path)

    return (
        [("text", item) for item in documents]
        + [("conversation", item) for item in conversations]
    )


# ============================================================
# DATASET CONSTRUCTION
# ============================================================

def build_dataset(
    documents: list[str],
    conversations: list[list[dict[str, str]]],
    tokenizer: JojoTokenizer,
    max_length: int,
):
    """Build text, conversation, or combined datasets."""

    datasets = []

    if documents:
        datasets.append(
            PackedTextDataset(
                documents,
                tokenizer,
                max_length=max_length,
            )
        )

    if conversations:
        datasets.append(
            ConversationDataset(
                conversations,
                tokenizer,
                max_length=max_length,
            )
        )

    if not datasets:
        raise ValueError(
            "No usable training examples were found."
        )

    if len(datasets) == 1:
        dataset = datasets[0]

    else:
        dataset = ConcatDataset(datasets)

        dataset.total_tokens = sum(
            item.total_tokens for item in datasets
        )

        dataset.total_target_tokens = sum(
            getattr(item, "total_target_tokens", 0)
            for item in datasets
        )

        dataset.total_sequences = sum(
            len(item) for item in datasets
        )

    return dataset


def get_tokenizer_training_texts(
    documents: list[str],
    conversations: list[list[dict[str, str]]],
) -> list[str]:
    """Prepare tokenizer training text from both data types."""

    texts = list(documents)

    for conversation in conversations:
        serialized = serialize_conversation(conversation)

        if serialized:
            texts.append(serialized)

    if not texts:
        raise ValueError(
            "No text is available for tokenizer training."
        )

    return texts


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
):
    """Create a cosine learning-rate schedule."""

    if num_training_steps < 1:
        raise ValueError(
            "num_training_steps must be positive."
        )

    if not 0 <= num_warmup_steps < num_training_steps:
        raise ValueError(
            "Warmup steps must be non-negative "
            "and smaller than total training steps."
        )

    def lr_lambda(current_step: int):

        if current_step < num_warmup_steps:
            return current_step / max(
                1,
                num_warmup_steps,
            )

        progress = (
            current_step - num_warmup_steps
        ) / max(
            1,
            num_training_steps - num_warmup_steps,
        )

        progress = min(
            1.0,
            max(0.0, progress),
        )

        return max(
            0.0,
            0.5 * (
                1.0 + math.cos(math.pi * progress)
            ),
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model: JojoLMHeadModel,
    loader: DataLoader,
    device: torch.device,
):
    """Evaluate the model without updating its weights."""

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_batches = 0

    try:
        with torch.inference_mode():

            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                loss = outputs["loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite validation loss detected."
                    )

                total_loss += loss.item()
                total_batches += 1

    finally:
        model.train(was_training)

    if total_batches == 0:
        raise RuntimeError(
            "Validation loader produced no batches."
        )

    average_loss = total_loss / total_batches

    perplexity = math.exp(
        min(average_loss, 20)
    )

    return average_loss, perplexity


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(
    path: Path,
    step: int,
    model: JojoLMHeadModel,
    optimizer,
    scheduler,
    model_config: JojoConfig,
    metrics: dict,
    tokenizer_dir: Path,
):
    """Save a complete training checkpoint."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": model_config.__dict__.copy(),
        "metrics": metrics,
        "tokenizer_dir": str(tokenizer_dir.resolve()),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def publish_latest(
    checkpoint_path: Path,
    tokenizer_dir: Path,
):
    """Publish an evaluated checkpoint and its matching tokenizer.

    This function is called only when --publish is explicitly supplied.
    Existing production files are backed up before replacement.
    """

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not (tokenizer_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_dir}"
        )

    latest_dir = AI_DIR / "experiments" / "latest"

    latest_checkpoint_dir = latest_dir / "checkpoints"
    latest_tokenizer_dir = latest_dir / "tokenizer"

    latest_checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    production_checkpoint = (
        latest_checkpoint_dir / "latest.pt"
    )

    backup_checkpoint = (
        latest_checkpoint_dir / "latest.pt.previous"
    )

    backup_tokenizer_dir = (
        latest_dir / "tokenizer.previous"
    )

    if production_checkpoint.is_file():
        shutil.copy2(
            production_checkpoint,
            backup_checkpoint,
        )

    if latest_tokenizer_dir.is_dir():
        if backup_tokenizer_dir.exists():
            shutil.rmtree(backup_tokenizer_dir)

        shutil.copytree(
            latest_tokenizer_dir,
            backup_tokenizer_dir,
        )

    temporary_tokenizer_dir = (
        latest_dir / "tokenizer.pending"
    )

    if temporary_tokenizer_dir.exists():
        shutil.rmtree(temporary_tokenizer_dir)

    shutil.copytree(
        tokenizer_dir,
        temporary_tokenizer_dir,
    )

    temporary_checkpoint = (
        latest_checkpoint_dir / "latest.pending.pt"
    )

    shutil.copy2(
        checkpoint_path,
        temporary_checkpoint,
    )

    temporary_checkpoint.replace(
        production_checkpoint
    )

    if latest_tokenizer_dir.exists():
        shutil.rmtree(latest_tokenizer_dir)

    temporary_tokenizer_dir.replace(
        latest_tokenizer_dir
    )

    print(
        "\nProduction checkpoint published:"
        f"\n{production_checkpoint}"
    )

    print(
        f"Production tokenizer published:\n{latest_tokenizer_dir}"
    )

    if backup_checkpoint.exists():
        print(
            f"Previous checkpoint backup:\n{backup_checkpoint}"
        )

    if backup_tokenizer_dir.exists():
        print(
            f"Previous tokenizer backup:\n{backup_tokenizer_dir}"
        )


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train(
    config_path: Optional[str] = None,
    steps: Optional[int] = None,
    resume: Optional[str] = None,
    data_path: Optional[str] = None,
    validation_data_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    publish: bool = False,
):
    """Train JOJO using real text or structured conversations."""

    if resume and tokenizer_path:
        raise ValueError(
            "Use either --resume or --tokenizer, not both. "
            "A resumed checkpoint already contains its tokenizer."
        )

    seed = 42

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("JOJO AI TRAINING")
    print("=" * 60)
    print(f"Device: {device}")

    if publish:
        print(
            "\nWARNING: Production publishing is enabled."
        )
    else:
        print(
            "\nSafe experiment mode: production files will not be changed."
        )

    default_config = {
        "model": {
            "vocab_size": 8000,
            "n_positions": 128,
            "n_embd": 128,
            "n_layer": 3,
            "n_head": 4,
            "n_inner": 512,
        },
        "training": {
            "batch_size": 4,
            "learning_rate": 3e-4,
            "weight_decay": 0.1,
            "max_steps": 100,
            "warmup_steps": 10,
            "grad_clip": 1.0,
            "eval_every": 20,
            "save_every": 50,
            "max_length": 128,
        },
        "data": {
            "path": None,
            "validation_path": None,
            "validation_ratio": 0.1,
        },
    }

    cfg = default_config

    if config_path:
        config_file = Path(config_path)

        if not config_file.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {config_file}"
            )

        with config_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            loaded_config = yaml.safe_load(file) or {}

        if not isinstance(loaded_config, dict):
            raise ValueError(
                "Configuration file must contain a YAML mapping."
            )

        for section, values in loaded_config.items():

            if (
                section in cfg
                and isinstance(values, dict)
                and isinstance(cfg[section], dict)
            ):
                cfg[section].update(values)

            else:
                cfg[section] = values

    train_cfg = cfg["training"]
    data_cfg = cfg.get("data", {})

    total_steps = (
        steps
        if steps is not None
        else train_cfg.get("max_steps", 100)
    )

    if (
        not isinstance(total_steps, int)
        or isinstance(total_steps, bool)
        or total_steps <= 0
    ):
        raise ValueError(
            "Training steps must be a positive integer."
        )

    batch_size = int(train_cfg["batch_size"])
    max_length = int(train_cfg["max_length"])

    if batch_size < 1 or max_length < 2:
        raise ValueError(
            "Invalid batch size or maximum sequence length."
        )

    dataset_location = (
        data_path
        or data_cfg.get("path")
    )

    validation_location = (
        validation_data_path
        or data_cfg.get("validation_path")
    )

    if not dataset_location:
        raise ValueError(
            "No training dataset was provided. "
            "Use --data PATH or configure data.path in YAML."
        )

    if (
        validation_location
        and Path(dataset_location).expanduser().resolve()
        == Path(validation_location).expanduser().resolve()
    ):
        raise ValueError(
            "Training and validation paths must be different."
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    training_records = load_dataset_pair(
        dataset_location
    )

    if validation_location:

        print("\nLoading official validation dataset...")

        validation_records = load_dataset_pair(
            validation_location
        )

        split_method = "separate official validation dataset"

    else:

        training_records, validation_records = split_records(
            [item for kind, item in training_records if kind == "text"],
            [item for kind, item in training_records if kind == "conversation"],
            validation_ratio=float(
                data_cfg.get("validation_ratio", 0.1)
            ),
            seed=seed,
        )

        split_method = "random record-level split"

    training_documents, training_conversations = separate_records(
        training_records
    )

    validation_documents, validation_conversations = separate_records(
        validation_records
    )

    print("\nDataset summary:")
    print(f"Training documents: {len(training_documents):,}")
    print(f"Training conversations: {len(training_conversations):,}")
    print(f"Validation documents: {len(validation_documents):,}")
    print(f"Validation conversations: {len(validation_conversations):,}")
    print(f"Validation method: {split_method}")

    if not training_documents and not training_conversations:
        raise ValueError(
            "The training split contains no usable records."
        )

    if not validation_documents and not validation_conversations:
        raise ValueError(
            "The validation split contains no usable records."
        )

    # --------------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------------

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        AI_DIR
        / "experiments"
        / "runs"
        / f"jojo_mini_{run_id}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    checkpoint_dir = output_dir / "checkpoints"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer_dir = output_dir / "tokenizer"

    resume_checkpoint = None

    # --------------------------------------------------------
    # TOKENIZER AND MODEL CONFIGURATION
    # --------------------------------------------------------

    if resume:

        resume_path = Path(resume).expanduser().resolve()

        if not resume_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {resume_path}"
            )

        print(
            f"\nLoading model weights from checkpoint: {resume_path}"
        )

        resume_checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )

        saved_config = resume_checkpoint.get("config")

        if not isinstance(saved_config, dict):
            raise ValueError(
                "Checkpoint has no valid model configuration."
            )

        model_config = JojoConfig(**saved_config)

        saved_tokenizer_dir = resume_checkpoint.get(
            "tokenizer_dir"
        )

        if not saved_tokenizer_dir:
            raise ValueError(
                "Checkpoint does not identify its tokenizer."
            )

        tokenizer_dir = Path(saved_tokenizer_dir)

        if not (
            tokenizer_dir / "tokenizer.json"
        ).is_file():
            raise FileNotFoundError(
                "The tokenizer belonging to this checkpoint is missing."
            )

        tokenizer = JojoTokenizer.from_pretrained(
            tokenizer_dir
        )

        print(
            "Checkpoint tokenizer loaded. "
            "A new tokenizer will not be trained."
        )

        # A fresh optimizer and scheduler are created below.

    elif tokenizer_path:

        external_tokenizer_dir = (
            Path(tokenizer_path).expanduser().resolve()
        )

        if not external_tokenizer_dir.is_dir():
            raise FileNotFoundError(
                "External tokenizer directory not found: "
                f"{external_tokenizer_dir}"
            )

        if not (
            external_tokenizer_dir / "tokenizer.json"
        ).is_file():
            raise FileNotFoundError(
                "External tokenizer is missing tokenizer.json: "
                f"{external_tokenizer_dir}"
            )

        print(
            "\nLoading external JOJO tokenizer:"
            f"\n{external_tokenizer_dir}"
        )

        tokenizer = JojoTokenizer.from_pretrained(
            external_tokenizer_dir
        )

        # Fresh model initialization with tokenizer-compatible IDs.
        model_config = JojoConfig(**cfg["model"])

        model_config.vocab_size = tokenizer.vocab_size
        model_config.pad_token_id = tokenizer.pad_token_id
        model_config.bos_token_id = tokenizer.bos_token_id
        model_config.eos_token_id = tokenizer.eos_token_id

        # Keep a self-contained tokenizer copy beside the experiment.
        shutil.copytree(
            external_tokenizer_dir,
            tokenizer_dir,
        )

        print(
            "External tokenizer loaded successfully."
        )

        print(
            f"Vocabulary size: {tokenizer.vocab_size:,}"
        )

        print(
            "A new model will be initialized from random weights."
        )

    else:

        model_config = JojoConfig(**cfg["model"])

        tokenizer_texts = get_tokenizer_training_texts(
            training_documents,
            training_conversations,
        )

        print(
            "\nTraining tokenizer on training data only..."
        )

        tokenizer = JojoTokenizer.train_from_iterator(
            tokenizer_texts,
            vocab_size=model_config.vocab_size,
            max_length=max_length,
            show_progress=True,
        )

        tokenizer.save(tokenizer_dir)

        model_config.vocab_size = tokenizer.vocab_size
        model_config.pad_token_id = tokenizer.pad_token_id
        model_config.bos_token_id = tokenizer.bos_token_id
        model_config.eos_token_id = tokenizer.eos_token_id

    # --------------------------------------------------------
    # TOKENIZER COMPATIBILITY CHECKS
    # --------------------------------------------------------

    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            "Tokenizer and model vocabulary sizes do not match."
        )

    if tokenizer.pad_token_id != model_config.pad_token_id:
        raise ValueError(
            "Tokenizer and model PAD IDs do not match."
        )

    if tokenizer.bos_token_id != model_config.bos_token_id:
        raise ValueError(
            "Tokenizer and model BOS IDs do not match."
        )

    if tokenizer.eos_token_id != model_config.eos_token_id:
        raise ValueError(
            "Tokenizer and model EOS IDs do not match."
        )

    if max_length > model_config.n_positions:
        raise ValueError(
            "Training max_length cannot exceed model n_positions."
        )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print("\nBuilding training dataset...")

    train_dataset = build_dataset(
        training_documents,
        training_conversations,
        tokenizer,
        max_length,
    )

    print("Building validation dataset...")

    validation_dataset = build_dataset(
        validation_documents,
        validation_conversations,
        tokenizer,
        max_length,
    )

    if len(train_dataset) == 0:
        raise ValueError(
            "Training dataset contains zero sequences."
        )

    if len(validation_dataset) == 0:
        raise ValueError(
            "Validation dataset contains zero sequences."
        )

    print(
        f"\nTraining sequences: {len(train_dataset):,}"
    )

    print(
        f"Validation sequences: {len(validation_dataset):,}"
    )

    print(
        f"Training tokens: {train_dataset.total_tokens:,}"
    )

    print(
        f"Validation tokens: {validation_dataset.total_tokens:,}"
    )

    if hasattr(train_dataset, "total_target_tokens"):
        print(
            f"Assistant target tokens: "
            f"{train_dataset.total_target_tokens:,}"
        )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    if len(train_loader) == 0:
        raise ValueError(
            "Training DataLoader contains no batches."
        )

    if len(validation_loader) == 0:
        raise ValueError(
            "Validation DataLoader contains no batches."
        )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = JojoLMHeadModel(model_config).to(device)

    if resume_checkpoint is not None:
        model.load_state_dict(
            resume_checkpoint["model"],
            strict=True,
        )

        print(
            "Existing model weights loaded successfully."
        )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"\nModel parameters: {parameter_count:,}")
    print(f"Training steps: {total_steps}")

    # --------------------------------------------------------
    # OPTIMIZER AND SCHEDULER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )

    configured_warmup_steps = int(
        train_cfg["warmup_steps"]
    )

    if configured_warmup_steps < 0:
        raise ValueError(
            "Configured warmup_steps cannot be negative."
        )

    warmup_steps = min(
        configured_warmup_steps,
        total_steps - 1,
    )

    print(
        f"Effective warmup steps: {warmup_steps}"
    )

    start_step = 0

    if resume_checkpoint is not None:
        if "optimizer" not in resume_checkpoint:
            raise ValueError("Checkpoint has no optimizer state.")

        if "scheduler" not in resume_checkpoint:
            raise ValueError("Checkpoint has no scheduler state.")

        start_step = int(resume_checkpoint.get("step", 0))

        if start_step < 0:
            raise ValueError("Checkpoint contains an invalid step.")

        # A resumed run adds the requested number of steps.
        schedule_total_steps = start_step + total_steps

        # Continue the existing schedule without restarting warmup.
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=schedule_total_steps,
        )

        optimizer.load_state_dict(
            resume_checkpoint["optimizer"]
        )

        scheduler.load_state_dict(
            resume_checkpoint["scheduler"]
        )

        print(f"Restored optimizer and scheduler at step {start_step:,}.")

    else:
        schedule_total_steps = total_steps

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=schedule_total_steps,
        )

    target_step = start_step + total_steps

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    step = start_step
    last_metrics = {}

    eval_every = int(train_cfg["eval_every"])
    save_every = int(train_cfg["save_every"])
    grad_clip = float(train_cfg["grad_clip"])

    if (
        eval_every < 1
        or save_every < 1
        or grad_clip <= 0
    ):
        raise ValueError(
            "Invalid evaluation, saving, or gradient settings."
        )

    train_iterator = iter(train_loader)

    model.train()

    progress = tqdm(
        total=target_step,
        initial=step,
        desc="Training JOJO",
    )

    started_at = time.time()

    try:

        while step < target_step:

            try:
                batch = next(train_iterator)

            except StopIteration:
                train_iterator = iter(train_loader)

                try:
                    batch = next(train_iterator)

                except StopIteration as exc:
                    raise RuntimeError(
                        "Training DataLoader unexpectedly became empty."
                    ) from exc

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs["loss"]

            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(
                    "Invalid training loss detected. "
                    "Training stopped."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip,
            )

            optimizer.step()
            scheduler.step()

            step += 1
            progress.update(1)

            current_lr = scheduler.get_last_lr()[0]

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{current_lr:.2e}",
            )

            should_evaluate = (
                step % eval_every == 0
                or step == target_step
            )

            if should_evaluate:

                validation_loss, validation_ppl = evaluate(
                    model,
                    validation_loader,
                    device,
                )

                last_metrics = {
                    "step": step,
                    "train_loss": loss.item(),
                    "validation_loss": validation_loss,
                    "validation_perplexity": validation_ppl,
                    "learning_rate": current_lr,
                    "elapsed_seconds": round(
                        time.time() - started_at,
                        2,
                    ),
                }

                print(
                    f"\nStep {step}: "
                    f"train_loss={loss.item():.4f} "
                    f"validation_loss={validation_loss:.4f} "
                    f"perplexity={validation_ppl:.2f}"
                )

                metrics_file = output_dir / "metrics.jsonl"

                with metrics_file.open(
                    "a",
                    encoding="utf-8",
                ) as file:
                    file.write(
                        json.dumps(last_metrics) + "\n"
                    )

                model.train()

            should_save = (
                step % save_every == 0
                or step == target_step
            )

            if should_save:

                checkpoint_path = (
                    checkpoint_dir / f"step_{step}.pt"
                )

                save_checkpoint(
                    checkpoint_path,
                    step,
                    model,
                    optimizer,
                    scheduler,
                    model_config,
                    last_metrics,
                    tokenizer_dir,
                )

                save_checkpoint(
                    checkpoint_dir / "latest.pt",
                    step,
                    model,
                    optimizer,
                    scheduler,
                    model_config,
                    last_metrics,
                    tokenizer_dir,
                )

                print(
                    f"Checkpoint saved: {checkpoint_path}"
                )

    finally:
        progress.close()

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    if not last_metrics:

        validation_loss, validation_ppl = evaluate(
            model,
            validation_loader,
            device,
        )

        last_metrics = {
            "step": step,
            "validation_loss": validation_loss,
            "validation_perplexity": validation_ppl,
        }

    # --------------------------------------------------------
    # FINAL CHECKPOINT
    # --------------------------------------------------------

    final_checkpoint = checkpoint_dir / "latest.pt"

    save_checkpoint(
        final_checkpoint,
        step,
        model,
        optimizer,
        scheduler,
        model_config,
        last_metrics,
        tokenizer_dir,
    )

    print(
        "\nExperimental checkpoint saved:"
        f"\n{final_checkpoint}"
    )

    # --------------------------------------------------------
    # OPTIONAL PRODUCTION PUBLISHING
    # --------------------------------------------------------

    if publish:

        print(
            "\nExplicit production publishing requested."
        )

        publish_latest(
            final_checkpoint,
            tokenizer_dir,
        )

    else:

        print(
            "\nProduction checkpoint was NOT changed."
        )

        print(
            "To publish this experiment later, "
            "evaluate it first and use --publish."
        )

    # --------------------------------------------------------
    # EXPERIMENT REGISTRY
    # --------------------------------------------------------

    registry = {
        "run_id": run_id,
        "model_name": "jojo-mini",
        "parameters": parameter_count,
        "config": model_config.__dict__,
        "final_metrics": last_metrics,
        "checkpoint": str(final_checkpoint),
        "tokenizer": str(tokenizer_dir),
        "dataset_path": str(
            Path(dataset_location).expanduser().resolve()
        ),
        "validation_dataset_path": (
            str(
                Path(validation_location).expanduser().resolve()
            )
            if validation_location
            else None
        ),
        "validation_method": split_method,
        "training_documents": len(training_documents),
        "training_conversations": len(training_conversations),
        "validation_documents": len(validation_documents),
        "validation_conversations": len(validation_conversations),
        "training_sequences": len(train_dataset),
        "validation_sequences": len(validation_dataset),
        "training_tokens": train_dataset.total_tokens,
        "validation_tokens": validation_dataset.total_tokens,
        "device": str(device),
        "published": publish,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "notes": (
            "Structured conversations use assistant-only training targets. "
            "Non-assistant messages are retained as context and masked "
            "from the loss. Ordinary text uses causal language-model "
            "training. Model weights are randomly initialized unless "
            "a compatible checkpoint is supplied. External tokenizers "
            "can be loaded for fresh model initialization. When resuming, "
            "model weights are loaded and a fresh optimizer and "
            "learning-rate schedule are created. Production publishing "
            "is disabled by default and requires explicit --publish."
        ),
    }

    with (output_dir / "experiment.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            registry,
            file,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("JOJO TRAINING COMPLETED")
    print("=" * 60)
    print(f"Experiment: {output_dir}")
    print(f"Checkpoint: {final_checkpoint}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Published: {publish}")

    return output_dir


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Train JOJO Mini using real text or structured conversations."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the training dataset file or directory.",
    )

    parser.add_argument(
        "--validation-data",
        type=str,
        default=None,
        help="Optional separate official validation dataset.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Initialize model weights from a compatible checkpoint.",
    )

    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help=(
            "Load an existing tokenizer for fresh model training. "
            "Cannot be combined with --resume."
        ),
    )

    parser.add_argument(
        "--publish",
        action="store_true",
        help=(
            "Publish the final experiment checkpoint and tokenizer "
            "to the production latest directory."
        ),
    )

    args = parser.parse_args()

    train(
        config_path=args.config,
        steps=args.steps,
        resume=args.resume,
        data_path=args.data,
        validation_data_path=args.validation_data,
        tokenizer_path=args.tokenizer,
        publish=args.publish,
    )

