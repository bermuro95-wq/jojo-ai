
"""
JOJO AI - Conversational Dataset Preparation

Dataset:
    OpenAssistant/oasst1

Features:
    - Downloads official training and validation splits.
    - Filters for English messages.
    - Excludes deleted and non-exportable messages.
    - Reconstructs conversation paths using parent_id.
    - Preserves User and Assistant roles.
    - Avoids mixing official training and validation data.
    - Removes duplicate conversations.
    - Exports JSONL files.
    - Writes dataset attribution and preparation metadata.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


DATASET_NAME = "OpenAssistant/oasst1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "data"
    / "raw"
    / "oasst1"
)

TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VALIDATION_FILE = OUTPUT_DIR / "validation.jsonl"
INFO_FILE = OUTPUT_DIR / "DATASET_INFO.md"

LANGUAGE = "en"

MIN_CONVERSATION_TURNS = 1


def clean_message(text: str) -> str:
    """Normalize whitespace while preserving message content."""
    return " ".join(text.strip().split())


def is_valid_message(row: dict) -> bool:
    """Check whether a dataset message is suitable for preparation."""

    if row.get("lang") != LANGUAGE:
        return False

    if row.get("deleted", False):
        return False

    if row.get("tree_state") != "ready_for_export":
        return False

    if row.get("role") not in {"prompter", "assistant"}:
        return False

    text = row.get("text")

    if not isinstance(text, str):
        return False

    if not clean_message(text):
        return False

    return True


def reconstruct_conversations(dataset) -> list[dict]:
    """
    Reconstruct complete root-to-leaf dialogue paths.

    Every output conversation begins with a user message
    and ends with an assistant message.
    """

    messages_by_id = {}
    children = defaultdict(list)

    for row in tqdm(
        dataset,
        desc="Indexing messages",
    ):

        if not is_valid_message(row):
            continue

        message_id = row.get("message_id")

        if not message_id:
            continue

        messages_by_id[message_id] = row

    for message_id, row in messages_by_id.items():

        parent_id = row.get("parent_id")

        if parent_id and parent_id in messages_by_id:
            children[parent_id].append(message_id)

    leaf_ids = [
        message_id
        for message_id, row in messages_by_id.items()
        if (
            message_id not in children
            and row.get("role") == "assistant"
        )
    ]

    conversations = []
    seen_conversations = set()

    for leaf_id in tqdm(
        leaf_ids,
        desc="Reconstructing conversations",
    ):

        path = []
        current_id = leaf_id
        visited = set()

        while current_id:

            if current_id in visited:
                path = []
                break

            visited.add(current_id)

            row = messages_by_id.get(current_id)

            if row is None:
                path = []
                break

            path.append(row)

            current_id = row.get("parent_id")

        if not path:
            continue

        path.reverse()

        # A valid conversation must begin with a user prompt.
        if path[0].get("role") != "prompter":
            continue

        # Verify alternating roles and complete dialogue turns.
        valid_path = True
        formatted_turns = []

        previous_role = None

        for row in path:

            role = row.get("role")

            if role == previous_role:
                valid_path = False
                break

            text = clean_message(row["text"])

            if role == "prompter":
                formatted_turns.append(
                    {
                        "role": "user",
                        "content": text,
                    }
                )

            elif role == "assistant":
                formatted_turns.append(
                    {
                        "role": "assistant",
                        "content": text,
                    }
                )

            else:
                valid_path = False
                break

            previous_role = role

        if not valid_path:
            continue

        if len(formatted_turns) < MIN_CONVERSATION_TURNS * 2:
            continue

        if formatted_turns[-1]["role"] != "assistant":
            continue

        # Preserve role boundaries in the training text.
        formatted_text = "\n".join(
            (
                "User: " + turn["content"]
                if turn["role"] == "user"
                else "Assistant: " + turn["content"]
            )
            for turn in formatted_turns
        )

        fingerprint = formatted_text.casefold()

        if fingerprint in seen_conversations:
            continue

        seen_conversations.add(fingerprint)

        conversations.append(
            {
                "text": formatted_text,
                "messages": formatted_turns,
                "message_count": len(formatted_turns),
                "tree_id": path[0].get("message_tree_id"),
                "source": DATASET_NAME,
            }
        )

    return conversations


def save_jsonl(
    conversations: list[dict],
    output_file: Path,
) -> int:
    """Write reconstructed conversations to JSONL."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for conversation in conversations:

            file.write(
                json.dumps(
                    conversation,
                    ensure_ascii=False,
                )
            )

            file.write("\n")

    return output_file.stat().st_size


def write_dataset_info(
    train_count: int,
    validation_count: int,
    train_size: int,
    validation_size: int,
):
    """Write dataset provenance and preparation information."""

    prepared_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    info = f"""# JOJO AI - Conversational Dataset

## Dataset

- Name: OpenAssistant Conversations (OASST1)
- Repository: {DATASET_NAME}
- Language filter: English
- License: Apache 2.0
- Preparation date: {prepared_at}

## Official source

https://huggingface.co/datasets/OpenAssistant/oasst1

Research paper:
https://arxiv.org/abs/2304.07327

## Prepared files

| File | Conversations | Size |
|---|---:|---:|
| train.jsonl | {train_count:,} | {train_size:,} bytes |
| validation.jsonl | {validation_count:,} | {validation_size:,} bytes |

## Processing

- English messages only.
- Deleted messages excluded.
- Only ready_for_export trees included.
- Conversation paths reconstructed using parent_id.
- User and Assistant roles preserved.
- Incomplete and invalid dialogue paths excluded.
- Duplicate reconstructed conversations removed.
- Official training and validation splits kept separate.

## Format

Each JSONL record contains:

- text: role-labelled conversation text.
- messages: structured role/content dialogue.
- message_count: number of messages.
- tree_id: original conversation tree identifier.
- source: dataset provenance.

## Important limitations

OASST1 is a conversational instruction dataset.
It does not guarantee human-level language ability.

JOJO must still undergo base-model training,
instruction tuning, evaluation, and improvement.

The source dataset is licensed under Apache 2.0.
Preserve its attribution and license information
when redistributing this dataset or derived material.

"""

    INFO_FILE.write_text(
        info,
        encoding="utf-8",
    )


def main():

    print("=" * 65)
    print("JOJO AI - CONVERSATIONAL DATASET PREPARATION")
    print("=" * 65)

    print("\nDataset:", DATASET_NAME)
    print("Language:", LANGUAGE)
    print("Output:", OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nDownloading official OASST1 splits...")
    print("This requires an internet connection.")

    try:

        dataset = load_dataset(
            DATASET_NAME,
        )

    except Exception as error:

        raise RuntimeError(
            "OASST1 download failed. Check your internet connection "
            "and Hugging Face availability."
        ) from error

    if "train" not in dataset:
        raise RuntimeError(
            "The official training split was not found."
        )

    if "validation" not in dataset:
        raise RuntimeError(
            "The official validation split was not found."
        )

    print("\nOfficial dataset downloaded.")

    print(
        "Training messages:",
        f"{len(dataset['train']):,}",
    )

    print(
        "Validation messages:",
        f"{len(dataset['validation']):,}",
    )

    print("\nPreparing training conversations...")

    training_conversations = reconstruct_conversations(
        dataset["train"]
    )

    print(
        "\nPreparing validation conversations..."
    )

    validation_conversations = reconstruct_conversations(
        dataset["validation"]
    )

    if not training_conversations:
        raise RuntimeError(
            "No valid training conversations were reconstructed."
        )

    if not validation_conversations:
        raise RuntimeError(
            "No valid validation conversations were reconstructed."
        )

    print("\nSaving training conversations...")

    train_size = save_jsonl(
        training_conversations,
        TRAIN_FILE,
    )

    print("\nSaving validation conversations...")

    validation_size = save_jsonl(
        validation_conversations,
        VALIDATION_FILE,
    )

    write_dataset_info(
        train_count=len(training_conversations),
        validation_count=len(validation_conversations),
        train_size=train_size,
        validation_size=validation_size,
    )

    print("\n" + "=" * 65)
    print("CONVERSATIONAL DATASET PREPARATION COMPLETED")
    print("=" * 65)

    print(
        "Training conversations:",
        f"{len(training_conversations):,}",
    )

    print(
        "Validation conversations:",
        f"{len(validation_conversations):,}",
    )

    print(
        "Training file:",
        TRAIN_FILE,
    )

    print(
        "Validation file:",
        VALIDATION_FILE,
    )

    print(
        "Dataset information:",
        INFO_FILE,
    )

    print("\nJOJO now has prepared conversational training data.")


if __name__ == "__main__":
    main()
