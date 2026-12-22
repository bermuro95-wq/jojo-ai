
"""Dataset utilities for JOJO language-model and conversation training."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ai.tokenizer.jojo_tokenizer import JojoTokenizer


ARTICLE_HEADING = re.compile(r"^= (?!\=)(.+?) =$")


def reconstruct_wikitext_articles(
    file_path: str | Path,
) -> list[str]:
    """Reconstruct complete WikiText articles from raw text lines."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    text = path.read_text(encoding="utf-8-sig", errors="strict")

    articles: list[str] = []
    current_lines: list[str] = []

    def save_current_article() -> None:
        if not current_lines:
            return

        article = "\n".join(current_lines).strip()

        if article:
            articles.append(article)

    for line in text.splitlines():
        heading_match = ARTICLE_HEADING.match(line.strip())

        if heading_match:
            save_current_article()
            current_lines = [line.strip()]
        elif current_lines:
            current_lines.append(line.rstrip())

    save_current_article()

    if not articles:
        raise ValueError(
            "No WikiText articles were detected. "
            "Check the dataset heading format."
        )

    return articles


def _extract_input_ids(encoded: dict[str, Any]) -> list[int]:
    """Extract a flat token ID list from tokenizer output."""

    input_ids = encoded["input_ids"]

    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]

    return [int(token_id) for token_id in input_ids]


def _encode_text(
    tokenizer: JojoTokenizer,
    text: str,
) -> list[int]:
    """Tokenize text without automatically adding special tokens."""

    if not text:
        return []

    encoded = tokenizer.encode(
        text,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )

    return _extract_input_ids(encoded)


class PackedTextDataset(Dataset):
    """Pack tokenized articles into fixed-length causal-LM sequences."""

    def __init__(
        self,
        texts: list[str],
        tokenizer: JojoTokenizer,
        max_length: int = 128,
    ) -> None:
        if not texts:
            raise ValueError("Cannot build a dataset from empty texts.")

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        self.max_length = max_length
        self.pad_token_id = tokenizer.pad_token_id
        self.examples: list[dict[str, list[int]]] = []

        token_stream: list[int] = []

        for text in texts:
            if not isinstance(text, str) or not text.strip():
                continue

            encoded = tokenizer.encode(
                text,
                add_special_tokens=True,
                padding=False,
                truncation=False,
            )

            input_ids = _extract_input_ids(encoded)

            if input_ids:
                token_stream.extend(input_ids)

        if not token_stream:
            raise ValueError("Tokenization produced no tokens.")

        for start in range(0, len(token_stream), max_length):
            block = token_stream[start : start + max_length]

            if not block:
                continue

            attention_mask = [1] * len(block)
            padding_length = max_length - len(block)

            if padding_length:
                block += [self.pad_token_id] * padding_length
                attention_mask += [0] * padding_length

            self.examples.append(
                {
                    "input_ids": block,
                    "attention_mask": attention_mask,
                }
            )

        if not self.examples:
            raise ValueError("No training sequences were created.")

        self.total_tokens = len(token_stream)
        self.total_sequences = len(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]

        input_ids = torch.tensor(
            example["input_ids"],
            dtype=torch.long,
        )

        attention_mask = torch.tensor(
            example["attention_mask"],
            dtype=torch.long,
        )

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class ConversationDataset(Dataset):
    """
    Build assistant-only causal-LM training sequences.

    User and other non-assistant messages remain visible as context.
    Only assistant tokens are training targets.

    Conversations are independent and never mixed together.

    Overlapping windows preserve context. Tokens repeated from the
    preceding window are masked so each target is trained only once.
    """

    def __init__(
        self,
        conversations: list[list[dict[str, Any]]],
        tokenizer: JojoTokenizer,
        max_length: int = 128,
        overlap: int = 32,
    ) -> None:
        if not conversations:
            raise ValueError("Cannot build a dataset from empty conversations.")

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        if overlap < 0 or overlap >= max_length - 1:
            raise ValueError(
                "overlap must be at least 0 and smaller than max_length - 1."
            )

        self.max_length = max_length
        self.overlap = overlap
        self.stride = max_length - overlap

        self.pad_token_id = tokenizer.pad_token_id
        self.bos_token_id = tokenizer.bos_token_id
        self.eos_token_id = tokenizer.eos_token_id

        self.examples: list[dict[str, list[int]]] = []

        self.total_tokens = 0
        self.total_target_tokens = 0
        self.skipped_conversations = 0

        for conversation in conversations:
            if not isinstance(conversation, list) or not conversation:
                self.skipped_conversations += 1
                continue

            token_ids = [self.bos_token_id]
            labels = [-100]

            valid_conversation = False
            last_valid_role: str | None = None

            for message in conversation:
                if not isinstance(message, dict):
                    continue

                role = str(message.get("role", "")).strip().lower()
                content = message.get("content", "")

                if not isinstance(content, str) or not content.strip():
                    continue

                if not role:
                    continue

                if role in {"assistant", "bot", "gpt"}:
                    role = "assistant"
                elif role in {"user", "human"}:
                    role = "user"

                prefix = f"\n{role.capitalize()}: "

                prefix_ids = _encode_text(tokenizer, prefix)
                content_ids = _encode_text(tokenizer, content.strip())

                if not content_ids:
                    continue

                message_ids = prefix_ids + content_ids

                if not message_ids:
                    continue

                token_ids.extend(message_ids)

                if role == "assistant":
                    labels.extend(message_ids)
                    valid_conversation = True
                else:
                    labels.extend([-100] * len(message_ids))

                last_valid_role = role

            if not valid_conversation:
                self.skipped_conversations += 1
                continue

            # EOS is a target only when the final valid message
            # was written by the assistant.
            token_ids.append(self.eos_token_id)
            labels.append(
                self.eos_token_id
                if last_valid_role == "assistant"
                else -100
            )

            # Build overlapping windows without repeating targets.
            start = 0

            while start < len(token_ids):
                end = min(start + max_length, len(token_ids))

                block_ids = token_ids[start:end]
                block_labels = labels[start:end]

                # Mask targets in the repeated context region.
                if start > 0:
                    context_length = min(
                        self.overlap,
                        len(block_labels),
                    )

                    block_labels = (
                        [-100] * context_length
                        + block_labels[context_length:]
                    )

                # The model shifts labels internally.
                # The first position cannot be a target.
                if len(block_ids) >= 2:
                    block_labels[0] = -100

                    if any(label != -100 for label in block_labels[1:]):
                        attention_mask = [1] * len(block_ids)

                        padding_length = max_length - len(block_ids)

                        if padding_length:
                            block_ids = (
                                block_ids
                                + [self.pad_token_id] * padding_length
                            )

                            block_labels = (
                                block_labels
                                + [-100] * padding_length
                            )

                            attention_mask.extend(
                                [0] * padding_length
                            )

                        self.examples.append(
                            {
                                "input_ids": block_ids,
                                "attention_mask": attention_mask,
                                "labels": block_labels,
                            }
                        )

                        self.total_tokens += sum(attention_mask)

                        self.total_target_tokens += sum(
                            label != -100
                            for label in block_labels[1:]
                        )

                if end == len(token_ids):
                    break

                start += self.stride

        if not self.examples:
            raise ValueError(
                "No valid conversational training sequences were created. "
                "Check conversation roles and message contents."
            )

        self.total_sequences = len(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]

        return {
            "input_ids": torch.tensor(
                example["input_ids"],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                example["attention_mask"],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                example["labels"],
                dtype=torch.long,
            ),
        }
