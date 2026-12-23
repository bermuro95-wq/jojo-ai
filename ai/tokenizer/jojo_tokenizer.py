
"""
JOJO Tokenizer — trainable BPE using Hugging Face tokenizers.

Supports:
- Special tokens
- Configurable text normalization
- Case-preserving English tokenization
- Save/load compatibility
- Batch encoding and decoding
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Union

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    processors,
    decoders,
)
from tokenizers.normalizers import (
    NFD,
    Lowercase,
    StripAccents,
    Sequence as NormSequence,
)


SPECIAL_TOKENS = {
    "pad_token": "[PAD]",
    "unk_token": "[UNK]",
    "bos_token": "[BOS]",
    "eos_token": "[EOS]",
    "sep_token": "[SEP]",
    "mask_token": "[MASK]",
}


class JojoTokenizer:

    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        max_length: int = 256,
        lowercase: bool = False,
        strip_accents: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.lowercase = lowercase
        self.strip_accents = strip_accents
        self._special = SPECIAL_TOKENS.copy()

        if self.tokenizer is not None:
            self._sync_special_ids()

    def _sync_special_ids(self):
        self.pad_token_id = self.tokenizer.token_to_id(
            self._special["pad_token"]
        )
        self.unk_token_id = self.tokenizer.token_to_id(
            self._special["unk_token"]
        )
        self.bos_token_id = self.tokenizer.token_to_id(
            self._special["bos_token"]
        )
        self.eos_token_id = self.tokenizer.token_to_id(
            self._special["eos_token"]
        )

        required_ids = [
            self.pad_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id,
        ]

        if any(token_id is None for token_id in required_ids):
            raise ValueError(
                "Tokenizer is missing one or more required special tokens."
            )

    @classmethod
    def train_from_iterator(
        cls,
        texts,
        vocab_size: int = 8000,
        min_frequency: int = 2,
        max_length: int = 256,
        show_progress: bool = True,
        lowercase: bool = False,
        strip_accents: bool = False,
    ) -> "JojoTokenizer":

        """Train a BPE tokenizer from an iterable of strings."""

        tokenizer = Tokenizer(
            models.BPE(
                unk_token=SPECIAL_TOKENS["unk_token"]
            )
        )

        normalizers = []

        if lowercase:
            normalizers.append(Lowercase())

        if strip_accents:
            normalizers.extend([
                NFD(),
                StripAccents(),
            ])

        if normalizers:
            tokenizer.normalizer = NormSequence(normalizers)

        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )

        tokenizer.decoder = decoders.ByteLevel()

        special_list = list(SPECIAL_TOKENS.values())

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_list,
            show_progress=show_progress,
        )

        tokenizer.train_from_iterator(
            texts,
            trainer=trainer,
        )

        bos_id = tokenizer.token_to_id(
            SPECIAL_TOKENS["bos_token"]
        )
        eos_id = tokenizer.token_to_id(
            SPECIAL_TOKENS["eos_token"]
        )

        tokenizer.post_processor = processors.TemplateProcessing(
            single=(
                f"{SPECIAL_TOKENS['bos_token']} "
                f"$A "
                f"{SPECIAL_TOKENS['eos_token']}"
            ),
            special_tokens=[
                (SPECIAL_TOKENS["bos_token"], bos_id),
                (SPECIAL_TOKENS["eos_token"], eos_id),
            ],
        )

        return cls(
            tokenizer=tokenizer,
            max_length=max_length,
            lowercase=lowercase,
            strip_accents=strip_accents,
        )

    def encode(
        self,
        text: Union[str, List[str]],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = True,
        return_tensors: Optional[str] = None,
    ):

        max_length = max_length or self.max_length

        if isinstance(text, str):
            text = [text]

        encodings = self.tokenizer.encode_batch(
            text,
            add_special_tokens=add_special_tokens,
        )

        input_ids = []
        attention_mask = []

        for enc in encodings:

            ids = enc.ids

            if truncation and len(ids) > max_length:
                ids = ids[:max_length]

            mask = [1] * len(ids)

            if padding and len(ids) < max_length:
                pad_len = max_length - len(ids)

                ids = ids + (
                    [self.pad_token_id] * pad_len
                )

                mask = mask + ([0] * pad_len)

            input_ids.append(ids)
            attention_mask.append(mask)

        if return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.tensor(
                    input_ids,
                    dtype=torch.long,
                ),
                "attention_mask": torch.tensor(
                    attention_mask,
                    dtype=torch.long,
                ),
            }

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def decode(
        self,
        token_ids: Union[List[int], List[List[int]]],
        skip_special_tokens: bool = True,
    ) -> Union[str, List[str]]:

        if not token_ids:
            return ""

        if isinstance(token_ids[0], int):
            token_ids = [token_ids]
            single = True
        else:
            single = False

        texts = []

        special_ids = {
            self.pad_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id,
        }

        for ids in token_ids:

            if skip_special_tokens:
                ids = [
                    token_id
                    for token_id in ids
                    if token_id not in special_ids
                ]

            texts.append(
                self.tokenizer.decode(
                    ids,
                    skip_special_tokens=False,
                )
            )

        return texts[0] if single else texts

    def save(self, path: Union[str, Path]):

        path = Path(path)
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tokenizer.save(
            str(path / "tokenizer.json")
        )

        meta = {
            "max_length": self.max_length,
            "special_tokens": self._special,
            "pad_token_id": self.pad_token_id,
            "unk_token_id": self.unk_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "vocab_size": self.tokenizer.get_vocab_size(),
            "lowercase": self.lowercase,
            "strip_accents": self.strip_accents,
        }

        with open(
            path / "tokenizer_config.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                meta,
                file,
                indent=2,
                ensure_ascii=False,
            )

    @classmethod
    def from_pretrained(
        cls,
        path: Union[str, Path],
    ) -> "JojoTokenizer":

        path = Path(path)

        tokenizer = Tokenizer.from_file(
            str(path / "tokenizer.json")
        )

        with open(
            path / "tokenizer_config.json",
            encoding="utf-8",
        ) as file:
            meta = json.load(file)

        return cls(
            tokenizer=tokenizer,
            max_length=meta.get("max_length", 256),
            lowercase=meta.get("lowercase", True),
            strip_accents=meta.get("strip_accents", True),
        )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()
