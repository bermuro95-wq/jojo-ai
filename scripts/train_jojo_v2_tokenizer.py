
"""
Train the JOJO v2 tokenizer on the FineWeb-Edu English corpus.

Preserves capitalization, accents, and punctuation.
Does not modify JOJO v1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ------------------------------------------------------------
# PROJECT IMPORT PATH
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from ai.tokenizer.jojo_tokenizer import JojoTokenizer


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

DEFAULT_DATA = (
    ROOT_DIR
    / "ai"
    / "data"
    / "raw"
    / "fineweb_edu"
    / "train.txt"
)

DEFAULT_OUTPUT = (
    ROOT_DIR
    / "ai"
    / "experiments"
    / "jojo_v2"
    / "tokenizer"
)


# ------------------------------------------------------------
# DOCUMENT LOADER
# ------------------------------------------------------------

def read_documents(path: Path):
    """Stream UTF-8 documents separated by blank lines."""

    with path.open(
        "r",
        encoding="utf-8",
        errors="strict",
    ) as file:

        buffer = []

        for line in file:

            if line.strip():
                buffer.append(line)
                continue

            if buffer:
                document = "".join(buffer).strip()
                buffer.clear()

                if document:
                    yield document

        if buffer:
            document = "".join(buffer).strip()

            if document:
                yield document


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train the JOJO v2 BPE tokenizer."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16000,
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    data_path = args.data.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training corpus not found: {data_path}"
        )

    if args.vocab_size < 100:
        raise ValueError(
            "Vocabulary size must be at least 100."
        )

    if args.min_frequency < 1:
        raise ValueError(
            "Minimum frequency must be at least 1."
        )

    print("=" * 60)
    print("JOJO V2 TOKENIZER TRAINING")
    print("=" * 60)

    print(f"Dataset: {data_path}")
    print(f"Output: {output_path}")
    print(f"Vocabulary target: {args.vocab_size}")
    print("Normalization: none")
    print("Capitalization: preserved")
    print("Accents: preserved")
    print("Encoding: UTF-8")

    def document_iterator():
        yield from read_documents(data_path)

    tokenizer = JojoTokenizer.train_from_iterator(
        document_iterator(),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_length=256,
        show_progress=True,
        lowercase=False,
        strip_accents=False,
    )

    tokenizer.save(output_path)

    metadata = {
        "model_name": "JOJO v2",
        "tokenizer_type": "BPE",
        "dataset": str(data_path),
        "vocab_size": tokenizer.vocab_size,
        "requested_vocab_size": args.vocab_size,
        "min_frequency": args.min_frequency,
        "lowercase": False,
        "strip_accents": False,
        "normalization": "none",
        "special_token_ids": {
            "pad": tokenizer.pad_token_id,
            "unk": tokenizer.unk_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
        },
    }

    metadata_path = (
        output_path / "training_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nTokenizer training completed.")
    print(f"Actual vocabulary: {tokenizer.vocab_size}")
    print(f"Tokenizer directory: {output_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
