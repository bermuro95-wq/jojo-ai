
import argparse
import json
import logging
from pathlib import Path

from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stream and prepare a filtered FineWeb-Edu English corpus."
    )
    parser.add_argument("--target-tokens", type=int, default=5_000_000)
    parser.add_argument("--min-language-score", type=float, default=0.8)
    parser.add_argument("--min-int-score", type=int, default=3)
    parser.add_argument("--min-words", type=int, default=100)
    parser.add_argument("--max-doc-tokens", type=int, default=4096)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ai/data/raw/fineweb_edu"),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.target_tokens <= 0:
        raise ValueError("--target-tokens must be positive.")

    args.output.mkdir(parents=True, exist_ok=True)

    text_path = args.output / "train.txt"
    metadata_path = args.output / "DATASET_INFO.md"
    stats_path = args.output / "preparation_stats.json"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    logging.info("Opening FineWeb-Edu streaming dataset...")

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    seen = 0
    accepted = 0
    rejected_language = 0
    rejected_quality = 0
    rejected_length = 0
    rejected_encoding = 0
    total_tokens = 0
    total_words = 0

    try:
        with text_path.open("w", encoding="utf-8", newline="\n") as output:
            for row in dataset:
                seen += 1

                if row.get("language") != "en":
                    rejected_language += 1
                    continue

                language_score = row.get("language_score") or 0
                if language_score < args.min_language_score:
                    rejected_language += 1
                    continue

                int_score = row.get("int_score")
                if int_score is None or int_score < args.min_int_score:
                    rejected_quality += 1
                    continue

                text = (row.get("text") or "").strip()

                if "\ufffd" in text:
                    rejected_encoding += 1
                    continue

                word_count = len(text.split())

                if word_count < args.min_words:
                    rejected_length += 1
                    continue

                document_tokens = row.get("token_count") or 0

                if document_tokens <= 0:
                    rejected_length += 1
                    continue

                if document_tokens > args.max_doc_tokens:
                    rejected_length += 1
                    continue

                if total_tokens + document_tokens > args.target_tokens:
                    break

                output.write(text.replace("\r\n", "\n"))
                output.write("\n\n")

                accepted += 1
                total_tokens += document_tokens
                total_words += word_count

                if accepted % 500 == 0:
                    logging.info(
                        "Accepted %s documents | tokens: %s / %s",
                        accepted,
                        total_tokens,
                        args.target_tokens,
                    )

    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()

    stats = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "configuration": "sample-10BT",
        "split": "train",
        "documents_seen": seen,
        "documents_accepted": accepted,
        "rejected_language": rejected_language,
        "rejected_quality": rejected_quality,
        "rejected_length": rejected_length,
        "rejected_encoding": rejected_encoding,
        "reported_tokens": total_tokens,
        "words": total_words,
        "filters": {
            "language": "en",
            "minimum_language_score": args.min_language_score,
            "minimum_int_score": args.min_int_score,
            "minimum_words": args.min_words,
            "maximum_document_tokens": args.max_doc_tokens,
            "reject_unicode_replacement_character": True,
        },
    }

    stats_path.write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    metadata_path.write_text(
        "# JOJO FineWeb-Edu Pretraining Dataset\n\n"
        "- Source: HuggingFaceFW/fineweb-edu\n"
        "- Configuration: sample-10BT\n"
        "- Split: train\n"
        "- Purpose: English language pretraining for JOJO v2\n"
        "- Preparation: streamed, English-filtered, quality-filtered\n"
        "- Encoding: UTF-8; documents containing U+FFFD rejected\n"
        "- License: ODC-By 1.0; review dataset card and source terms\n"
        "- Statistics: preparation_stats.json\n",
        encoding="utf-8",
    )

    logging.info("Dataset preparation complete.")
    logging.info("Accepted documents: %s", accepted)
    logging.info("Rejected encoding: %s", rejected_encoding)
    logging.info("Reported tokens: %s", total_tokens)
    logging.info("Output: %s", text_path)


if __name__ == "__main__":
    main()
