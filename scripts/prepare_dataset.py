from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "train"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "ai" / "data" / "raw" / "wikitext2"

OUTPUT_FILE = OUTPUT_DIR / "train.txt"
INFO_FILE = OUTPUT_DIR / "DATASET_INFO.md"


def main():
    print("=" * 60)
    print("JOJO AI - DATASET PREPARATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDataset:", DATASET_NAME)
    print("Configuration:", DATASET_CONFIG)
    print("Split:", DATASET_SPLIT)

    print("\nDownloading dataset from Hugging Face...")
    print("This may take a few minutes.")

    try:
        dataset = load_dataset(
            DATASET_NAME,
            DATASET_CONFIG,
            split=DATASET_SPLIT,
        )
    except Exception as error:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection "
            "and Hugging Face availability, then try again."
        ) from error

    print("\nDownload completed.")
    print("Original rows:", len(dataset))

    saved_rows = 0

    print("\nPreparing training text...")

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as output:

        for row in dataset:
            text = row.get("text", "")

            if not isinstance(text, str):
                continue

            text = text.strip()

            if not text:
                continue

            # Keep each dataset row as a separate text document.
            output.write(text.replace("\r\n", "\n").replace("\r", "\n"))
            output.write("\n")

            saved_rows += 1

    if saved_rows == 0:
        OUTPUT_FILE.unlink(missing_ok=True)
        raise RuntimeError("No usable text rows were downloaded.")

    file_size = OUTPUT_FILE.stat().st_size

    if file_size == 0:
        raise RuntimeError("The generated training file is empty.")

    download_time = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    info = f"""# JOJO AI - Dataset Information

## Dataset

- Name: WikiText-2 Raw
- Repository: {DATASET_NAME}
- Configuration: {DATASET_CONFIG}
- Downloaded split: {DATASET_SPLIT}
- Rows saved: {saved_rows}
- Download date: {download_time}

## Source

Official Hugging Face dataset:
https://huggingface.co/datasets/Salesforce/wikitext

Original research paper:
Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher.
Pointer Sentinel Mixture Models (2016).
https://arxiv.org/abs/1609.07843

## License

Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).

Source material includes Wikipedia articles. Attribution and applicable
ShareAlike requirements must be respected when using or distributing
derived material.

## Purpose in JOJO AI

This dataset is being used for initial language-model training pipeline
experiments and technical validation.

It contains English Wikipedia-derived text. It is NOT a conversational
instruction dataset and does not teach JOJO how to follow user instructions
or behave like a conversational assistant.

## Dataset split handling

Only the official training split was saved to this directory.

The official validation and test splits were not included. JOJO's training
engine will create its own training and validation split from this file.

## Local file

- train.txt

"""

    INFO_FILE.write_text(info, encoding="utf-8")

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print("Rows saved:", saved_rows)
    print("Training file:", OUTPUT_FILE)
    print("File size:", f"{file_size:,} bytes")
    print("Dataset information:", INFO_FILE)

    print("\nJOJO now has its first real training dataset.")
    print("Next: validate the dataset and run a small training test.")


if __name__ == "__main__":
    main()