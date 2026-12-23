import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from ai.tokenizer.jojo_tokenizer import JojoTokenizer

CHECKPOINT = (
    PROJECT_ROOT
    / "ai"
    / "experiments"
    / "runs"
    / "jojo_mini_20261223_185301"
    / "checkpoints"
    / "latest.pt"
)

print("=" * 65)
print("JOJO TOKENIZER DIAGNOSTIC")
print("=" * 65)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

tokenizer_path = Path(checkpoint["tokenizer_dir"])

print("\nCheckpoint:", CHECKPOINT)
print("Tokenizer:", tokenizer_path)
print("Tokenizer directory exists:", tokenizer_path.exists())
print(
    "Tokenizer JSON exists:",
    (tokenizer_path / "tokenizer.json").exists(),
)

if not (tokenizer_path / "tokenizer.json").exists():
    raise FileNotFoundError(
        f"Tokenizer file not found: {tokenizer_path / 'tokenizer.json'}"
    )

tokenizer = JojoTokenizer.from_pretrained(tokenizer_path)

print("\nVOCABULARY")
print("Vocabulary size:", tokenizer.vocab_size)
print("PAD ID:", tokenizer.pad_token_id)
print("UNK ID:", tokenizer.unk_token_id)
print("BOS ID:", tokenizer.bos_token_id)
print("EOS ID:", tokenizer.eos_token_id)

sentences = [
    "Hello! How are you today?",
    "My name is JOJO.",
    "Artificial intelligence helps computers learn.",
    "Learning is important because it builds knowledge.",
    "Python and JavaScript are programming languages.",
    "I was created by Yoseph Abebe Ersedo.",
    "Can you explain this topic in simple English?",
    "I am happy to talk with you.",
]

print("\nENCODING AND DECODING TESTS")

for index, sentence in enumerate(sentences, start=1):

    encoded = tokenizer.encode(
        sentence,
        add_special_tokens=True,
    )

    token_ids = encoded["input_ids"][0]

    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
    )

    unknown_count = token_ids.count(tokenizer.unk_token_id)

    print(f"\nTEST {index}")
    print("Original:", sentence)
    print("Token IDs:", token_ids)
    print("Token count:", len(token_ids))
    print("Decoded:", decoded)
    print("Exact match:", sentence == decoded)
    print("Unknown tokens:", unknown_count)

print("\n" + "=" * 65)
print("TOKENIZER DIAGNOSTIC COMPLETED")
print("=" * 65)