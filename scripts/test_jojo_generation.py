from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from ai.architecture.model import JojoConfig, JojoLMHeadModel
from ai.tokenizer.jojo_tokenizer import JojoTokenizer


CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "ai"
    / "experiments"
    / "runs"
    / "jojo_mini_20261223_161519"
    / "checkpoints"
    / "latest.pt"
)

PROMPTS = [
    "The history of science",
    "Education is important because",
    "Artificial intelligence is",
    "The benefits of learning English include",
    "The purpose of technology is",
    "A good teacher helps students",
]


def extract_ids(encoded):
    if isinstance(encoded, dict):
        encoded = encoded["input_ids"]

    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()

    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]

    return encoded


def main():
    print("=" * 65)
    print("JOJO V2 - BOS-AWARE GENERATION EVALUATION")
    print("=" * 65)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    config = JojoConfig(**checkpoint["config"])
    model = JojoLMHeadModel(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = JojoTokenizer.from_pretrained(
        Path(checkpoint["tokenizer_dir"])
    )

    print(f"Checkpoint step: {checkpoint['step']}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"BOS token ID: {tokenizer.bos_token_id}")

    for index, prompt in enumerate(PROMPTS, start=1):
        print("\n" + "=" * 65)
        print(f"TEST {index}: {prompt}")
        print("-" * 65)

        encoded = tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        input_ids = extract_ids(encoded)

        if not input_ids or input_ids[0] != tokenizer.bos_token_id:
            input_ids = [tokenizer.bos_token_id] + input_ids

        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
        )

        with torch.inference_mode():
            output_ids = model.generate(
                input_tensor,
                max_new_tokens=60,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                eos_token_id=tokenizer.eos_token_id,
            )

        if isinstance(output_ids, torch.Tensor):
            output_ids = output_ids[0].tolist()

        print("\nJOJO:")
        print(
            tokenizer.decode(
                output_ids,
                skip_special_tokens=True,
            )
        )

    print("\n" + "=" * 65)
    print("BOS-AWARE EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()