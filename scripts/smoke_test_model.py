"""
Quick smoke test: instantiate model, run forward pass, check shapes & loss.
Run from repo root: python scripts/smoke_test_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ai"))

import torch
from architecture.model import JojoConfig, JojoLMHeadModel


def main():
    config = JojoConfig(
        vocab_size=1000,
        n_positions=64,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_inner=128,
    )
    model = JojoLMHeadModel(config)
    print(f"Parameters: {model.get_num_params(non_embedding=False):,}")

    B, T = 2, 32
    input_ids = torch.randint(0, config.vocab_size, (B, T))
    labels = input_ids.clone()

    out = model(input_ids=input_ids, labels=labels)
    print(f"Logits shape: {out['logits'].shape}")
    print(f"Loss: {out['loss'].item():.4f}")

    # Generation
    prompt = torch.randint(0, config.vocab_size, (1, 8))
    generated = model.generate(prompt, max_new_tokens=10, temperature=1.0)
    print(f"Generated shape: {generated.shape}")
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
