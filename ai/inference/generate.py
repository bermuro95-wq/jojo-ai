"""
JOJO Inference Service

Loads a JOJO checkpoint and generates text.
Does not depend on any third-party generative LLM API.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.model import JojoConfig, JojoLMHeadModel
from tokenizer.jojo_tokenizer import JojoTokenizer


class JojoGenerator:
    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        config_dict = ckpt.get("config", {})
        # Filter only known fields
        known = {k: v for k, v in config_dict.items() if k in JojoConfig.__dataclass_fields__}
        self.config = JojoConfig(**known)

        self.model = JojoLMHeadModel(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.tokenizer = JojoTokenizer.from_pretrained(tokenizer_path)
        self.model_version = Path(checkpoint_path).stem

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> dict:
        encoded = self.tokenizer.encode(
            prompt,
            add_special_tokens=True,
            max_length=self.config.n_positions - max_new_tokens,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)

        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.config.eos_token_id,
        )

        full_text = self.tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
        # Return only the newly generated part if possible
        prompt_decoded = self.tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
        generated = full_text[len(prompt_decoded):].strip() if full_text.startswith(prompt_decoded) else full_text

        return {
            "prompt": prompt,
            "generated": generated,
            "full_text": full_text,
            "model": "jojo-mini",
            "version": self.model_version,
            "device": str(self.device),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max_tokens", type=int, default=50)
    args = parser.parse_args()

    gen = JojoGenerator(args.checkpoint, args.tokenizer)
    result = gen.generate(args.prompt, max_new_tokens=args.max_tokens)
    print("=== JOJO Generation ===")
    print(f"Model: {result['model']} ({result['version']})")
    print(f"Prompt: {result['prompt']}")
    print(f"Generated: {result['generated']}")


if __name__ == "__main__":
    main()
