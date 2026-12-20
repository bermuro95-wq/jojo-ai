"""
JOJO Training Engine

Supports:
- Dataset loading & basic cleaning
- Tokenizer training or loading
- Model initialization from random weights
- AdamW + gradient clipping + LR schedule
- Checkpoint save / resume
- Logging of train/val loss and perplexity
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml

# Allow running as module or script
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.model import JojoConfig, JojoLMHeadModel
from tokenizer.jojo_tokenizer import JojoTokenizer


class TextDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer: JojoTokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        for text in texts:
            encoded = tokenizer.encode(
                text,
                add_special_tokens=True,
                max_length=max_length,
                padding=True,
                truncation=True,
            )
            self.examples.append({
                "input_ids": encoded["input_ids"][0],
                "attention_mask": encoded["attention_mask"][0],
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        item = self.examples[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["input_ids"], dtype=torch.long),
        }


def clean_text(text: str) -> str:
    text = text.strip()
    # Basic cleaning — extend as needed
    text = " ".join(text.split())
    return text


def load_sample_dataset(max_samples: int = 500) -> list[str]:
    """
    Tiny public-domain style sample for smoke testing.
    Replace with proper licensed datasets (e.g. TinyStories, Project Gutenberg extracts).
    """
    samples = [
        "Once upon a time there was a little girl who lived in a village near the forest.",
        "She had a red riding hood and loved to visit her grandmother.",
        "The wolf was hungry and waited near the path.",
        "Science is the systematic study of the structure and behavior of the physical and natural world.",
        "Mathematics is the abstract science of number, quantity, and space.",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is the simulation of human intelligence by machines.",
        "A transformer is a neural network architecture based on self-attention.",
        "Language models predict the next token given previous context.",
        "JOJO is an independent conversational artificial intelligence platform.",
        "Training from random initialization builds true ownership of the model weights.",
        "Persistent memory stores user preferences and important facts separately from the model.",
        "Ethiopian languages such as Amharic use the Ge'ez script and require careful tokenization.",
        "Good documentation and reproducible experiments are essential for research.",
        "Gradient descent optimizes the parameters of neural networks.",
        "Cross entropy measures the difference between predicted and true distributions.",
        "Attention allows the model to focus on relevant parts of the input sequence.",
        "Layer normalization stabilizes training of deep networks.",
        "Residual connections help gradients flow through many layers.",
        "The decoder only architecture generates text autoregressively.",
    ]
    # Duplicate and slightly vary to create a slightly larger toy set
    expanded = []
    for i in range(max_samples):
        base = samples[i % len(samples)]
        expanded.append(f"{base} Example number {i}.")
    return expanded


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int):
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(config_path: Optional[str] = None, steps: int = 100, resume: Optional[str] = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Config
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {
            "model": {
                "vocab_size": 8000,
                "n_positions": 128,
                "n_embd": 128,
                "n_layer": 3,
                "n_head": 4,
                "n_inner": 512,
            },
            "training": {
                "batch_size": 4,
                "learning_rate": 3e-4,
                "weight_decay": 0.1,
                "max_steps": steps,
                "warmup_steps": 10,
                "grad_clip": 1.0,
                "eval_every": 20,
                "save_every": 50,
                "max_length": 128,
            },
            "data": {
                "max_samples": 200,
            },
        }

    model_cfg = JojoConfig(**cfg["model"])
    train_cfg = cfg["training"]
    data_cfg = cfg.get("data", {})

    # Output dirs
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("experiments") / f"jojo_mini_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Data
    print("Loading sample dataset (replace with real licensed data)...")
    texts = load_sample_dataset(max_samples=data_cfg.get("max_samples", 200))
    texts = [clean_text(t) for t in texts if clean_text(t)]

    # Tokenizer
    tok_path = out_dir / "tokenizer"
    print("Training tokenizer...")
    tokenizer = JojoTokenizer.train_from_iterator(
        texts,
        vocab_size=model_cfg.vocab_size,
        max_length=train_cfg["max_length"],
        show_progress=True,
    )
    tokenizer.save(tok_path)
    model_cfg.vocab_size = tokenizer.vocab_size
    model_cfg.pad_token_id = tokenizer.pad_token_id
    model_cfg.bos_token_id = tokenizer.bos_token_id
    model_cfg.eos_token_id = tokenizer.eos_token_id

    # Split
    split = int(0.9 * len(texts))
    train_texts = texts[:split]
    val_texts = texts[split:] or texts[:10]

    train_ds = TextDataset(train_texts, tokenizer, max_length=train_cfg["max_length"])
    val_ds = TextDataset(val_texts, tokenizer, max_length=train_cfg["max_length"])

    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False)

    # Model — random initialization
    model = JojoLMHeadModel(model_cfg).to(device)
    n_params = model.get_num_params(non_embedding=False)
    print(f"JOJO Mini parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg["warmup_steps"],
        num_training_steps=train_cfg["max_steps"],
    )

    start_step = 0
    if resume and Path(resume).exists():
        print(f"Resuming from {resume}")
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt.get("step", 0)

    # Training loop
    model.train()
    step = start_step
    train_iter = iter(train_loader)
    log_history = []

    pbar = tqdm(total=train_cfg["max_steps"] - start_step, desc="Training")
    while step < train_cfg["max_steps"]:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        step += 1
        pbar.update(1)
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        if step % train_cfg["eval_every"] == 0 or step == train_cfg["max_steps"]:
            val_loss, val_ppl = evaluate(model, val_loader, device)
            log = {
                "step": step,
                "train_loss": loss.item(),
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
                "lr": scheduler.get_last_lr()[0],
                "time": datetime.utcnow().isoformat(),
            }
            log_history.append(log)
            print(f"\nStep {step}: train_loss={loss.item():.4f} val_loss={val_loss:.4f} ppl={val_ppl:.2f}")

            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(log) + "\n")

        if step % train_cfg["save_every"] == 0 or step == train_cfg["max_steps"]:
            ckpt_path = ckpt_dir / f"step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "config": model_cfg.__dict__,
                    "metrics": log_history[-1] if log_history else {},
                },
                ckpt_path,
            )
            # Also save "latest"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "config": model_cfg.__dict__,
                },
                ckpt_dir / "latest.pt",
            )
            print(f"Saved checkpoint: {ckpt_path}")

    pbar.close()

    # Final experiment registry entry
    registry = {
        "run_id": run_id,
        "model_name": "jojo-mini",
        "parameters": n_params,
        "config": model_cfg.__dict__,
        "final_metrics": log_history[-1] if log_history else {},
        "checkpoint": str(ckpt_dir / "latest.pt"),
        "tokenizer": str(tok_path),
        "device": str(device),
        "notes": "Tiny experimental model trained on sample data. Replace dataset for real work.",
    }
    with open(out_dir / "experiment.json", "w") as f:
        json.dump(registry, f, indent=2)

    print(f"\nTraining complete. Artifacts in: {out_dir}")
    return out_dir


@torch.no_grad()
def evaluate(model: JojoLMHeadModel, loader: DataLoader, device: torch.device):
    model.eval()
    total_loss = 0.0
    n = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs["loss"].item()
        n += 1
    model.train()
    avg_loss = total_loss / max(n, 1)
    ppl = math.exp(min(avg_loss, 20))  # cap for numerical stability
    return avg_loss, ppl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train JOJO Mini")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train(config_path=args.config, steps=args.steps, resume=args.resume)
