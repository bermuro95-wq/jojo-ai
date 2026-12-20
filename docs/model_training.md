# Model Training Guide

## Philosophy

JOJO’s primary model is trained from **random initialization**.  
We do not start from a pretrained generative LLM and fine-tune it while calling it “JOJO”.

## Quick Start (Tiny Model)

```bash
cd ai
python -m training.train --steps 100
```

This will:
1. Create a small sample dataset (replace later)
2. Train a BPE tokenizer
3. Initialize JOJO Mini with random weights
4. Run training for the requested steps
5. Save checkpoints + metrics under `ai/experiments/`

## Recommended Real Datasets (licensed)

- TinyStories (synthetic children’s stories)
- Project Gutenberg public-domain books
- Carefully licensed instructional / conversational datasets
- For Amharic / Ethiopian languages: explore publicly released corpora with clear licenses

Record for every dataset:
- Source URL
- License
- Language
- Size
- Cleaning steps
- Processing date

## Configuration

Edit or create a YAML config (example structure):

```yaml
model:
  vocab_size: 8000
  n_positions: 256
  n_embd: 256
  n_layer: 4
  n_head: 4
  n_inner: 1024

training:
  batch_size: 8
  learning_rate: 3e-4
  max_steps: 5000
  warmup_steps: 100
  grad_clip: 1.0
  eval_every: 100
  save_every: 500
  max_length: 256
```

## Checkpoints

After training you will find:
- `experiments/jojo_mini_<timestamp>/checkpoints/latest.pt`
- `experiments/jojo_mini_<timestamp>/tokenizer/`
- `experiments/jojo_mini_<timestamp>/experiment.json`
- `experiments/jojo_mini_<timestamp>/metrics.jsonl`

Point the backend to these paths via environment variables.

## Hardware Notes

- CPU is fine for the tiny experimental model
- For larger models you need GPU memory estimates before scaling
- Never run long training jobs inside web request handlers

## Evaluation

Tracked metrics:
- Training loss
- Validation loss
- Perplexity

Generation quality must be inspected manually.  
Do not overstate capabilities of a few-million-parameter model.
