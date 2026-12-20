# JOJO AI Architecture

## Overview

JOJO is designed as an independent AI platform. The core intelligence is a decoder-only Transformer trained from random initialization. External LLMs are never used as the hidden foundation of generation.

## Components

### 1. JOJO Mini (Language Model)
- Location: `ai/architecture/`
- Type: Decoder-only Transformer
- Features: token + positional embeddings, causal multi-head attention, FFN, LayerNorm, residual connections, LM head
- Weights: randomly initialized
- Size: configurable (default tiny ~1–5 M parameters for experimentation)

### 2. Tokenizer
- Location: `ai/tokenizer/`
- BPE trained with Hugging Face `tokenizers`
- Special tokens: PAD, UNK, BOS, EOS, SEP, MASK
- Save / load of vocabulary and config

### 3. Training Engine
- Location: `ai/training/`
- Dataset cleaning, train/val split, batching
- AdamW, gradient clipping, cosine LR with warmup
- Checkpoint save & resume
- Metrics: loss, perplexity
- Experiment registry JSON

### 4. Inference
- Location: `ai/inference/`
- Loads JOJO checkpoints only
- Configurable temperature, top-k, top-p
- Reports model identity and version

### 5. Backend (FastAPI)
- Chat, conversations, memories, documents, model status
- Health / readiness endpoints
- Ready for Supabase Auth + PostgreSQL

### 6. Frontend (Next.js)
- Modern chat UI scaffold
- Dark / light themes planned
- Voice placeholders

### 7. Database
- PostgreSQL via Supabase
- Tables for profiles, conversations, messages, memories, documents, model versions
- Row Level Security enforced

## Data Flow (Chat)

1. User sends message via frontend
2. Backend receives `/api/v1/chat`
3. (Future) Relevant memories retrieved via embeddings
4. Prompt constructed and passed to JOJO inference service
5. JOJO generates tokens from its own checkpoint
6. Response stored and returned
7. Optional memory extraction

## Separation of Concerns

| Concern              | Storage / Component      |
|----------------------|--------------------------|
| Model weights        | Checkpoint files         |
| Conversation history | `messages` table         |
| Long-term memory     | `user_memories` table    |
| User profile         | `profiles` table         |
| Retrieved knowledge  | RAG (documents) — labeled as external |

## Security Notes

- Service-role keys never leave the backend
- RLS isolates every user’s data
- Input validation on all endpoints
- Rate limiting planned
