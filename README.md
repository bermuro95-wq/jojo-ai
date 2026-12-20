# JOJO AI

**Independent Conversational Artificial Intelligence Platform**

> BUILD. TRAIN. TEST. IMPROVE. DEPLOY.

JOJO is an independent AI assistant with its own language model trained from random initialization, persistent memory, voice capabilities, and multilingual ambitions (English + Ethiopian languages).

This repository contains the complete MVP foundation:

- Custom decoder-only Transformer (JOJO Mini) implemented from scratch in PyTorch
- Trainable BPE tokenizer
- Full training + evaluation + inference pipeline
- FastAPI backend with conversation, memory, and model endpoints
- Next.js + Tailwind frontend scaffold
- Supabase-ready PostgreSQL schema + RLS policies
- Documentation and reproducible setup

**Important**: The model is intentionally small (~2–5M parameters) so it can run and train on modest hardware. It is **not** claimed to be ChatGPT-level. It demonstrates a real independent training and inference loop.

---

## Quick Start

### 1. Backend + AI (Python)

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Optional: train a tiny model (CPU-friendly)
cd ../ai
python -m training.train --config configs/tiny.yaml --steps 50

# Start API
cd ../backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

### 3. Environment

Copy `.env.example` files and fill in Supabase / other keys when ready.

---

## Project Structure

```
jojo-ai/
├── ai/                     # Independent model, tokenizer, training, inference
│   ├── architecture/       # Decoder-only Transformer
│   ├── tokenizer/          # BPE tokenizer
│   ├── training/           # Full training engine
│   ├── inference/          # Checkpoint loading + generation
│   ├── evaluation/
│   ├── experiments/
│   └── datasets/
├── backend/                # FastAPI application
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── services/
│   │   ├── models/
│   │   └── schemas/
│   └── tests/
├── frontend/               # Next.js + React + Tailwind
├── database/
│   ├── migrations/
│   └── policies/
├── docs/
├── scripts/
└── README.md
```

---

## Model Philosophy

- Weights start from **random initialization**
- No third-party generative LLM is used as the core intelligence
- Training data must be properly licensed
- Memory is separate from model weights
- Future larger JOJO models can replace the current checkpoint via the adapter interface

---

## Documentation

- [Architecture](docs/architecture.md)
- [Model Training](docs/model_training.md)
- [Deployment](docs/deployment.md)
- [Security](docs/security.md)
- [Roadmap](docs/roadmap.md)
- [API](http://localhost:8000/docs) (when backend is running)

---

## License

MIT (code). Model weights and datasets follow their respective licenses.

---

**JOJO AI** — Building Intelligence. Creating Conversations.
