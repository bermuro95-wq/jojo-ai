# Deployment Guide

## Recommended Stack

| Component   | Service          |
|-------------|------------------|
| Frontend    | Vercel           |
| Backend     | Render / dedicated server |
| Database    | Supabase         |
| Model host  | Same backend or separate GPU instance |

## Backend

1. Create a Render Web Service (or Docker on a VPS)
2. Set environment variables from `.env.example`
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Health check path: `/health`

## Frontend

1. Connect the `frontend/` folder to Vercel
2. Set `NEXT_PUBLIC_API_URL` to the backend URL
3. Deploy

## Database

1. Create a Supabase project
2. Run `database/migrations/001_initial.sql`
3. Run `database/policies/rls.sql`
4. Copy project URL + keys into backend environment (service role only on server)

## Model Artifacts

- Do **not** commit large checkpoints to Git
- Store checkpoints in object storage or on the inference server
- Update `JOJO_CHECKPOINT_PATH` and `JOJO_TOKENIZER_PATH`

## CORS

Ensure the backend `CORS_ORIGINS` includes your Vercel domain.

## Secrets

Never put `SUPABASE_SERVICE_ROLE_KEY` or any private key in frontend environment variables.
