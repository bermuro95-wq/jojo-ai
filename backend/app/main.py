
"""
JOJO AI — FastAPI Backend
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    chat,
    conversations,
    memories,
    models,
    health,
    documents,
    voice,
)
from app.core.config import settings
from app.core.model_artifacts import ensure_model_artifacts


app = FastAPI(
    title="JOJO AI API",
    description=(
        "Independent Conversational AI Platform — "
        "JOJO's own model inference & services"
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(chat.router, prefix="/api/v1", tags=["Chat"])
app.include_router(
    conversations.router, prefix="/api/v1", tags=["Conversations"]
)
app.include_router(memories.router, prefix="/api/v1", tags=["Memories"])
app.include_router(models.router, prefix="/api/v1", tags=["Models"])
app.include_router(
    documents.router, prefix="/api/v1", tags=["Documents"]
)
app.include_router(voice.router, prefix="/api/v1", tags=["Voice"])


@app.on_event("startup")
async def startup():
    print("JOJO AI Backend starting...")
    print(f"Environment: {settings.ENVIRONMENT}")

    ensure_model_artifacts()

    print("JOJO model artifacts are ready.")


@app.on_event("shutdown")
async def shutdown():
    print("JOJO AI Backend shutting down.")
