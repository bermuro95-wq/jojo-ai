from fastapi import APIRouter
from datetime import datetime

router = APIRouter()


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "jojo-ai-backend",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/ready")
async def ready():
    # Later: check DB, model loaded, etc.
    return {
        "status": "ready",
        "model_loaded": False,  # updated when inference service is connected
        "database": "not_configured",
    }
