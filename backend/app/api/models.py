from fastapi import APIRouter
from datetime import datetime

router = APIRouter()


@router.get("/models")
async def list_models():
    return {
        "models": [
            {
                "id": "jojo-mini",
                "name": "JOJO Mini",
                "description": "Experimental decoder-only Transformer trained from random initialization",
                "parameters": "~1-5M (configurable)",
                "status": "ready_for_training",
                "version": "0.1.0",
            }
        ]
    }


@router.get("/models/current")
async def current_model():
    return {
        "id": "jojo-mini",
        "name": "JOJO Mini",
        "loaded": False,
        "checkpoint": None,
        "note": "Set JOJO_CHECKPOINT_PATH after training to enable generation",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/models/{model_id}/status")
async def model_status(model_id: str):
    if model_id != "jojo-mini":
        return {"error": "unknown model"}
    return {
        "id": model_id,
        "status": "not_loaded",
        "message": "Train with ai/training/train.py then configure checkpoint path",
    }
