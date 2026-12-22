
"""JOJO model status and metadata API."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.services.inference import (
    get_generator,
    InferenceUnavailableError,
)

router = APIRouter()


def _model_information():
    generator = get_generator()

    checkpoint = generator._resolve_path(
        __import__("app.core.config", fromlist=["settings"]).settings.JOJO_CHECKPOINT_PATH
    )

    tokenizer_path = generator._resolve_path(
        __import__("app.core.config", fromlist=["settings"]).settings.JOJO_TOKENIZER_PATH
    )

    checkpoint_exists = checkpoint.is_file()
    tokenizer_exists = (tokenizer_path / "tokenizer.json").is_file()

    loaded = generator.model is not None and generator.tokenizer is not None

    if loaded:
        status = "loaded"
    elif checkpoint_exists and tokenizer_exists:
        status = "available"
    else:
        status = "not_trained"

    parameters = None

    if loaded:
        parameters = sum(
            parameter.numel()
            for parameter in generator.model.parameters()
        )

    return {
        "id": "jojo-mini",
        "name": "JOJO Mini",
        "description": (
            "Independent decoder-only Transformer implemented "
            "with PyTorch."
        ),
        "version": "0.1.0",
        "status": status,
        "loaded": loaded,
        "checkpoint_exists": checkpoint_exists,
        "tokenizer_exists": tokenizer_exists,
        "checkpoint": str(checkpoint) if checkpoint_exists else None,
        "tokenizer_path": str(tokenizer_path) if tokenizer_exists else None,
        "parameters": parameters,
        "device": str(generator.device),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/models")
async def list_models():
    """Return the actual available JOJO model information."""

    return {
        "models": [_model_information()]
    }


@router.get("/models/current")
async def current_model():
    """Return the current JOJO model status."""

    return _model_information()


@router.get("/models/{model_id}/status")
async def model_status(model_id: str):
    """Return the status of a specific model."""

    if model_id != "jojo-mini":
        raise HTTPException(
            status_code=404,
            detail="Unknown model.",
        )

    return _model_information()


@router.post("/models/current/load")
async def load_current_model():
    """Attempt to load JOJO's trained checkpoint and tokenizer."""

    generator = get_generator()

    try:
        generator.load()
    except InferenceUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    return _model_information()
