"""JOJO AI backend health and readiness checks."""

import logging
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter

from app.core.config import settings
from app.services.inference import get_generator

logger = logging.getLogger(__name__)

router = APIRouter()


def _model_status():
    """Inspect actual model artifacts and memory state."""

    generator = get_generator()

    checkpoint = generator._resolve_path(
        settings.JOJO_CHECKPOINT_PATH
    )

    tokenizer_path = generator._resolve_path(
        settings.JOJO_TOKENIZER_PATH
    )

    return {
        "checkpoint_exists": checkpoint.is_file(),
        "tokenizer_exists": (
            tokenizer_path / "tokenizer.json"
        ).is_file(),
        "loaded": (
            generator.model is not None
            and generator.tokenizer is not None
        ),
        "device": str(generator.device),
    }


async def _check_supabase():
    """Check Supabase Auth API reachability safely."""

    if not settings.SUPABASE_URL or not settings.SUPABASE_ANON_KEY:
        return {
            "configured": False,
            "reachable": False,
            "status": "not_configured",
        }

    url = (
        settings.SUPABASE_URL.rstrip("/")
        + "/auth/v1/health"
    )

    headers = {
        "apikey": settings.SUPABASE_ANON_KEY,
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                url,
                headers=headers,
            )

        reachable = 200 <= response.status_code < 300

        if not reachable:
            logger.error(
                "Supabase Auth health check returned HTTP %s.",
                response.status_code,
            )

        return {
            "configured": True,
            "reachable": reachable,
            "status": (
                "reachable" if reachable
                else "unavailable"
            ),
            "http_status": response.status_code,
        }

    except httpx.TimeoutException as exc:
        logger.exception(
            "Supabase Auth health check timed out (%s).",
            type(exc).__name__,
        )
        return {
            "configured": True,
            "reachable": False,
            "status": "timeout",
        }

    except httpx.RequestError as exc:
        logger.exception(
            "Supabase Auth connection failed (%s).",
            type(exc).__name__,
        )
        return {
            "configured": True,
            "reachable": False,
            "status": "connection_error",
        }


@router.get("/health")
async def health():
    """Report whether the backend process is responding."""

    return {
        "status": "ok",
        "service": "jojo-ai-backend",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/ready")
async def ready():
    """Report actual backend dependencies and model readiness."""

    supabase_status = await _check_supabase()
    model = _model_status()

    model_artifacts_available = (
        model["checkpoint_exists"]
        and model["tokenizer_exists"]
    )

    ready_status = (
        supabase_status["reachable"]
        and model_artifacts_available
    )

    return {
        "status": "ready" if ready_status else "not_ready",
        "service": "jojo-ai-backend",
        "supabase": supabase_status,
        "model": model,
        "checks": {
            "backend": "ok",
            "supabase_api": (
                "ok" if supabase_status["reachable"]
                else "failed"
            ),
            "model_artifacts": (
                "ok" if model_artifacts_available
                else "missing"
            ),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
