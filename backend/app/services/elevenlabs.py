
"""ElevenLabs speech services for JOJO AI."""

from __future__ import annotations

import logging

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)

ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1"


def _get_api_key() -> str:
    api_key = str(settings.ELEVENLABS_API_KEY or "").strip()

    if not api_key:
        raise RuntimeError("ElevenLabs API key is not configured.")

    if any(ord(char) < 32 for char in api_key):
        raise RuntimeError("ElevenLabs API key contains invalid characters.")

    return api_key


def _safe_error_message(response: httpx.Response) -> str:
    """Extract a short provider error without logging credentials."""

    try:
        data = response.json()
    except ValueError:
        return "Provider returned a non-JSON error response."

    if not isinstance(data, dict):
        return "Provider returned an unexpected error response."

    detail = data.get("detail", data)

    if isinstance(detail, dict):
        message = (
            detail.get("message")
            or detail.get("status")
            or "No additional details"
        )
    elif isinstance(detail, str):
        message = detail
    else:
        message = "No additional details"

    # Prevent multiline log injection and keep diagnostics short.
    return " ".join(str(message).split())[:500]


async def _post(
    url: str,
    *,
    headers: dict,
    json: dict | None = None,
    params: dict | None = None,
    timeout: float = 60.0,
) -> httpx.Response:
    """Make a provider request with safe error handling."""

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=headers,
                json=json,
                params=params,
            )

    except httpx.TimeoutException as exc:
        logger.error("ElevenLabs request timed out.")
        raise RuntimeError("ElevenLabs request timed out.") from exc

    except httpx.RequestError as exc:
        logger.error(
            "ElevenLabs network request failed: %s",
            type(exc).__name__,
        )
        raise RuntimeError(
            "Could not connect to ElevenLabs."
        ) from exc

    if response.is_error:
        message = _safe_error_message(response)

        logger.error(
            "ElevenLabs request failed: HTTP %s; %s",
            response.status_code,
            message,
        )

        raise RuntimeError(
            f"ElevenLabs request failed with HTTP "
            f"{response.status_code}: {message}"
        )

    return response


async def create_realtime_transcription_token() -> str:
    """Create a temporary token for browser-based live transcription."""

    url = f"{ELEVENLABS_API_URL}/single-use-token/realtime_scribe"

    headers = {
        "xi-api-key": _get_api_key(),
        "Accept": "application/json",
    }

    response = await _post(
        url,
        headers=headers,
        timeout=20.0,
    )

    try:
        data = response.json()
    except ValueError as exc:
        logger.error("ElevenLabs returned invalid token JSON.")
        raise RuntimeError(
            "ElevenLabs returned an invalid token response."
        ) from exc

    token = data.get("token") if isinstance(data, dict) else None

    if not token:
        raise RuntimeError(
            "ElevenLabs did not return a transcription token."
        )

    return token


async def generate_speech(text: str) -> bytes:
    """Generate JOJO speech audio using the configured ElevenLabs voice."""

    cleaned_text = text.strip()

    if not cleaned_text:
        raise ValueError("Text cannot be empty.")

    if len(cleaned_text) > 5000:
        raise ValueError("Text is too long for a single speech request.")

    voice_id = str(settings.ELEVENLABS_VOICE_ID or "").strip()
    model_id = str(settings.ELEVENLABS_MODEL_ID or "").strip()
    output_format = str(
        settings.ELEVENLABS_OUTPUT_FORMAT or "mp3_44100_128"
    ).strip()

    if not voice_id:
        raise RuntimeError("ElevenLabs voice ID is not configured.")

    if not model_id:
        raise RuntimeError("ElevenLabs model ID is not configured.")

    if any(char.isspace() for char in voice_id):
        raise RuntimeError("ElevenLabs voice ID contains invalid whitespace.")

    if any(char.isspace() for char in model_id):
        raise RuntimeError("ElevenLabs model ID contains invalid whitespace.")

    url = (
        f"{ELEVENLABS_API_URL}/text-to-speech/"
        f"{voice_id}/stream"
    )

    headers = {
        "xi-api-key": _get_api_key(),
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }

    params = {
        "output_format": output_format,
    }

    payload = {
        "text": cleaned_text,
        "model_id": model_id,
    }

    response = await _post(
        url,
        headers=headers,
        json=payload,
        params=params,
        timeout=60.0,
    )

    if not response.content:
        raise RuntimeError("ElevenLabs returned empty audio.")

    return response.content
