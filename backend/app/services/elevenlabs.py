
"""ElevenLabs speech services for JOJO AI."""

from __future__ import annotations

import httpx

from app.core.config import settings


ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1"


def _get_api_key() -> str:
    api_key = settings.ELEVENLABS_API_KEY.strip()

    if not api_key:
        raise RuntimeError("ElevenLabs API key is not configured.")

    return api_key


async def create_realtime_transcription_token() -> str:
    """Create a temporary token for browser-based live transcription."""

    url = f"{ELEVENLABS_API_URL}/single-use-token/realtime_scribe"

    headers = {
        "xi-api-key": _get_api_key(),
        "Accept": "application/json",
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(url, headers=headers)

    if response.is_error:
        raise RuntimeError(
            f"ElevenLabs token request failed with status {response.status_code}."
        )

    data = response.json()
    token = data.get("token")

    if not token:
        raise RuntimeError("ElevenLabs did not return a transcription token.")

    return token


async def generate_speech(text: str) -> bytes:
    """Generate JOJO speech audio using the configured ElevenLabs voice."""

    cleaned_text = text.strip()

    if not cleaned_text:
        raise ValueError("Text cannot be empty.")

    if len(cleaned_text) > 5000:
        raise ValueError("Text is too long for a single speech request.")

    voice_id = settings.ELEVENLABS_VOICE_ID.strip()

    if not voice_id:
        raise RuntimeError("ElevenLabs voice ID is not configured.")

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
        "output_format": settings.ELEVENLABS_OUTPUT_FORMAT,
    }

    payload = {
        "text": cleaned_text,
        "model_id": settings.ELEVENLABS_MODEL_ID,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            url,
            headers=headers,
            params=params,
            json=payload,
        )

    if response.is_error:
        raise RuntimeError(
            f"ElevenLabs speech request failed with status {response.status_code}."
        )

    if not response.content:
        raise RuntimeError("ElevenLabs returned empty audio.")

    return response.content
