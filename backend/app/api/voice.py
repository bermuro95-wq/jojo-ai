
"""Authenticated voice endpoints for JOJO AI."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import Response

from app.core.auth import AuthenticatedUser, get_current_user
from app.services.elevenlabs import (
    create_realtime_transcription_token,
    generate_speech,
)

router = APIRouter(prefix="/voice", tags=["Voice"])


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@router.post("/token")
async def get_voice_token(
    current: AuthenticatedUser = Depends(get_current_user),
):
    """Return a temporary token for live browser transcription."""

    try:
        token = await create_realtime_transcription_token()
        return {"token": token}

    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="Could not create a voice transcription session.",
        )


@router.post("/speech")
async def create_voice_speech(
    request: SpeechRequest,
    current: AuthenticatedUser = Depends(get_current_user),
):
    """Convert JOJO's generated text into MP3 audio."""

    try:
        audio = await generate_speech(request.text)

        return Response(
            content=audio,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": 'inline; filename="jojo-response.mp3"',
                "Cache-Control": "no-store",
            },
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="Could not generate voice audio.",
        )
