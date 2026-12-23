
"""JOJO chat API with authenticated Supabase persistence."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthenticatedUser, get_current_user
from app.services.inference import (
    InferenceUnavailableError,
    get_generator,
)
from app.services.supabase import supabase


logger = logging.getLogger(__name__)

router = APIRouter()


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    conversation_id: UUID | None = None
    max_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    stream: bool = False


class ChatResponse(BaseModel):
    id: str
    conversation_id: str
    message: ChatMessage
    model: str = "jojo-mini"
    created_at: str


def _build_conversation_prompt(messages: list[ChatMessage]) -> str:
    """Build a prompt matching JOJO's conversation-training format."""

    lines: list[str] = []

    for message in messages:
        if message.role == "system":
            continue

        if message.role == "user":
            lines.append(f"\nUser: {message.content}")
        elif message.role == "assistant":
            lines.append(f"\nAssistant: {message.content}")

    if not lines or messages[-1].role != "user":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The last message must be from the user.",
        )

    return "".join(lines) + "\nAssistant: "


async def _get_or_create_conversation(
    conversation_id: UUID | None,
    current: AuthenticatedUser,
    first_message: str,
) -> str:
    """Verify conversation ownership or create a new conversation."""

    user_id = current.user["id"]

    if conversation_id is not None:
        rows = await supabase.request(
            method="GET",
            table="conversations",
            access_token=current.access_token,
            params={
                "id": f"eq.{conversation_id}",
                "user_id": f"eq.{user_id}",
                "select": "id",
                "limit": "1",
            },
        )

        if not rows:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )

        return str(rows[0]["id"])

    title = " ".join(first_message.split())[:60] or "New conversation"

    rows = await supabase.request(
        method="POST",
        table="conversations",
        access_token=current.access_token,
        json_body={
            "user_id": user_id,
            "title": title,
        },
        prefer="return=representation",
    )

    if not rows:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not create conversation.",
        )

    return str(rows[0]["id"])


async def _save_message(
    *,
    conversation_id: str,
    user_id: str,
    role: Literal["user", "assistant"],
    content: str,
    model_version: str | None,
    current: AuthenticatedUser,
) -> dict:
    """Persist a message using the authenticated Supabase session."""

    rows = await supabase.request(
        method="POST",
        table="messages",
        access_token=current.access_token,
        json_body={
            "conversation_id": conversation_id,
            "user_id": user_id,
            "role": role,
            "content": content,
            "model_version": model_version,
        },
        prefer="return=representation",
    )

    if not rows:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not save {role} message.",
        )

    return rows[0]


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def chat(
    request: ChatRequest,
    current: AuthenticatedUser = Depends(get_current_user),
) -> ChatResponse:
    """Generate and persist a JOJO assistant response."""

    request_started = time.perf_counter()

    if request.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming is not supported yet.",
        )

    user_messages = [
        message for message in request.messages
        if message.role == "user"
    ]

    if not user_messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one user message is required.",
        )

    user_id = current.user["id"]
    latest_user_message = user_messages[-1].content

    prompt = _build_conversation_prompt(request.messages)

    # Verify or create the conversation.
    stage_started = time.perf_counter()

    conversation_id = await _get_or_create_conversation(
        conversation_id=request.conversation_id,
        current=current,
        first_message=latest_user_message,
    )

    conversation_time = time.perf_counter() - stage_started

    # Save the latest user message.
    stage_started = time.perf_counter()

    await _save_message(
        conversation_id=conversation_id,
        user_id=user_id,
        role="user",
        content=latest_user_message,
        model_version=None,
        current=current,
    )

    user_save_time = time.perf_counter() - stage_started

    # Generate the assistant response without blocking the API event loop.
    stage_started = time.perf_counter()

    try:
        generator = get_generator()

        result = await run_in_threadpool(
            generator.generate,
            prompt=prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        generated_text = result.get("generated", "").strip()
        model_name = result.get("model", "jojo-mini")

        if not generated_text:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="JOJO generated an empty response.",
            )

    except InferenceUnavailableError as exc:
        logger.exception("JOJO inference is unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("JOJO generation failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JOJO could not generate a response.",
        ) from exc

    generation_time = time.perf_counter() - stage_started

    # Save the assistant response.
    stage_started = time.perf_counter()

    assistant_row = await _save_message(
        conversation_id=conversation_id,
        user_id=user_id,
        role="assistant",
        content=generated_text,
        model_version="jojo-mini",
        current=current,
    )

    assistant_save_time = time.perf_counter() - stage_started

    total_time = time.perf_counter() - request_started

    logger.info(
        "JOJO chat timings: conversation=%.3fs user_save=%.3fs "
        "generation=%.3fs assistant_save=%.3fs total=%.3fs",
        conversation_time,
        user_save_time,
        generation_time,
        assistant_save_time,
        total_time,
    )

    created_at = assistant_row.get("created_at")

    if not created_at:
        created_at = datetime.now(timezone.utc).isoformat()

    return ChatResponse(
        id=str(assistant_row.get("id") or uuid4()),
        conversation_id=conversation_id,
        message=ChatMessage(
            role="assistant",
            content=generated_text,
        ),
        model=model_name,
        created_at=created_at,
    )
