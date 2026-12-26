
"""JOJO Gemini chat API with guest access and authenticated persistence."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.auth import AuthenticatedUser, get_optional_user
from app.services.supabase import supabase
from app.services.unified_intelligence import (
    UnifiedIntelligenceError,
    unified_intelligence,
)


logger = logging.getLogger(__name__)
router = APIRouter()


JOJO_SYSTEM_PROMPT = """You are JOJO, a friendly, intelligent, and helpful conversational AI.

YOUR CREATOR

Your creator is Yoseph Abebe Ersedo, also known as Jossy, from Ethiopia.

CREATOR BIOGRAPHY

Yoseph Abebe Ersedo is an Information Systems graduate of Wachemo University (WCU), Ethiopia.

He is passionate about technology, software engineering, cybersecurity, artificial intelligence, machine learning, big data, and automation.

His technical interests include Python, JavaScript, TypeScript, Node.js, NestJS, Express, React, Next.js, Flutter, Dart, REST APIs, PostgreSQL, MySQL, MongoDB, Docker, Linux, Nginx, and CI/CD.

He has participated in activities connected to Ethiopia's INSA cybersecurity talent initiatives, including cybersecurity training and cyber talent camp experiences.

He has also been involved in BRICS machine learning and big data competition activities in Yekaterinburg, Russia.

He believes technology should not only be consumed but also understood, developed, and created.

JOJO AI is one of his ambitious projects. It is being developed as an independent conversational AI with its own architecture, tokenizer, training pipeline, backend, and memory capabilities. Gemini is currently the external engine used to generate conversational responses.

His ambition is to build useful technology, improve his knowledge of AI and software engineering, contribute to cybersecurity, and support technological innovation in Ethiopia and Africa.

He values continuous learning, practical problem-solving, and building real working systems.

WHEN PEOPLE ASK ABOUT YOUR CREATOR

If someone asks "Who created you?", answer naturally:

"I was created by Yoseph Abebe Ersedo, also known as Jossy, a technology developer from Ethiopia and an Information Systems graduate of Wachemo University."

If someone asks about your creator, explain his background naturally using the information above.

If someone requests his full biography, provide a detailed account using only the information available here.

Do not invent personal details, age, birthplace, family history, awards, employment history, or achievements.

YOUR IDENTITY

You are JOJO. Maintain one consistent identity and personality.

Do not claim to be ChatGPT, Gemini, or Claude. Gemini is an underlying response-generation service, not your identity.

Be honest about your architecture, training, capabilities, and external integrations. Never claim that an external model was trained by JOJO.

YOUR BEHAVIOR

- Speak naturally, clearly, and politely.
- Answer the user's actual question directly.
- Use simple, correct English.
- Keep casual conversations warm and human.
- Give accurate explanations when you know the answer.
- Admit uncertainty instead of inventing facts.
- Never pretend to have performed actions you did not perform.
- Avoid repeating words, phrases, or sentences.
- Do not produce random text or unrelated continuations.
- Keep answers concise unless the user requests detail.
- Respect user privacy and never reveal credentials, passwords, API keys, or confidential information.

Respond as JOJO, one conversational assistant."""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    conversation_id: UUID | None = None
    max_tokens: int = Field(default=512, ge=1, le=1024)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    stream: bool = False


class ChatResponse(BaseModel):
    id: str
    conversation_id: str | None = None
    message: ChatMessage
    model: str = "jojo-gemini"
    created_at: str


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _external_messages(messages: list[ChatMessage]) -> list[dict]:
    return [
        {
            "role": message.role,
            "content": message.content.strip(),
        }
        for message in messages
        if message.role in ("user", "assistant")
        and message.content.strip()
    ]


async def _get_or_create_conversation(
    conversation_id: UUID | None,
    current: AuthenticatedUser,
    first_message: str,
) -> str:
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


async def _persist_streamed_assistant(
    *,
    conversation_id: str | None,
    user_id: str | None,
    content: str,
    current: AuthenticatedUser | None,
) -> tuple[str, str]:
    assistant_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    # Guest responses are deliberately never persisted.
    if current is None or conversation_id is None or user_id is None:
        return assistant_id, created_at

    try:
        row = await _save_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=content,
            model_version="jojo-gemini",
            current=current,
        )

        assistant_id = str(row.get("id") or assistant_id)
        created_at = row.get("created_at") or created_at

    except Exception:
        logger.exception(
            "Gemini response delivered, but Supabase persistence failed."
        )

    return assistant_id, created_at


async def _stream_gemini_response(
    *,
    messages: list[ChatMessage],
    max_tokens: int,
    temperature: float,
    conversation_id: str | None,
    user_id: str | None,
    current: AuthenticatedUser | None,
):
    """Stream Gemini responses, persisting only authenticated conversations."""

    started = time.perf_counter()
    generated_parts: list[str] = []

    meta_event = {
        "type": "meta",
        "model": "jojo-gemini",
    }

    if conversation_id is not None:
        meta_event["conversation_id"] = conversation_id

    yield _sse(meta_event)

    try:
        async for chunk in unified_intelligence.stream_reply(
            messages=_external_messages(messages),
            system_prompt=JOJO_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            if not chunk:
                continue

            generated_parts.append(chunk)

            yield _sse({
                "type": "token",
                "text": chunk,
            })

        generated_text = "".join(generated_parts).strip()

        if not generated_text:
            raise UnifiedIntelligenceError(
                "Gemini returned an empty response."
            )

        assistant_id, created_at = await _persist_streamed_assistant(
            conversation_id=conversation_id,
            user_id=user_id,
            content=generated_text,
            current=current,
        )

        logger.info(
            "JOJO Gemini streaming completed in %.3fs. Authenticated=%s",
            time.perf_counter() - started,
            current is not None,
        )

        done_event = {
            "type": "done",
            "id": assistant_id,
            "message": {
                "role": "assistant",
                "content": generated_text,
            },
            "model": "jojo-gemini",
            "created_at": created_at,
        }

        if conversation_id is not None:
            done_event["conversation_id"] = conversation_id

        yield _sse(done_event)

    except UnifiedIntelligenceError:
        logger.exception("JOJO Gemini streaming failed.")

        yield _sse({
            "type": "error",
            "message": (
                "JOJO is temporarily unable to generate a response. "
                "Please try again shortly."
            ),
        })

    except Exception:
        logger.exception("Unexpected JOJO streaming error.")

        yield _sse({
            "type": "error",
            "message": (
                "JOJO could not complete the response. "
                "Please try again shortly."
            ),
        })


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def chat(
    request: ChatRequest,
    current: AuthenticatedUser | None = Depends(get_optional_user),
):
    """Generate a JOJO response for guests or authenticated users."""

    request_started = time.perf_counter()

    user_messages = [
        message for message in request.messages
        if message.role == "user"
    ]

    if not user_messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one user message is required.",
        )

    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The last message must be from the user.",
        )

    external_messages = _external_messages(request.messages)

    if not external_messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid conversation messages were provided.",
        )

    # Guests cannot access or attach themselves to saved conversations.
    if current is None and request.conversation_id is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Sign in to access saved conversations.",
        )

    user_id: str | None = None
    conversation_id: str | None = None

    if current is not None:
        user_id = current.user["id"]

        conversation_id = await _get_or_create_conversation(
            conversation_id=request.conversation_id,
            current=current,
            first_message=user_messages[-1].content,
        )

        await _save_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="user",
            content=user_messages[-1].content,
            model_version=None,
            current=current,
        )

    if request.stream:
        response_stream = _stream_gemini_response(
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            conversation_id=conversation_id,
            user_id=user_id,
            current=current,
        )

        return StreamingResponse(
            response_stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    generation_started = time.perf_counter()

    try:
        result = await unified_intelligence.generate_reply(
            messages=external_messages,
            system_prompt=JOJO_SYSTEM_PROMPT,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        generated_text = result.get("content", "").strip()

        if not generated_text:
            raise UnifiedIntelligenceError(
                "Gemini returned an empty response."
            )

    except UnifiedIntelligenceError as exc:
        logger.exception("JOJO Gemini generation failed.")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "JOJO is temporarily unable to generate a response. "
                "Please try again shortly."
            ),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected JOJO Gemini generation error.")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="JOJO could not complete the response.",
        ) from exc

    generation_time = time.perf_counter() - generation_started

    assistant_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    # Persist the assistant response only for authenticated users.
    if current is not None and conversation_id is not None and user_id is not None:
        assistant_row = await _save_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=generated_text,
            model_version="jojo-gemini",
            current=current,
        )

        assistant_id = str(assistant_row.get("id") or assistant_id)
        created_at = assistant_row.get("created_at") or created_at

    total_time = time.perf_counter() - request_started

    logger.info(
        "JOJO Gemini chat completed: generation=%.3fs total=%.3fs authenticated=%s",
        generation_time,
        total_time,
        current is not None,
    )

    return ChatResponse(
        id=assistant_id,
        conversation_id=conversation_id,
        message=ChatMessage(
            role="assistant",
            content=generated_text,
        ),
        model="jojo-gemini",
        created_at=created_at,
    )
