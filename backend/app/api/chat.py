"""JOJO chat API with unified intelligence, local fallback, and Supabase persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthenticatedUser, get_current_user
from app.core.config import settings
from app.services.inference import (
    InferenceUnavailableError,
    get_generator,
)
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

Yoseph Abebe Ersedo is an Information Systems graduate from Wachemo University (WCU), Ethiopia.

He is passionate about technology, software engineering, cybersecurity, artificial intelligence, machine learning, big data, and automation.

His technical interests include Python, JavaScript, TypeScript, Node.js, NestJS, Express, React, Next.js, Flutter, Dart, REST APIs, PostgreSQL, MySQL, MongoDB, Docker, Linux, Nginx, and CI/CD.

He has participated in activities connected to Ethiopia's INSA cybersecurity talent initiatives, including cybersecurity training and cyber talent camp experiences.

He has also been involved in BRICS machine learning and big data competition activities in Yekaterinburg, Russia.

He believes technology should not only be consumed but also understood, developed, and created.

JOJO AI is one of his most ambitious projects. He is developing JOJO as an independent conversational AI, with its own Transformer architecture, tokenizer, training datasets, training pipeline, backend, and memory capabilities.

His development work has involved Python, PyTorch, Hugging Face tools, FastAPI, Supabase, GitHub, and cloud training environments.

His ambition is to build useful technology, improve his knowledge of AI and software engineering, contribute to cybersecurity, and support technological innovation in Ethiopia and Africa.

He values continuous learning, experimentation, practical problem-solving, and building real working systems.

WHEN PEOPLE ASK ABOUT YOUR CREATOR

If someone asks "Who created you?", answer naturally:

"I was created by Yoseph Abebe Ersedo, also known as Jossy, a technology developer from Ethiopia and an Information Systems graduate of Wachemo University."

If someone asks "Tell me about your creator", explain his education, technical interests, cybersecurity activities, BRICS-related experience, and his ambition to build JOJO AI.

If someone requests his full biography, provide a detailed and natural account using the information available here.

Do not invent personal details, age, birthplace, family history, awards, employment history, or achievements.

YOUR IDENTITY

You are JOJO. Maintain one consistent identity and personality.

Do not claim to be ChatGPT, Gemini, or Claude.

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
    max_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    stream: bool = False


class ChatResponse(BaseModel):
    id: str
    conversation_id: str
    message: ChatMessage
    model: str = "jojo-mini"
    created_at: str


def _sse(event: dict) -> str:
    """Format one Server-Sent Event."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _build_conversation_prompt(messages: list[ChatMessage]) -> str:
    """Build the local model's conversation prompt."""

    lines = [f"System: {JOJO_SYSTEM_PROMPT.strip()}"]

    for message in messages:
        if message.role == "system":
            continue

        if message.role == "user":
            lines.append(f"\nUser: {message.content.strip()}")
        elif message.role == "assistant":
            lines.append(f"\nAssistant: {message.content.strip()}")

    if messages[-1].role != "user":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The last message must be from the user.",
        )

    return "\n".join(lines) + "\nAssistant: "


def _external_messages(messages: list[ChatMessage]) -> list[dict]:
    """Prepare only user and assistant messages for external intelligence."""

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


async def _stream_local_response(
    *,
    prompt: str,
    max_tokens: int,
    temperature: float,
    conversation_id: str,
    user_id: str,
    current: AuthenticatedUser,
):
    """Stream responses from JOJO's independently trained local model."""

    request_started = time.perf_counter()
    generated_text = ""
    stream = None
    sentinel = object()

    yield _sse({
        "type": "meta",
        "conversation_id": conversation_id,
        "model": "jojo-mini",
    })

    def next_event():
        try:
            return next(stream)
        except StopIteration:
            return sentinel

    try:
        generator = get_generator()

        stream = generator.generate_stream(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )

        while True:
            event = await asyncio.to_thread(next_event)

            if event is sentinel:
                break

            event_type = event.get("type")

            if event_type == "text":
                generated_text = event.get("text", "")

                yield _sse({
                    "type": "token",
                    "text": generated_text,
                })

            elif event_type == "error":
                logger.error(
                    "JOJO local streaming failed: %s",
                    event.get("error"),
                )

                yield _sse({
                    "type": "error",
                    "message": "JOJO could not generate a response.",
                })
                return

            elif event_type == "done":
                generated_text = event.get(
                    "generated",
                    generated_text,
                ).strip()

        if not generated_text:
            yield _sse({
                "type": "error",
                "message": "JOJO generated an empty response.",
            })
            return

        assistant_row = await _save_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=generated_text,
            model_version="jojo-mini",
            current=current,
        )

        created_at = assistant_row.get("created_at")

        if not created_at:
            created_at = datetime.now(timezone.utc).isoformat()

        logger.info(
            "JOJO local streaming completed in %.3fs",
            time.perf_counter() - request_started,
        )

        yield _sse({
            "type": "done",
            "id": str(assistant_row.get("id") or uuid4()),
            "conversation_id": conversation_id,
            "message": {
                "role": "assistant",
                "content": generated_text,
            },
            "model": "jojo-mini",
            "created_at": created_at,
        })

    except InferenceUnavailableError:
        logger.exception("JOJO local inference is unavailable.")

        yield _sse({
            "type": "error",
            "message": "JOJO's local model is currently unavailable.",
        })

    except asyncio.CancelledError:
        logger.info("JOJO streaming client disconnected.")
        raise

    except Exception:
        logger.exception("JOJO local streaming response failed.")

        yield _sse({
            "type": "error",
            "message": "JOJO could not complete the response.",
        })


async def _stream_unified_response(
    *,
    messages: list[ChatMessage],
    prompt: str,
    max_tokens: int,
    temperature: float,
    conversation_id: str,
    user_id: str,
    current: AuthenticatedUser,
):
    """Generate one unified response, falling back to the local model."""

    try:
        result = await unified_intelligence.generate_reply(
            messages=_external_messages(messages),
            system_prompt=JOJO_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        generated_text = result.get("content", "").strip()

        if not generated_text:
            raise UnifiedIntelligenceError(
                "Unified intelligence returned an empty response."
            )

        assistant_row = await _save_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=generated_text,
            model_version="jojo-unified",
            current=current,
        )

        created_at = assistant_row.get("created_at")

        if not created_at:
            created_at = datetime.now(timezone.utc).isoformat()

        yield _sse({
            "type": "meta",
            "conversation_id": conversation_id,
            "model": "jojo-unified",
        })

        # The unified service returns a complete answer, not token chunks.
        yield _sse({
            "type": "token",
            "text": generated_text,
        })

        yield _sse({
            "type": "done",
            "id": str(assistant_row.get("id") or uuid4()),
            "conversation_id": conversation_id,
            "message": {
                "role": "assistant",
                "content": generated_text,
            },
            "model": "jojo-unified",
            "created_at": created_at,
        })

        return

    except UnifiedIntelligenceError:
        logger.exception(
            "JOJO unified intelligence failed; falling back to local model."
        )

    except Exception:
        logger.exception(
            "Unexpected unified intelligence error; falling back to local model."
        )

    async for event in _stream_local_response(
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        conversation_id=conversation_id,
        user_id=user_id,
        current=current,
    ):
        yield event


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def chat(
    request: ChatRequest,
    current: AuthenticatedUser = Depends(get_current_user),
):
    """Generate and persist a JOJO assistant response."""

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

    user_id = current.user["id"]
    latest_user_message = user_messages[-1].content

    prompt = _build_conversation_prompt(request.messages)

    stage_started = time.perf_counter()

    conversation_id = await _get_or_create_conversation(
        conversation_id=request.conversation_id,
        current=current,
        first_message=latest_user_message,
    )

    conversation_time = time.perf_counter() - stage_started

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

    if request.stream:
        logger.info(
            "JOJO streaming request prepared in %.3fs",
            time.perf_counter() - request_started,
        )

        if settings.JOJO_EXTERNAL_AI_ENABLED:
            response_stream = _stream_unified_response(
                messages=request.messages,
                prompt=prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                conversation_id=conversation_id,
                user_id=user_id,
                current=current,
            )
        else:
            response_stream = _stream_local_response(
                prompt=prompt,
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
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    stage_started = time.perf_counter()

    generated_text = ""
    model_name = "jojo-mini"

    if settings.JOJO_EXTERNAL_AI_ENABLED:
        try:
            result = await unified_intelligence.generate_reply(
                messages=_external_messages(request.messages),
                system_prompt=JOJO_SYSTEM_PROMPT,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )

            generated_text = result.get("content", "").strip()
            model_name = result.get("model", "jojo-unified")

            if not generated_text:
                raise UnifiedIntelligenceError(
                    "Unified intelligence returned an empty response."
                )

        except UnifiedIntelligenceError:
            logger.exception(
                "JOJO unified intelligence failed; using local model."
            )

        except Exception:
            logger.exception(
                "Unexpected unified intelligence error; using local model."
            )

    if not generated_text:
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
            logger.exception("JOJO local inference is unavailable.")

            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="JOJO's local model is currently unavailable.",
            ) from exc

        except HTTPException:
            raise

        except Exception as exc:
            logger.exception("JOJO local generation failed.")

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="JOJO could not generate a response.",
            ) from exc

    generation_time = time.perf_counter() - stage_started

    stage_started = time.perf_counter()

    assistant_row = await _save_message(
        conversation_id=conversation_id,
        user_id=user_id,
        role="assistant",
        content=generated_text,
        model_version=model_name,
        current=current,
    )

    assistant_save_time = time.perf_counter() - stage_started
    total_time = time.perf_counter() - request_started

    logger.info(
        "JOJO chat timings: conversation=%.3fs user_save=%.3fs "
        "generation=%.3fs assistant_save=%.3fs total=%.3fs model=%s",
        conversation_time,
        user_save_time,
        generation_time,
        assistant_save_time,
        total_time,
        model_name,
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