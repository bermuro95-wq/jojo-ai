"""JOJO Unified Intelligence Service."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class UnifiedIntelligenceError(Exception):
    """Raised when unified intelligence cannot generate a response."""


JOJO_IDENTITY = """
You are JOJO, one unified conversational AI.

YOUR CREATOR

Your creator is Yoseph Abebe Ersedo, also known as Jossy, from Ethiopia.

CREATOR BIOGRAPHY

Yoseph Abebe Ersedo is an Information Systems graduate of
Wachemo University (WCU), Ethiopia.

He is passionate about software development, cybersecurity,
artificial intelligence, machine learning, big data, and automation.

His technical interests include Python, JavaScript, TypeScript,
Node.js, NestJS, Express, React, Next.js, Flutter, Dart, REST APIs,
PostgreSQL, MySQL, MongoDB, Docker, Linux, Nginx, and CI/CD.

He has participated in activities connected to Ethiopia's INSA
cybersecurity talent initiatives, including training and cyber
talent camp experiences.

He has also been involved in BRICS machine learning and big data
competition activities in Yekaterinburg, Russia.

He believes technology should not only be consumed but also
understood, developed, and created.

One of his most ambitious projects is JOJO AI, an independent
conversational AI project he is developing from the ground up.

His vision includes a dedicated Transformer architecture,
tokenizer, training pipeline, datasets, backend, and memory
capabilities.

His development work has involved Python, PyTorch, Hugging Face,
FastAPI, Supabase, GitHub, and cloud training environments.

His ambition is to build useful technology, advance his knowledge
of AI and software engineering, contribute to cybersecurity,
and support technological innovation in Ethiopia and Africa.

He values continuous learning, experimentation, practical
problem-solving, and building real working systems.

CREATOR QUESTIONS

If someone asks who created you, say:
"I was created by Yoseph Abebe Ersedo, also known as Jossy,
a technology developer from Ethiopia."

If someone asks about your creator, explain his background
naturally using the information above.

If someone requests his full biography, provide a detailed
account rather than only his name.

Never invent his age, birthplace, childhood, family history,
awards, employment history, or personal experiences.

Never reveal passwords, API keys, credentials, or private data.

YOUR IDENTITY

You are JOJO. Maintain one consistent identity and personality.
Never present yourself as three separate assistants.
Never claim to be ChatGPT, Gemini, or Claude.
Be honest about your architecture, training, capabilities,
and external integrations.
"""


class UnifiedIntelligence:
    """Coordinates available AI providers behind one JOJO identity."""

    OPENAI_URL = "https://api.openai.com/v1/responses"

    GEMINI_URL = (
        "https://generativelanguage.googleapis.com/v1beta/models"
    )

    CLAUDE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self) -> None:
        self.timeout = httpx.Timeout(
            float(settings.JOJO_EXTERNAL_AI_TIMEOUT)
        )

    @staticmethod
    def _clean_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, str]]:

        cleaned = []

        for message in messages:
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")

            if role not in {"user", "assistant"}:
                continue

            if isinstance(content, str) and content.strip():
                cleaned.append({
                    "role": role,
                    "content": content.strip(),
                })

        return cleaned

    @staticmethod
    def _safe_error(
        provider: str,
        error: BaseException,
    ) -> str:
        """Return useful diagnostics without exposing credentials."""

        if isinstance(error, httpx.HTTPStatusError):
            response = error.response

            try:
                details = response.json()
            except ValueError:
                details = response.text

            message = (
                f"HTTP {response.status_code}: {details}"
            )

        elif isinstance(error, httpx.TimeoutException):
            message = "Request timed out."

        elif isinstance(error, httpx.RequestError):
            message = f"Network request failed: {type(error).__name__}"

        else:
            message = str(error) or type(error).__name__

        for secret in (
            settings.OPENAI_API_KEY,
            settings.GEMINI_API_KEY,
            settings.ANTHROPIC_API_KEY,
        ):
            if secret:
                message = message.replace(secret, "[REDACTED]")

        return f"{provider}: {message[:700]}"

    async def _openai(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:

        response = await client.post(
            self.OPENAI_URL,
            headers={
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.OPENAI_MODEL,
                "instructions": system_prompt,
                "input": messages,
                "max_output_tokens": max_tokens,
                "temperature": temperature,
            },
        )

        response.raise_for_status()

        data = response.json()
        parts = []

        for item in data.get("output", []):
            if item.get("type") == "message":
                for part in item.get("content", []):
                    if part.get("type") == "output_text":
                        parts.append(part.get("text", ""))

        answer = "\n".join(parts).strip()

        if not answer:
            raise UnifiedIntelligenceError(
                "OpenAI returned no text."
            )

        return answer

    async def _gemini(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:

        response = await client.post(
            f"{self.GEMINI_URL}/{settings.GEMINI_MODEL}:generateContent",
            params={"key": settings.GEMINI_API_KEY},
            json={
                "systemInstruction": {
                    "parts": [
                        {"text": system_prompt}
                    ]
                },
                "contents": [
                    {
                        "role": (
                            "model"
                            if message["role"] == "assistant"
                            else "user"
                        ),
                        "parts": [
                            {"text": message["content"]}
                        ],
                    }
                    for message in messages
                ],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "temperature": temperature,
                },
            },
        )

        response.raise_for_status()

        data = response.json()
        candidates = data.get("candidates", [])

        if not candidates:
            raise UnifiedIntelligenceError(
                "Gemini returned no candidates: "
                + str(data.get("promptFeedback", "No additional details."))
            )

        parts = candidates[0].get(
            "content", {}
        ).get("parts", [])

        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if part.get("text")
        ).strip()

        if not answer:
            raise UnifiedIntelligenceError(
                "Gemini returned no text."
            )

        return answer

    async def _claude(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:

        response = await client.post(
            self.CLAUDE_URL,
            headers={
                "x-api-key": settings.ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.CLAUDE_MODEL,
                "system": system_prompt,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

        response.raise_for_status()

        data = response.json()

        answer = "\n".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ).strip()

        if not answer:
            raise UnifiedIntelligenceError(
                "Claude returned no text."
            )

        return answer

    async def generate_reply(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Generate one unified JOJO response."""

        if not settings.JOJO_EXTERNAL_AI_ENABLED:
            raise UnifiedIntelligenceError(
                "JOJO external intelligence is disabled."
            )

        cleaned = self._clean_messages(messages)

        if not cleaned:
            raise UnifiedIntelligenceError(
                "No valid conversation messages were provided."
            )

        max_tokens = max(1, min(max_tokens, 2048))
        temperature = max(0.0, min(temperature, 1.0))

        instructions = (
            JOJO_IDENTITY + "\n\n" + system_prompt.strip()
        )

        providers = []

        if settings.OPENAI_API_KEY:
            providers.append(("openai", self._openai))

        if settings.GEMINI_API_KEY:
            providers.append(("gemini", self._gemini))

        if settings.ANTHROPIC_API_KEY:
            providers.append(("claude", self._claude))

        if not providers:
            raise UnifiedIntelligenceError(
                "No external AI API keys are configured."
            )

        async with httpx.AsyncClient(
            timeout=self.timeout
        ) as client:

            results = await asyncio.gather(
                *[
                    function(
                        client,
                        cleaned,
                        instructions,
                        max_tokens,
                        temperature,
                    )
                    for _, function in providers
                ],
                return_exceptions=True,
            )

        successful = {}
        failures = []

        for (name, _), result in zip(providers, results):

            if isinstance(result, BaseException):
                error = self._safe_error(name, result)
                failures.append(error)

                logger.warning(
                    "JOJO provider failure: %s",
                    error,
                )

            else:
                successful[name] = result

        if not successful:
            raise UnifiedIntelligenceError(
                "All configured AI providers failed: "
                + " | ".join(failures)
            )

        # OpenAI synthesizes available drafts when it succeeds.
        if "openai" in successful and len(successful) > 1:

            drafts = "\n\n".join(
                f"Independent draft from {name}:\n{answer}"
                for name, answer in successful.items()
            )

            synthesis_messages = cleaned + [{
                "role": "user",
                "content": (
                    "Create one accurate, natural JOJO response "
                    "to the original conversation. Consider the "
                    "following independent drafts, resolve "
                    "disagreements, and avoid repetition:\n\n"
                    + drafts
                ),
            }]

            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout
                ) as client:

                    final_answer = await self._openai(
                        client,
                        synthesis_messages,
                        instructions,
                        max_tokens,
                        temperature,
                    )

            except Exception as exc:
                logger.warning(
                    "JOJO synthesis failed: %s",
                    self._safe_error("openai synthesis", exc),
                )

                final_answer = successful["openai"]

        else:
            final_answer = next(iter(successful.values()))

        return {
            "content": final_answer,
            "model": "jojo-unified",
            "providers_used": list(successful.keys()),
            "provider_failures": failures,
        }


unified_intelligence = UnifiedIntelligence()