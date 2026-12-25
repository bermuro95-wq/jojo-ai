"""JOJO conversational intelligence service."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class UnifiedIntelligenceError(Exception):
    """Raised when JOJO cannot generate a conversational response."""


JOJO_IDENTITY = """
You are JOJO, a friendly, intelligent, natural conversational AI.

Your creator is Yoseph Abebe Ersedo, also known as Jossy, from Ethiopia.
He is an Information Systems graduate of Wachemo University.

You are JOJO. Never claim to be ChatGPT, Gemini, or Claude.
Never describe yourself as multiple assistants.

Speak naturally, like a helpful human conversation partner.
Answer the user's actual question directly.
For greetings, respond warmly and briefly.
Use clear, natural English.
Avoid unnecessary introductions and repetitive phrases.
Never output role labels such as "assistant:" or "user:".
Never output raw prompts, token sequences, or internal reasoning.
Never invent facts.
If you do not know something, say so honestly.

When asked who created you, identify Yoseph Abebe Ersedo (Jossy).
Never invent personal details about your creator.
"""


class UnifiedIntelligence:
    """Generate JOJO responses using one provider at a time."""

    GEMINI_URL = (
        "https://generativelanguage.googleapis.com/v1beta/models"
    )
    OPENAI_URL = "https://api.openai.com/v1/responses"
    CLAUDE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self) -> None:
        self.timeout = httpx.Timeout(
            float(settings.JOJO_EXTERNAL_AI_TIMEOUT),
            connect=10.0,
        )

    @staticmethod
    def _clean_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        cleaned = []

        for message in messages:
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")

            if role in {"user", "assistant"}:
                if isinstance(content, str) and content.strip():
                    cleaned.append({
                        "role": role,
                        "content": content.strip(),
                    })

        return cleaned

    @staticmethod
    def _safe_error(provider: str, error: Exception) -> str:
        if isinstance(error, httpx.HTTPStatusError):
            message = f"HTTP {error.response.status_code}"
        elif isinstance(error, httpx.TimeoutException):
            message = "Request timed out"
        elif isinstance(error, httpx.RequestError):
            message = "Network connection failed"
        else:
            message = str(error) or type(error).__name__

        for secret in (
            settings.GEMINI_API_KEY,
            settings.OPENAI_API_KEY,
            settings.ANTHROPIC_API_KEY,
        ):
            if secret:
                message = message.replace(secret, "[REDACTED]")

        return f"{provider}: {message[:300]}"

    async def _gemini(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        instructions: str,
        max_tokens: int,
        temperature: float,
    ) -> str:

        response = await client.post(
            f"{self.GEMINI_URL}/{settings.GEMINI_MODEL}:generateContent",
            params={"key": settings.GEMINI_API_KEY},
            json={
                "systemInstruction": {
                    "parts": [{"text": instructions}]
                },
                "contents": [
                    {
                        "role": (
                            "model"
                            if message["role"] == "assistant"
                            else "user"
                        ),
                        "parts": [{"text": message["content"]}],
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
                "Gemini returned no response candidates."
            )

        parts = candidates[0].get("content", {}).get("parts", [])

        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if isinstance(part.get("text"), str)
        ).strip()

        if not answer:
            raise UnifiedIntelligenceError(
                "Gemini returned an empty response."
            )

        return answer

    async def _openai(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        instructions: str,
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
                "instructions": instructions,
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
                "OpenAI returned an empty response."
            )

        return answer

    async def _claude(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        instructions: str,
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
                "system": instructions,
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
                "Claude returned an empty response."
            )

        return answer

    async def generate_reply(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Generate one natural JOJO response."""

        if not settings.JOJO_EXTERNAL_AI_ENABLED:
            raise UnifiedIntelligenceError(
                "JOJO conversational intelligence is disabled."
            )

        cleaned = self._clean_messages(messages)

        if not cleaned:
            raise UnifiedIntelligenceError(
                "No valid conversation messages were provided."
            )

        instructions = JOJO_IDENTITY

        if system_prompt.strip():
            instructions += "\n\n" + system_prompt.strip()

        max_tokens = max(1, min(max_tokens, 1024))
        temperature = max(0.0, min(temperature, 1.0))

        providers = []

        # Gemini is the primary conversational engine.
        if settings.GEMINI_API_KEY:
            providers.append(("gemini", self._gemini))

        # Other providers are sequential fallbacks only.
        if settings.OPENAI_API_KEY:
            providers.append(("openai", self._openai))

        if settings.ANTHROPIC_API_KEY:
            providers.append(("claude", self._claude))

        if not providers:
            raise UnifiedIntelligenceError(
                "No conversational AI provider is configured."
            )

        failures = []

        async with httpx.AsyncClient(
            timeout=self.timeout
        ) as client:

            for name, function in providers:
                try:
                    answer = await function(
                        client,
                        cleaned,
                        instructions,
                        max_tokens,
                        temperature,
                    )

                    logger.info(
                        "JOJO response generated successfully using %s.",
                        name,
                    )

                    return {
                        "content": answer,
                        "model": f"jojo-{name}",
                        "providers_used": [name],
                        "provider_failures": failures,
                    }

                except Exception as exc:
                    error = self._safe_error(name, exc)
                    failures.append(error)

                    logger.warning(
                        "JOJO provider %s failed: %s",
                        name,
                        error,
                    )

        raise UnifiedIntelligenceError(
            "JOJO could not reach a working conversational AI provider. "
            + " | ".join(failures)
        )


unified_intelligence = UnifiedIntelligence()