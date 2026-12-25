
"""JOJO Gemini-only conversational intelligence service with streaming."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class UnifiedIntelligenceError(Exception):
    """Raised when Gemini cannot generate a JOJO response."""


JOJO_IDENTITY = """
You are JOJO, a friendly, intelligent, natural conversational AI.

Your creator is Yoseph Abebe Ersedo, also known as Jossy, from Ethiopia.
He is an Information Systems graduate of Wachemo University.

You are JOJO. Never claim to be ChatGPT, Gemini, or another AI assistant.
Gemini is your underlying response engine, not your public identity.

Speak naturally, clearly, and directly.
For greetings, respond warmly and briefly.
Avoid unnecessary introductions and repetitive phrases.
Never output role labels, raw prompts, token sequences, or internal reasoning.
Never invent facts. If you do not know something, say so honestly.

When asked who created you, identify Yoseph Abebe Ersedo (Jossy).
Never invent personal details about your creator.
"""


class UnifiedIntelligence:
    """Generate all JOJO responses using Gemini only."""

    GEMINI_URL = (
        "https://generativelanguage.googleapis.com/v1beta/models"
    )

    def __init__(self) -> None:
        self.timeout = httpx.Timeout(
            float(settings.JOJO_EXTERNAL_AI_TIMEOUT),
            connect=10.0,
        )

    @staticmethod
    def _clean_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []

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

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        instructions = JOJO_IDENTITY

        if system_prompt.strip():
            instructions += "\n\n" + system_prompt.strip()

        cleaned = self._clean_messages(messages)

        if not cleaned:
            raise UnifiedIntelligenceError(
                "No valid conversation messages were provided."
            )

        return {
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
                for message in cleaned
            ],
            "generationConfig": {
                "maxOutputTokens": max(1, min(max_tokens, 512)),
                "temperature": max(0.0, min(temperature, 1.0)),
            },
        }

    def _require_api_key(self) -> str:
        api_key = settings.GEMINI_API_KEY

        if not api_key:
            raise UnifiedIntelligenceError(
                "JOJO Gemini service is not configured."
            )

        return api_key

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates", [])

        if not candidates:
            return ""

        parts = candidates[0].get(
            "content", {}
        ).get("parts", [])

        return "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part.get("text"), str)
        )

    async def generate_reply(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Generate a complete response exclusively through Gemini."""

        api_key = self._require_api_key()

        payload = self._build_payload(
            messages,
            system_prompt,
            max_tokens,
            temperature,
        )

        url = (
            f"{self.GEMINI_URL}/"
            f"{settings.GEMINI_MODEL}:generateContent"
        )

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:
                response = await client.post(
                    url,
                    params={"key": api_key},
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

            answer = self._extract_text(data).strip()

            if not answer:
                raise UnifiedIntelligenceError(
                    "Gemini returned an empty response."
                )

            logger.info(
                "JOJO response generated successfully using Gemini."
            )

            return {
                "content": answer,
                "model": "jojo-gemini",
                "providers_used": ["gemini"],
                "provider_failures": [],
            }

        except UnifiedIntelligenceError:
            raise

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Gemini HTTP error: %s",
                exc.response.status_code,
            )
            raise UnifiedIntelligenceError(
                f"Gemini request failed with HTTP "
                f"{exc.response.status_code}."
            ) from exc

        except httpx.TimeoutException as exc:
            logger.error("Gemini request timed out.")
            raise UnifiedIntelligenceError(
                "Gemini response timed out. Please try again."
            ) from exc

        except httpx.RequestError as exc:
            logger.error(
                "Gemini network error: %s",
                type(exc).__name__,
            )
            raise UnifiedIntelligenceError(
                "Unable to connect to Gemini. Please try again."
            ) from exc

    async def stream_reply(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        """Stream generated text chunks directly from Gemini."""

        api_key = self._require_api_key()

        payload = self._build_payload(
            messages,
            system_prompt,
            max_tokens,
            temperature,
        )

        url = (
            f"{self.GEMINI_URL}/"
            f"{settings.GEMINI_MODEL}:streamGenerateContent"
        )

        received_text = False

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:
                async with client.stream(
                    "POST",
                    url,
                    params={
                        "alt": "sse",
                        "key": api_key,
                    },
                    json=payload,
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue

                        raw_data = line[5:].strip()

                        if not raw_data:
                            continue

                        try:
                            data = json.loads(raw_data)
                        except json.JSONDecodeError:
                            logger.warning(
                                "Ignoring malformed Gemini stream event."
                            )
                            continue

                        chunk = self._extract_text(data)

                        if chunk:
                            received_text = True
                            yield chunk

            if not received_text:
                raise UnifiedIntelligenceError(
                    "Gemini returned an empty streaming response."
                )

            logger.info(
                "JOJO Gemini streaming completed successfully."
            )

        except UnifiedIntelligenceError:
            raise

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Gemini streaming HTTP error: %s",
                exc.response.status_code,
            )
            raise UnifiedIntelligenceError(
                f"Gemini streaming failed with HTTP "
                f"{exc.response.status_code}."
            ) from exc

        except httpx.TimeoutException as exc:
            logger.error("Gemini streaming timed out.")
            raise UnifiedIntelligenceError(
                "Gemini streaming timed out. Please try again."
            ) from exc

        except httpx.RequestError as exc:
            logger.error(
                "Gemini streaming network error: %s",
                type(exc).__name__,
            )
            raise UnifiedIntelligenceError(
                "Unable to connect to Gemini. Please try again."
            ) from exc


unified_intelligence = UnifiedIntelligence()
