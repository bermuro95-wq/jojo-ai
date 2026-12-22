
import logging

import httpx
from fastapi import HTTPException

from app.core.config import settings


logger = logging.getLogger(__name__)


class SupabaseService:
    def __init__(self):
        self.base_url = settings.SUPABASE_URL.rstrip("/")
        self.api_key = settings.SUPABASE_ANON_KEY

    def validate_configuration(self):
        if not self.base_url or not self.api_key:
            raise RuntimeError("Supabase URL or API key is not configured.")

        if not self.base_url.startswith("https://"):
            raise RuntimeError("Supabase URL must use HTTPS.")

    async def get_user(self, access_token: str) -> dict:
        self.validate_configuration()

        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {access_token}",
        }

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    f"{self.base_url}/auth/v1/user",
                    headers=headers,
                )

        except httpx.RequestError:
            logger.exception("Supabase authentication connection failed.")
            raise HTTPException(
                status_code=503,
                detail="Supabase authentication service is unavailable.",
            )

        if response.status_code in (401, 403):
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        if response.status_code != 200:
            logger.error(
                "Supabase authentication failed. HTTP status: %s",
                response.status_code,
            )
            raise HTTPException(
                status_code=502,
                detail="Supabase authentication request failed.",
            )

        try:
            user = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Invalid response from Supabase authentication.",
            )

        if not isinstance(user, dict) or not user.get("id"):
            raise HTTPException(
                status_code=502,
                detail="Supabase returned an invalid user record.",
            )

        return user

    async def request(
        self,
        method: str,
        table: str,
        access_token: str,
        params: dict | None = None,
        json_body: dict | list | None = None,
        prefer: str | None = None,
    ):
        self.validate_configuration()

        if not table.replace("_", "").isalnum():
            raise ValueError("Invalid Supabase table name.")

        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {access_token}",
        }

        if json_body is not None:
            headers["Content-Type"] = "application/json"

        if prefer:
            headers["Prefer"] = prefer

        method = method.upper()

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.request(
                    method=method,
                    url=f"{self.base_url}/rest/v1/{table}",
                    headers=headers,
                    params=params,
                    json=json_body,
                )

        except httpx.RequestError:
            logger.exception(
                "Supabase connection failed for %s on table %s.",
                method,
                table,
            )
            raise HTTPException(
                status_code=503,
                detail="Supabase database service is unavailable.",
            )

        if response.status_code >= 400:
            try:
                payload = response.json()
            except ValueError:
                payload = {}

            if isinstance(payload, dict):
                error_code = str(payload.get("code", "UNKNOWN"))[:100]
                error_message = str(
                    payload.get("message", "No error message returned.")
                )[:500]
                error_hint = str(payload.get("hint", ""))[:300]
            else:
                error_code = "UNKNOWN"
                error_message = "Unexpected Supabase error response."
                error_hint = ""

            logger.error(
                "SUPABASE DATABASE ERROR | method=%s | table=%s "
                "| HTTP=%s | code=%s | message=%s | hint=%s",
                method,
                table,
                response.status_code,
                error_code,
                error_message,
                error_hint,
            )

            detail = (
                f"Supabase {method} on {table} failed. "
                f"HTTP {response.status_code}; "
                f"code={error_code}; message={error_message}"
            )

            if error_hint:
                detail += f"; hint={error_hint}"

            raise HTTPException(
                status_code=502,
                detail=detail,
            )

        if not response.content:
            return None

        try:
            return response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Supabase returned an invalid database response.",
            )


supabase = SupabaseService()
