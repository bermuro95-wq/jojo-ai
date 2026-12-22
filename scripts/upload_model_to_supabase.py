
import os
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / "backend" / ".env"

config = dotenv_values(ENV_FILE)

SUPABASE_URL = (config.get("SUPABASE_URL") or "").strip().rstrip("/")
SUPABASE_KEY = (config.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()

BUCKET = "jojo-model-artifacts"

FILES = [
    (
        ROOT / "ai" / "experiments" / "latest" / "checkpoints" / "latest.pt",
        "checkpoint/latest.pt",
        "application/octet-stream",
    ),
    (
        ROOT / "ai" / "experiments" / "latest" / "tokenizer" / "tokenizer.json",
        "tokenizer/tokenizer.json",
        "application/json",
    ),
    (
        ROOT / "ai" / "experiments" / "latest" / "tokenizer" / "tokenizer_config.json",
        "tokenizer/tokenizer_config.json",
        "application/json",
    ),
]


def main():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise SystemExit(
            "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in backend/.env"
        )

    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
    }

    with httpx.Client(timeout=180.0) as client:
        for local_path, storage_path, content_type in FILES:
            if not local_path.is_file():
                raise SystemExit(f"Local file not found: {local_path}")

            url = (
                f"{SUPABASE_URL}/storage/v1/object/"
                f"{BUCKET}/{storage_path}"
            )

            print(f"Uploading {storage_path} ({local_path.stat().st_size:,} bytes)...")

            with local_path.open("rb") as file:
                response = client.post(
                    url,
                    headers={
                        **headers,
                        "Content-Type": content_type,
                        "x-upsert": "true",
                    },
                    content=file,
                )

            if response.status_code not in (200, 201):
                print(f"Upload failed: HTTP {response.status_code}")
                print(response.text[:1000])
                raise SystemExit(1)

            print(f"SUCCESS: {storage_path}")

    print("\nAll three model files uploaded successfully.")


if __name__ == "__main__":
    main()
