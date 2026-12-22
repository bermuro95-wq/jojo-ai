
"""
Download JOJO's private model artifacts from Supabase Storage.
"""
from pathlib import Path

import httpx

from app.core.config import settings


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

BUCKET = "jojo-model-artifacts"

ARTIFACTS = {
    "checkpoint/latest.pt": (
        PROJECT_ROOT / "ai" / "experiments" / "latest" / "checkpoints" / "latest.pt"
    ),
    "tokenizer/tokenizer.json": (
        PROJECT_ROOT / "ai" / "experiments" / "latest" / "tokenizer" / "tokenizer.json"
    ),
    "tokenizer/tokenizer_config.json": (
        PROJECT_ROOT / "ai" / "experiments" / "latest" / "tokenizer" / "tokenizer_config.json"
    ),
}


def ensure_model_artifacts() -> None:
    """Ensure all required model files exist, downloading missing files."""

    missing = [
        (storage_path, local_path)
        for storage_path, local_path in ARTIFACTS.items()
        if not local_path.is_file() or local_path.stat().st_size == 0
    ]

    if not missing:
        print("JOJO model artifacts are already available.")
        return

    if not settings.SUPABASE_URL or not settings.SUPABASE_SERVICE_ROLE_KEY:
        raise RuntimeError(
            "JOJO model artifacts are missing and Supabase Storage credentials "
            "are not configured."
        )

    base_url = settings.SUPABASE_URL.rstrip("/")
    secret = settings.SUPABASE_SERVICE_ROLE_KEY

    headers = {
        "apikey": secret,
        "Authorization": f"Bearer {secret}",
    }

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        for storage_path, local_path in missing:
            url = (
                f"{base_url}/storage/v1/object/"
                f"{BUCKET}/{storage_path}"
            )

            local_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = local_path.with_name(local_path.name + ".download")

            print(f"Downloading JOJO artifact: {storage_path}")

            try:
                with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()

                    with temporary_path.open("wb") as output:
                        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                            output.write(chunk)

                if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"Downloaded artifact is empty: {storage_path}"
                    )

                temporary_path.replace(local_path)
                print(f"Downloaded: {storage_path}")

            except Exception:
                temporary_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Could not download JOJO artifact: {storage_path}. "
                    "Check the private bucket and backend credentials."
                ) from None

    print("All JOJO model artifacts are ready.")
