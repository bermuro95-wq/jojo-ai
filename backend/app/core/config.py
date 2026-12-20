from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    API_V1_PREFIX: str = "/api/v1"

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Supabase (fill when available)
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""  # NEVER expose to frontend

    # JOJO Model
    JOJO_CHECKPOINT_PATH: str = "../ai/experiments/latest/checkpoints/latest.pt"
    JOJO_TOKENIZER_PATH: str = "../ai/experiments/latest/tokenizer"
    JOJO_MAX_NEW_TOKENS: int = 64
    JOJO_TEMPERATURE: float = 0.8

    # Security
    RATE_LIMIT_PER_MINUTE: int = 60

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
