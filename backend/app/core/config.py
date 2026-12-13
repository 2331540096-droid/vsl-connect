from functools import lru_cache
from pathlib import Path
from secrets import token_urlsafe

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR / ".env", BACKEND_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VSL Connect API"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    secret_key: str = Field(default_factory=lambda: token_urlsafe(48))
    access_token_minutes: int = 8 * 60
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'app.db').as_posix()}"
    frontend_origins: str = "http://localhost:5173"
    max_video_mb: int = Field(default=25, ge=1, le=200)
    max_video_seconds: float = Field(default=8.0, gt=0, le=60)
    model_artifact_path: str = str(BACKEND_DIR / "models" / "artifacts" / "current")
    practice_model_path: str = str(BACKEND_DIR / "models" / "artifacts" / "ptit_full")

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.frontend_origins.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
