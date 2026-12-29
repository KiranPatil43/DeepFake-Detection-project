"""Validated environment settings for the backend.

Settings are read from ``backend/.env`` when that file exists. Every field
has a safe default, so the service starts with no ``.env`` file at all.
See ``backend/.env.example`` for the documented variables.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the env file relative to the backend directory, not the current
# working directory, so the service behaves the same from any launch folder.
BACKEND_DIR = Path(__file__).resolve().parents[1]

DEFAULT_FRONTEND_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


class Settings(BaseSettings):
    """Runtime settings, validated at startup."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    # Part 01 runs on a CPU laptop; the device is the configured target the
    # service reports, not a hardware benchmark.
    DEVICE: Literal["cpu"] = "cpu"
    FRONTEND_ORIGINS: str = DEFAULT_FRONTEND_ORIGINS

    @field_validator("APP_ENV")
    @classmethod
    def _app_env_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("APP_ENV must not be empty")
        return value

    @field_validator("FRONTEND_ORIGINS")
    @classmethod
    def _frontend_origins_valid(cls, value: str) -> str:
        origins = cls._parse_origins(value)
        if not origins:
            raise ValueError("FRONTEND_ORIGINS must list at least one origin")
        for origin in origins:
            if not origin.startswith(("http://", "https://")):
                raise ValueError(
                    "FRONTEND_ORIGINS entries must start with http:// or https://"
                )
        return value

    @staticmethod
    def _parse_origins(value: str) -> list[str]:
        # Split on commas, trim whitespace, drop empty entries.
        return [part.strip() for part in value.split(",") if part.strip()]

    @property
    def frontend_origins(self) -> list[str]:
        """Allowed browser origins, parsed from ``FRONTEND_ORIGINS``."""
        return self._parse_origins(self.FRONTEND_ORIGINS)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, constructed once."""
    return Settings()