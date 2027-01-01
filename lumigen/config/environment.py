from __future__ import annotations

import os
import typing as t
from dotenv import dotenv_values, find_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


VALID_LOG_LEVELS = frozenset(
    {"CRITICAL", "FATAL", "ERROR", "WARN", "WARNING", "INFO", "DEBUG", "NOTSET"}
)

_LOADED_DOTENV_KEYS: t.Dict[str, str] = {}
_ENV_FILE: t.Optional[str] = None


def _find_env_file() -> t.Optional[str]:
    """Locate a .env file, preferring the current working directory."""
    return find_dotenv(usecwd=True) or find_dotenv(usecwd=False) or None


def _sync_env_file(env_file: t.Optional[str]) -> None:
    """Syncs untouched .env variables in os.environ when switching .env files."""
    global _ENV_FILE
    for key, loaded_val in list(_LOADED_DOTENV_KEYS.items()):
        if os.environ.get(key) == loaded_val:
            os.environ.pop(key, None)
    _LOADED_DOTENV_KEYS.clear()

    if env_file:
        for key, value in dotenv_values(dotenv_path=env_file).items():
            if value is not None and key not in os.environ:
                os.environ[key] = value
                _LOADED_DOTENV_KEYS[key] = value
    _ENV_FILE = env_file


_sync_env_file(_find_env_file())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        case_sensitive=False,
        extra="ignore",
    )

    # Logging
    LOG_LEVEL: str = "INFO"

    SPARK_HOME: str = Field(default="/opt/spark", description="Path to Spark installation.")
    SPARK_EXECUTABLE: str = "spark-submit"
    SEATUNNEL_HOME: str = Field(default="/opt/seatunnel", description="Path to SeaTunnel installation.")

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def _validate_log_level(cls, v: t.Any) -> str:
        if not isinstance(v, str):
            raise ValueError(f"LOG_LEVEL must be a string, got {type(v).__name__}.")
        normalized = v.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ValueError(f"Invalid LOG_LEVEL '{v}'. Expected one of: {allowed}.")
        return normalized

    def reload(self) -> Settings:
        """Re-reads settings from the current environment and .env file in-place."""
        new_env_file = _find_env_file()
        prev_env_file = _ENV_FILE
        env_changed = new_env_file != prev_env_file
        if env_changed:
            _sync_env_file(new_env_file)
        try:
            fresh = type(self)(_env_file=new_env_file)
        except Exception:
            if env_changed:
                _sync_env_file(prev_env_file)
            raise
        for field_name in type(self).model_fields:
            setattr(self, field_name, getattr(fresh, field_name))
        return self


settings = Settings()