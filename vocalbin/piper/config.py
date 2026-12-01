from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    # Only the process environment is read: loading a .env file from the
    # working directory is the application's decision, not the library's.
    model_config = SettingsConfigDict(env_prefix="PIPER_", extra="ignore")

    model_path: Path
    config_path: Path | None = None
