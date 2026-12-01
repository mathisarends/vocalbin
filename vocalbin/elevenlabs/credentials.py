from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Credentials(BaseSettings):
    # Only the process environment is read: loading a .env file from the
    # working directory is the application's decision, not the library's.
    model_config = SettingsConfigDict(env_prefix="ELEVENLABS_", extra="ignore")

    api_key: SecretStr = Field(min_length=1)
