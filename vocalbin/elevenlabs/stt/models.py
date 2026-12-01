from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field


class SpeechToTextOptions(TypedDict, total=False):
    model: str
    language_code: str | None


class SpeechToTextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(default="scribe_v2", min_length=1)
    language_code: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")
