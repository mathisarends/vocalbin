from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SpeechToTextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["scribe_v1", "scribe_v2"] = "scribe_v2"
    language_code: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")


class SpeechToTextResponse(BaseModel):
    text: str
    raw: dict[str, Any]
