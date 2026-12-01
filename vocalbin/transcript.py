from typing import Any

from pydantic import BaseModel, ConfigDict


class Transcript(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    # The untouched provider payload; a string for plain-text response formats.
    raw: dict[str, Any] | str
