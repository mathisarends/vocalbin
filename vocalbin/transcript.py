from pydantic import BaseModel, ConfigDict, JsonValue


class Transcript(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    raw: dict[str, JsonValue] | str
