from pydantic import BaseModel, ConfigDict, JsonValue


class Transcript(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    # smelt: ignore[pydantic/mutable-field-in-frozen-model] -- Published as dict.
    raw: dict[str, JsonValue] | str
