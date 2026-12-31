from pydantic import BaseModel, ConfigDict, JsonValue

from vocalbin import events


class Logprob(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str
    logprob: float
    bytes: tuple[int, ...] | None = None


class TurnEnd(events.TurnEnd):
    logprobs: tuple[Logprob, ...] | None = None
    # smelt: ignore[pydantic/mutable-field-in-frozen-model] -- Published as dict.
    usage: dict[str, JsonValue] | None = None
