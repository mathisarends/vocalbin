from pydantic import BaseModel, ConfigDict, JsonValue

from vocalbin import events


class Logprob(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str
    logprob: float
    bytes: tuple[int, ...] | None = None


class TurnEnd(events.TurnEnd):
    logprobs: tuple[Logprob, ...] | None = None
    usage: dict[str, JsonValue] | None = None
