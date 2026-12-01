from typing import Literal

from pydantic import BaseModel, ConfigDict


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str | None = None


class Connected(Event):
    type: Literal["connected"] = "connected"


class TurnEvent(Event):
    # Providers that report no text for an event leave the transcript empty.
    transcript: str = ""


class TurnStart(TurnEvent):
    type: Literal["turn.start"] = "turn.start"


class TurnUpdate(TurnEvent):
    type: Literal["turn.update"] = "turn.update"


class TurnEagerEnd(TurnEvent):
    type: Literal["turn.eager_end"] = "turn.eager_end"


class TurnResume(TurnEvent):
    type: Literal["turn.resume"] = "turn.resume"


class TurnEnd(TurnEvent):
    type: Literal["turn.end"] = "turn.end"
