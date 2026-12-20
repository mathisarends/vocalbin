from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict


class EventType(StrEnum):
    CONNECTED = "connected"
    TURN_START = "turn.start"
    TURN_UPDATE = "turn.update"
    TURN_EAGER_END = "turn.eager_end"
    TURN_RESUME = "turn.resume"
    TURN_END = "turn.end"
    WARNING = "warning"


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str | None = None


class Connected(Event):
    type: Literal[EventType.CONNECTED] = EventType.CONNECTED


class TurnEvent(Event):
    transcript: str = ""


class TurnStart(TurnEvent):
    type: Literal[EventType.TURN_START] = EventType.TURN_START


class TurnUpdate(TurnEvent):
    type: Literal[EventType.TURN_UPDATE] = EventType.TURN_UPDATE


class TurnEagerEnd(TurnEvent):
    type: Literal[EventType.TURN_EAGER_END] = EventType.TURN_EAGER_END


class TurnResume(TurnEvent):
    type: Literal[EventType.TURN_RESUME] = EventType.TURN_RESUME


class TurnEnd(TurnEvent):
    type: Literal[EventType.TURN_END] = EventType.TURN_END
