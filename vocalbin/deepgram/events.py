from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vocalbin import events


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    word: str
    confidence: float
    start: float | None = None
    end: float | None = None


class StreamWarning(events.Event):
    type: Literal[events.EventType.WARNING] = events.EventType.WARNING
    code: str
    description: str


class _TurnDetails(BaseModel):
    turn_index: int
    words: list[Word] = Field(default_factory=list)
    end_of_turn_confidence: float
    languages: list[str] | None = None
    languages_hinted: list[str] | None = None


class TurnStart(_TurnDetails, events.TurnStart):
    pass


class TurnUpdate(_TurnDetails, events.TurnUpdate):
    pass


class TurnEagerEnd(_TurnDetails, events.TurnEagerEnd):
    pass


class TurnResume(_TurnDetails, events.TurnResume):
    pass


class TurnEnd(_TurnDetails, events.TurnEnd):
    pass
