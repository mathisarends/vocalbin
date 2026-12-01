from pydantic import BaseModel, ConfigDict, Field

from vocalbin import events


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    word: str
    confidence: float


class _TurnDetails(BaseModel):
    turn_index: int
    words: list[Word] = Field(default_factory=list)
    end_of_turn_confidence: float


# Each event extends its provider-neutral counterpart, so code that matches on
# ``vocalbin.events`` handles Flux turns without knowing about Deepgram.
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
