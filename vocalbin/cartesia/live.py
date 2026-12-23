from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import TYPE_CHECKING, Literal, Required, Self, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vocalbin import events
from vocalbin.audio import Encoding, LiveAudio
from vocalbin.cartesia.errors import translate_errors
from vocalbin.errors import ProviderError, translate_network_errors
from vocalbin.tasks import forward_audio, receive_while_sending

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.stt.auto_finalize import (
        AsyncAutoFinalizeResourceConnection,
    )
    from cartesia.types.stt import STTAutoFinalizeWebsocketResponse

logger = logging.getLogger(__name__)

_MAX_KEYTERMS = 100
_MAX_KEYTERM_CHARACTERS = 1200

type _LiveEncoding = Literal[
    "pcm_s16le", "pcm_s32le", "pcm_f16le", "pcm_f32le", "pcm_mulaw", "pcm_alaw"
]

_ENCODINGS: dict[str, _LiveEncoding] = {
    Encoding.PCM_S16LE: "pcm_s16le",
    Encoding.PCM_S32LE: "pcm_s32le",
    Encoding.PCM_F32LE: "pcm_f32le",
    "pcm_f16le": "pcm_f16le",
    Encoding.MULAW: "pcm_mulaw",
    Encoding.ALAW: "pcm_alaw",
}

_EVENTS: dict[str, type[events.Event]] = {
    "connected": events.Connected,
    "turn.start": events.TurnStart,
    "turn.update": events.TurnUpdate,
    "turn.eager_end": events.TurnEagerEnd,
    "turn.resume": events.TurnResume,
    "turn.end": events.TurnEnd,
}


class TurnDetection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_start_threshold: float | None = Field(default=None, ge=0.5, le=0.9)
    turn_eager_end_threshold: float | None = Field(default=None, ge=0.3, le=0.6)
    turn_end_threshold: float | None = Field(default=None, ge=0.05, le=0.5)
    turn_end_timeout_ms: float | None = Field(default=None, ge=640, le=11200)

    @model_validator(mode="after")
    def thresholds_must_be_ordered(self) -> Self:
        start = self.turn_start_threshold or 0.8
        eager_end = self.turn_eager_end_threshold or 0.4
        end = self.turn_end_threshold or 0.2
        if not start > eager_end > end:
            raise ValueError("thresholds must satisfy start > eager_end > end")
        return self


class _ListenQuery(TypedDict, total=False):
    model: Required[str]
    encoding: Required[_LiveEncoding]
    sample_rate: Required[int]
    keyterm: list[str]
    turn_start_threshold: float
    turn_eager_end_threshold: float
    turn_end_threshold: float
    turn_end_timeout_ms: float


class LiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(default="ink-2", min_length=1)
    keyterms: tuple[str, ...] | None = Field(default=None, max_length=_MAX_KEYTERMS)
    turn_detection: TurnDetection | None = None

    @field_validator("keyterms")
    @classmethod
    def keyterms_must_be_valid(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if any(not keyterm.strip() for keyterm in value):
            raise ValueError("keyterms must not contain blank values")
        if sum(len(keyterm) for keyterm in value) > _MAX_KEYTERM_CHARACTERS:
            raise ValueError(
                f"keyterms must not exceed {_MAX_KEYTERM_CHARACTERS} characters"
            )
        return value

    def query(self, audio: LiveAudio) -> _ListenQuery:
        encoding = _ENCODINGS.get(audio.format.encoding)
        if encoding is None:
            raise ValueError(f"Cartesia listens live to {', '.join(_ENCODINGS)}")
        detection = self.turn_detection or TurnDetection()
        thresholds = detection.model_dump(exclude_none=True)
        query = cast(_ListenQuery, thresholds)
        query["model"] = self.model
        query["encoding"] = encoding
        query["sample_rate"] = cast(int, audio.format.sample_rate)
        if self.keyterms is not None:
            query["keyterm"] = list(self.keyterms)
        return query


def stream_turns(
    sdk: AsyncCartesia, config: LiveConfig, audio: LiveAudio
) -> AsyncGenerator[events.Event]:
    return _stream_turns(sdk, config.query(audio), audio)


async def _stream_turns(
    sdk: AsyncCartesia, query: _ListenQuery, audio: LiveAudio
) -> AsyncGenerator[events.Event]:
    async with AsyncExitStack() as cleanup:
        with translate_errors(), translate_network_errors(provider="cartesia"):
            connection = await cleanup.enter_async_context(
                sdk.stt.auto_finalize.websocket(**query)
            )
        turns = receive_while_sending(
            _receive(connection), _send_audio(connection, audio)
        )
        async with aclosing(turns):
            async for event in turns:
                yield event


async def _send_audio(
    connection: AsyncAutoFinalizeResourceConnection, audio: LiveAudio
) -> None:
    async def send(chunk: bytes) -> None:
        with translate_errors():
            await connection.send_raw(chunk)

    await forward_audio(audio, send)
    with translate_errors():
        await connection.send({"type": "close"})


async def _receive(
    connection: AsyncAutoFinalizeResourceConnection,
) -> AsyncGenerator[events.Event]:
    with translate_errors():
        async for message in connection:
            if (event := _to_event(message)) is not None:
                yield event


def _to_event(message: STTAutoFinalizeWebsocketResponse) -> events.Event | None:
    if message.type == "error":
        doc_url = getattr(message, "doc_url", None)
        raise ProviderError(
            f"{message.message} (see {doc_url})" if doc_url else message.message,
            provider="cartesia",
            error_code=message.error_code,
            status_code=message.status_code,
            request_id=message.request_id,
        )
    event_type = _EVENTS.get(message.type)
    if event_type is None:
        logger.debug("Ignoring unknown Cartesia event type %s", message.type)
        return None
    return event_type(
        request_id=message.request_id,
        transcript=getattr(message, "transcript", None) or "",
    )
