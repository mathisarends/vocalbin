from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import TYPE_CHECKING, Literal, Required, Self, TypedDict, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vocalbin import events
from vocalbin.audio import Encoding, LiveAudio
from vocalbin.deepgram import events as deepgram_events
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.hints import Keyterms, Language
from vocalbin.errors import ProviderError, translate_network_errors
from vocalbin.tasks import forward_audio, receive_while_sending

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient
    from deepgram.listen.v2.socket_client import (
        AsyncV2SocketClient,
        V2SocketClientResponse,
    )

logger = logging.getLogger(__name__)

type LiveModel = Literal["flux-general-en", "flux-general-multi"]

_ENGLISH_MODEL = "flux-general-en"
_MULTILINGUAL_MODEL = "flux-general-multi"
_DEFAULT_EOT_THRESHOLD = 0.7

_ENCODINGS: dict[str, str] = {
    Encoding.PCM_S16LE: "linear16",
    Encoding.MULAW: "mulaw",
    Encoding.ALAW: "alaw",
}

_TURN_EVENTS: dict[str, type[events.TurnEvent]] = {
    "StartOfTurn": deepgram_events.TurnStart,
    "Update": deepgram_events.TurnUpdate,
    "EagerEndOfTurn": deepgram_events.TurnEagerEnd,
    "TurnResumed": deepgram_events.TurnResume,
    "EndOfTurn": deepgram_events.TurnEnd,
}


class _ListenQuery(TypedDict, total=False):
    model: Required[str]
    encoding: Required[str]
    sample_rate: Required[str]
    keyterm: list[str]
    language_hint: list[str]
    eot_threshold: str
    eager_eot_threshold: str
    eot_timeout_ms: str


class TurnDetection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    eot_threshold: float | None = Field(default=None, ge=0.5, le=0.9)
    eager_eot_threshold: float | None = Field(default=None, ge=0.3, le=0.9)
    eot_timeout_ms: int | None = Field(default=None, ge=500, le=60000)

    @model_validator(mode="after")
    def eager_threshold_must_not_exceed_end_threshold(self) -> Self:
        end = (
            _DEFAULT_EOT_THRESHOLD if self.eot_threshold is None else self.eot_threshold
        )
        if self.eager_eot_threshold is not None and self.eager_eot_threshold > end:
            raise ValueError("eager_eot_threshold must not exceed eot_threshold")
        return self


class LiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: LiveModel | str | None = None
    language: Language | tuple[Language, ...] | None = None
    keyterms: Keyterms | None = None
    turn_detection: TurnDetection | None = None

    @model_validator(mode="after")
    def model_must_support_live_audio(self) -> Self:
        if not self.effective_model.startswith("flux-"):
            raise ValueError(f"{self.model} transcribes recordings only")
        if self.model == _ENGLISH_MODEL and not self._is_english:
            raise ValueError(f"{self.model} understands English only")
        return self

    @property
    def effective_model(self) -> str:
        if self.model is not None:
            return self.model
        return _ENGLISH_MODEL if self._is_english else _MULTILINGUAL_MODEL

    def query(self, audio: LiveAudio) -> _ListenQuery:
        encoding = _ENCODINGS.get(audio.format.encoding)
        if encoding is None:
            raise ValueError(
                f"Deepgram listens to live audio in {', '.join(_ENCODINGS)}"
            )
        query = _ListenQuery(
            model=self.effective_model,
            encoding=encoding,
            sample_rate=str(audio.format.sample_rate),
        )
        if self.keyterms:
            query["keyterm"] = list(self.keyterms)
        if self._languages and self.effective_model != _ENGLISH_MODEL:
            query["language_hint"] = list(self._languages)
        detection = self.turn_detection or TurnDetection()
        if detection.eot_threshold is not None:
            query["eot_threshold"] = str(detection.eot_threshold)
        if detection.eager_eot_threshold is not None:
            query["eager_eot_threshold"] = str(detection.eager_eot_threshold)
        if detection.eot_timeout_ms is not None:
            query["eot_timeout_ms"] = str(detection.eot_timeout_ms)
        return query

    @property
    def _languages(self) -> tuple[str, ...]:
        if isinstance(self.language, str):
            return (self.language,)
        return self.language or ()

    @property
    def _is_english(self) -> bool:
        return all(
            language.lower().split("-")[0] == "en" for language in self._languages
        )


def stream_turns(
    sdk: AsyncDeepgramClient, config: LiveConfig, audio: LiveAudio
) -> AsyncGenerator[events.Event]:
    return _stream_turns(sdk, config.query(audio), audio)


async def _stream_turns(
    sdk: AsyncDeepgramClient, query: _ListenQuery, audio: LiveAudio
) -> AsyncGenerator[events.Event]:
    async with AsyncExitStack() as cleanup:
        with translate_errors(), translate_network_errors(provider="deepgram"):
            connection = await cleanup.enter_async_context(
                sdk.listen.v2.connect(**query)
            )
        turns = receive_while_sending(
            _receive(connection), _send_audio(connection, audio)
        )
        async with aclosing(turns):
            async for event in turns:
                yield event


async def _send_audio(connection: AsyncV2SocketClient, audio: LiveAudio) -> None:
    async def send(chunk: bytes) -> None:
        with translate_errors():
            await connection.send_media(chunk)

    await forward_audio(audio, send)
    with translate_errors():
        await connection.send_close_stream()


async def _receive(connection: AsyncV2SocketClient) -> AsyncGenerator[events.Event]:
    latest: events.Event | None = None
    with translate_errors():
        async for message in connection:
            if (event := _to_event(message)) is not None:
                latest = event
                yield event
    if _is_unfinished_turn(latest):
        yield deepgram_events.TurnEnd.model_validate(
            latest.model_dump(exclude={"type"})
        )


def _is_unfinished_turn(event: events.Event | None) -> TypeGuard[events.TurnEvent]:
    return (
        isinstance(event, events.TurnEvent)
        and not isinstance(event, events.TurnEnd)
        and bool(event.transcript)
    )


def _to_event(message: V2SocketClientResponse) -> events.Event | None:
    if isinstance(message, bytes):
        logger.debug("Ignoring binary Deepgram message")
        return None
    payload = message if isinstance(message, dict) else message.model_dump()
    message_type = payload.get("type")
    match message_type:
        case "Connected":
            return events.Connected(request_id=payload["request_id"])
        case "Warning":
            return deepgram_events.StreamWarning(
                request_id=payload["request_id"],
                code=payload["code"],
                description=payload["description"],
            )
        case "Error":
            raise ProviderError(
                payload["description"],
                provider="deepgram",
                error_code=payload["code"],
            )
        case "TurnInfo":
            turn_event = _TURN_EVENTS.get(payload["event"])
            if turn_event is None:
                logger.debug("Ignoring Deepgram turn event %s", payload["event"])
                return None
            fields_without_wire_type = {
                key: value for key, value in payload.items() if key != "type"
            }
            return turn_event.model_validate(fields_without_wire_type)
        case _:
            logger.debug("Ignoring Deepgram message %s", message_type)
            return None
