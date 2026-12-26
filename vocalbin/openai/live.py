import asyncio
import base64
import json
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import AsyncExitStack, contextmanager
from enum import StrEnum
from typing import Any, Literal, Self

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import (
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    ConversationItemInputAudioTranscriptionFailedEvent,
    InputAudioBufferClearedEvent,
    InputAudioBufferCommittedEvent,
    InputAudioBufferSpeechStartedEvent,
    RealtimeError,
    RealtimeErrorEvent,
    RealtimeServerEvent,
)
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from vocalbin import events
from vocalbin.audio import Encoding, LiveAudio
from vocalbin.errors import ProviderError
from vocalbin.openai.errors import translate_errors
from vocalbin.openai.events import TurnEnd
from vocalbin.openai.language import Language, Languages, language_fields
from vocalbin.openai.resampling import SAMPLE_RATE, PcmResampler
from vocalbin.tasks import forward_audio, stop_task

type LiveModel = Literal[
    "gpt-transcribe",
    "gpt-live-transcribe",
    "gpt-realtime-whisper",
    "gpt-4o-transcribe",
    "gpt-4o-transcribe-diarize",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
    "whisper-1",
]
type Delay = Literal["minimal", "low", "medium", "high", "xhigh"]
type NoiseReduction = Literal["near_field", "far_field"]
type Eagerness = Literal["low", "medium", "high", "auto"]

_MODELS_WITHOUT_TURN_DETECTION = {"gpt-realtime-whisper", "gpt-live-transcribe"}
_MODELS_WITH_HINTS = {"gpt-transcribe", "gpt-live-transcribe"}
_MODELS_WITHOUT_PROMPT = {"gpt-realtime-whisper", "gpt-4o-transcribe-diarize"}

_FINAL_COMMIT_ID = "vocalbin-final-commit"


class TurnDetectionType(StrEnum):
    SEMANTIC_VAD = "semantic_vad"
    SERVER_VAD = "server_vad"


class SemanticVad(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal[TurnDetectionType.SEMANTIC_VAD] = TurnDetectionType.SEMANTIC_VAD
    eagerness: Eagerness = "medium"


class ServerVad(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal[TurnDetectionType.SERVER_VAD] = TurnDetectionType.SERVER_VAD
    threshold: float = Field(default=0.5, ge=0, le=1)
    prefix_padding_ms: int = Field(default=300, ge=0)
    silence_duration_ms: int = Field(default=500, ge=0)


type TurnDetection = SemanticVad | ServerVad


class LiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: LiveModel = "gpt-transcribe"
    language: Language | Languages | None = None
    prompt: str | None = None
    keyterms: tuple[str, ...] | None = None
    turn_detection: TurnDetection | None = None
    delay: Delay | None = None
    noise_reduction: NoiseReduction | None = "far_field"
    include_logprobs: bool = False

    @model_validator(mode="after")
    def model_must_support_the_options(self) -> Self:
        if self.model in _MODELS_WITHOUT_TURN_DETECTION:
            if self.turn_detection is not None:
                raise ValueError(f"{self.model} does not support turn_detection")
        elif self.delay is not None:
            raise ValueError(f"{self.model} does not support delay")
        if self.model not in _MODELS_WITH_HINTS and (
            isinstance(self.language, tuple) or self.keyterms is not None
        ):
            raise ValueError(
                f"{self.model} does not support several languages or keyterms"
            )
        if self.model in _MODELS_WITHOUT_PROMPT and self.prompt is not None:
            raise ValueError(f"{self.model} does not support prompt")
        return self

    @property
    def effective_turn_detection(self) -> TurnDetection | None:
        if (
            "turn_detection" in self.model_fields_set
            or self.model in _MODELS_WITHOUT_TURN_DETECTION
        ):
            return self.turn_detection
        return SemanticVad()

    def session_update(self) -> dict[str, JsonValue]:
        turn_detection = self.effective_turn_detection
        session: dict[str, JsonValue] = {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                    "transcription": self._transcription_settings(),
                    "turn_detection": (
                        None if turn_detection is None else turn_detection.model_dump()
                    ),
                    "noise_reduction": (
                        None
                        if self.noise_reduction is None
                        else {"type": self.noise_reduction}
                    ),
                }
            },
        }
        if self.include_logprobs:
            session["include"] = ["item.input_audio_transcription.logprobs"]
        return {"type": "session.update", "session": session}

    def _transcription_settings(self) -> dict[str, JsonValue]:
        settings = self.model_dump(
            include={"model", "prompt", "delay"}, exclude_none=True
        )
        settings |= language_fields(
            self.language, model_takes_several=self.model in _MODELS_WITH_HINTS
        )
        if self.keyterms is not None:
            settings["keywords"] = list(self.keyterms)
        return settings


class LiveSession:
    def __init__(self, sdk: AsyncOpenAI, config: LiveConfig, audio: LiveAudio) -> None:
        if audio.format.encoding != Encoding.PCM_S16LE:
            raise ValueError("OpenAI listens to live audio in pcm_s16le only")
        self._sdk = sdk
        self._config = config
        self._audio = audio
        self._connection: AsyncRealtimeConnection | None = None
        self._resampler: PcmResampler | None = None
        self._send_lock = asyncio.Lock()
        self._has_uncommitted_audio = False

    async def stream(self) -> AsyncGenerator[events.Event]:
        _require_websockets()
        sample_rate = self._audio.format.sample_rate
        if sample_rate is not None and sample_rate != SAMPLE_RATE:
            self._resampler = await asyncio.to_thread(PcmResampler, sample_rate)
        async with AsyncExitStack() as cleanup:
            manager = self._sdk.realtime.connect(
                extra_query={"intent": "transcription"}
            )
            with translate_errors(), _translate_socket_errors():
                self._connection = await cleanup.enter_async_context(manager)
            cleanup.callback(self._forget_connection)
            await self._send(self._config.session_update())
            async for event in self._exchange(self._connection):
                yield event

    async def end_turn(self) -> None:
        async with self._send_lock:
            self._open_connection()
            await self._commit()

    async def _exchange(
        self, connection: AsyncRealtimeConnection
    ) -> AsyncGenerator[events.Event]:
        turns = _Turns(detected=self._config.effective_turn_detection is not None)
        sender = asyncio.create_task(self._send_audio())
        receiver = asyncio.create_task(_receive(connection))
        waiting: set[asyncio.Task[Any]] = {sender, receiver}
        try:
            yield events.Connected()
            while not turns.are_complete:
                done, waiting = await asyncio.wait(
                    waiting, return_when=asyncio.FIRST_COMPLETED
                )
                if sender in done:
                    sender.result()
                if receiver not in done:
                    continue
                message = receiver.result()
                if message is None:
                    break
                receiver = asyncio.create_task(_receive(connection))
                waiting.add(receiver)
                if (event := turns.follow(message)) is not None:
                    yield event
        finally:
            await stop_task(receiver)
            await stop_task(sender)

    async def _send_audio(self) -> None:
        await forward_audio(self._audio, self._send_chunk)
        async with self._send_lock:
            await self._commit(event_id=_FINAL_COMMIT_ID)
            await self._send({"type": "input_audio_buffer.clear"})

    async def _send_chunk(self, chunk: bytes) -> None:
        async with self._send_lock:
            await self._append(
                chunk if self._resampler is None else self._resampler.convert(chunk)
            )

    async def _commit(self, **fields: str) -> None:
        if self._resampler is not None:
            await self._append(self._resampler.drain())
        if self._has_uncommitted_audio:
            await self._send({"type": "input_audio_buffer.commit", **fields})
            self._has_uncommitted_audio = False

    async def _append(self, audio: bytes) -> None:
        if audio:
            encoded = base64.b64encode(audio).decode("ascii")
            await self._send({"type": "input_audio_buffer.append", "audio": encoded})
            self._has_uncommitted_audio = True

    async def _send(self, message: Mapping[str, JsonValue]) -> None:
        connection = self._open_connection()
        with _translate_socket_errors():
            await connection.send_raw(json.dumps(message))

    def _open_connection(self) -> AsyncRealtimeConnection:
        if self._connection is None:
            raise RuntimeError("A turn can only be ended while listening.")
        return self._connection

    def _forget_connection(self) -> None:
        self._connection = None


class _Turns:
    def __init__(self, *, detected: bool) -> None:
        self._detected = detected
        self._texts: dict[str, str] = {}
        self._speaking: str | None = None
        self._pending: set[str] = set()
        self._input_cleared = False

    @property
    def are_complete(self) -> bool:
        return self._input_cleared and not self._pending

    def follow(self, message: RealtimeServerEvent) -> events.Event | None:
        match message:
            case InputAudioBufferSpeechStartedEvent(item_id=item):
                self._speaking = item
                self._texts[item] = ""
                return events.TurnStart()
            case InputAudioBufferCommittedEvent(item_id=item):
                self._commit(item)
            case InputAudioBufferClearedEvent():
                self._input_cleared = True
            case ConversationItemInputAudioTranscriptionDeltaEvent(
                item_id=item, delta=str(delta)
            ):
                return self._extend(item, delta)
            case ConversationItemInputAudioTranscriptionCompletedEvent():
                return self._complete(message)
            case ConversationItemInputAudioTranscriptionFailedEvent(error=failure):
                raise ProviderError(
                    failure.message or "The transcription failed.",
                    provider="openai",
                    error_code=failure.code,
                )
            case RealtimeErrorEvent(error=error) if not _is_redundant_final_commit(
                error
            ):
                raise ProviderError(
                    error.message, provider="openai", error_code=error.code
                )
        return None

    def _commit(self, item: str) -> None:
        self._pending.add(item)
        if self._speaking is not None:
            self._texts[item] = self._texts.pop(self._speaking)
            self._speaking = None
        elif not self._detected:
            self._texts[item] = ""

    def _extend(self, item: str, delta: str) -> events.TurnUpdate | None:
        if item not in self._texts:
            return None
        self._texts[item] += delta
        return events.TurnUpdate(transcript=self._texts[item])

    def _complete(
        self, message: ConversationItemInputAudioTranscriptionCompletedEvent
    ) -> TurnEnd | None:
        self._pending.discard(message.item_id)
        if self._texts.pop(message.item_id, None) is None:
            return None
        details = message.model_dump(include={"logprobs", "usage"}, exclude_unset=True)
        return TurnEnd(
            transcript=message.transcript.strip(),
            logprobs=details.get("logprobs"),
            usage=details.get("usage"),
        )


async def _receive(connection: AsyncRealtimeConnection) -> RealtimeServerEvent | None:
    from websockets.exceptions import ConnectionClosedOK

    try:
        with _translate_socket_errors():
            return await connection.recv()
    except ProviderError as exc:
        if isinstance(exc.__cause__, ConnectionClosedOK):
            return None
        raise


def _is_redundant_final_commit(error: RealtimeError) -> bool:
    return (
        error.event_id == _FINAL_COMMIT_ID
        and error.code == "input_audio_buffer_commit_empty"
    )


@contextmanager
def _translate_socket_errors() -> Iterator[None]:
    from websockets.exceptions import WebSocketException

    try:
        yield
    except (OSError, WebSocketException) as exc:
        response = getattr(exc, "response", None)
        raise ProviderError(
            str(exc) or type(exc).__name__,
            provider="openai",
            status_code=getattr(response, "status_code", None),
        ) from exc


def _require_websockets() -> None:
    try:
        import websockets.asyncio.client
    except ImportError as exc:
        raise ImportError(
            "Listening to live audio requires `vocalbin[realtime]`."
        ) from exc
    del websockets
