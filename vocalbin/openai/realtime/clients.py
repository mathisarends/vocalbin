import asyncio
import importlib
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from types import TracebackType
from typing import Any, Self, Unpack, cast
from urllib.parse import urlencode

from vocalbin.openai.credentials import Credentials
from vocalbin.openai.realtime import ports
from vocalbin.openai.realtime.audio import MicrophoneInput
from vocalbin.openai.realtime.base import (
    TRANSCRIPTION_SPEC,
    TRANSLATION_SPEC,
    RealtimeSessionSpec,
)
from vocalbin.openai.realtime.events import (
    Error,
    SessionConnected,
    TranscriptCompleted,
    TranscriptionEvent,
    TranslationEvent,
)
from vocalbin.openai.realtime.messages import (
    RealtimeClientMessage,
    RealtimeSessionUpdate,
    RealtimeTranscriptionAudioClear,
    RealtimeTranscriptionAudioCommit,
    RealtimeTranscriptionSessionUpdate,
    RealtimeTranslationSessionUpdate,
)
from vocalbin.openai.realtime.models import (
    PCM_SAMPLE_RATE,
    SessionType,
    TranscriptionConfig,
    TranscriptionOptions,
    TranslationConfig,
    TranslationOptions,
)
from vocalbin.openai.realtime.resampling import _PcmResampler

_FINAL_COMMIT_ID = "vocalbin-final-commit"


async def _connect_websocket(url: str, headers: dict[str, str]) -> Any:
    try:
        connect = importlib.import_module("websockets.asyncio.client").connect
    except ImportError as exc:
        raise ImportError(
            "Realtime services require the 'realtime' extra: "
            "pip install 'vocalbin[realtime]'"
        ) from exc
    return await connect(url, additional_headers=headers)


class Provider(ports.Provider):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        safety_identifier: str | None = None,
        base_url: str = "wss://api.openai.com/v1/realtime",
    ) -> None:
        if safety_identifier is not None and not safety_identifier.strip():
            raise ValueError("safety_identifier must not be blank")
        self._api_key = (
            api_key if api_key is not None else Credentials().api_key.get_secret_value()
        )
        self._safety_identifier = safety_identifier
        self._base_url = base_url.rstrip("/")

    def build_url(
        self,
        session_type: SessionType,
        model: str,
    ) -> str:
        if session_type == "translation":
            query = urlencode({"model": model})
            return f"{self._base_url}/translations?{query}"
        query = urlencode({"intent": "transcription"})
        return f"{self._base_url}?{query}"

    def build_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self._safety_identifier is not None:
            headers["OpenAI-Safety-Identifier"] = self._safety_identifier
        return headers


def _resolve_provider(
    provider: ports.Provider | None,
    api_key: str | None,
    safety_identifier: str | None,
) -> ports.Provider:
    if provider is None:
        return Provider(api_key, safety_identifier=safety_identifier)
    if api_key is not None or safety_identifier is not None:
        raise ValueError("Pass either 'provider' or OpenAI credentials, not both.")
    return provider


class _RealtimeWebSocket:
    def __init__(
        self,
        provider: ports.Provider,
        session_type: SessionType,
        model: str,
    ) -> None:
        self._provider = provider
        self._session_type = session_type
        self._model = model
        self._connection: Any | None = None

    @property
    def is_connected(self) -> bool:
        return self._connection is not None

    async def connect(self) -> None:
        if self._connection is not None:
            await self.close()
        self._connection = await _connect_websocket(
            self._provider.build_url(self._session_type, self._model),
            self._provider.build_headers(),
        )

    async def send(self, message: RealtimeClientMessage) -> None:
        if self._connection is None:
            raise RuntimeError("Realtime session is not connected.")
        await self._connection.send(json.dumps(message.model_dump(mode="json")))

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        if self._connection is None:
            raise RuntimeError("Realtime session is not connected.")
        async for message in self._connection:
            payload = json.loads(message)
            if not isinstance(payload, dict):
                raise ValueError("Realtime server event must be a JSON object.")
            yield payload

    async def close(self) -> None:
        if self._connection is None:
            return
        connection = self._connection
        self._connection = None
        await connection.close()


class _RealtimeStreamer[EventT: (TranscriptionEvent, TranslationEvent)]:
    def __init__(
        self,
        *,
        spec: RealtimeSessionSpec[EventT],
        session_update: RealtimeSessionUpdate,
        audio_input: ports.AudioInput | None,
        provider: ports.Provider,
        model: str,
    ) -> None:
        self._resampler: _PcmResampler | None = None
        self._audio_send_lock = asyncio.Lock()
        self._startup_task: asyncio.Task[None] | None = None
        self._stop_lock = asyncio.Lock()
        self._spec: RealtimeSessionSpec[EventT] = spec
        self._session_update = session_update
        self._audio_input = (
            audio_input if audio_input is not None else MicrophoneInput()
        )
        self._connection = _RealtimeWebSocket(provider, spec.session_type, model)
        self._sender_task: asyncio.Task[None] | None = None
        self._sender_error: Exception | None = None
        self._stream_taken = False
        self._session_started = False
        self._stop_called = False
        self._input_finished = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.stop()

    def stream(self) -> AsyncIterator[EventT]:
        if self._stream_taken:
            raise RuntimeError("Realtime sessions are single-use.")
        if self._stop_called:
            raise RuntimeError("Realtime session has already been stopped.")
        self._stream_taken = True
        return self._stream_events()

    async def stop(self) -> None:
        async with self._stop_lock:
            if self._stop_called:
                return
            self._stop_called = True
            try:
                if self._startup_task is not None and not self._startup_task.done():
                    self._startup_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await self._startup_task
                await self._audio_input.stop()
            finally:
                try:
                    if self._sender_task is not None and not self._sender_task.done():
                        self._sender_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await self._sender_task
                finally:
                    self._sender_task = None
                    await self._connection.close()

    async def _start(self) -> None:
        sample_rate = self._audio_input.sample_rate
        if sample_rate != PCM_SAMPLE_RATE:
            self._resampler = await asyncio.to_thread(_PcmResampler, sample_rate)
        await self._connection.connect()
        await self._connection.send(self._session_update)
        await self._audio_input.start()
        self._session_started = True

    async def _stream_events(self) -> AsyncIterator[EventT]:
        if self._stop_called:
            return
        final_event = None
        try:
            self._startup_task = asyncio.create_task(self._start())
            try:
                await self._startup_task
            except asyncio.CancelledError:
                if self._stop_called:
                    return
                raise
            if self._stop_called:
                return
            self._sender_task = asyncio.create_task(self._send_audio())
            yield cast(EventT, SessionConnected())
            if self._stop_called:
                return
            if self._sender_error is not None:
                raise self._sender_error
            async for payload in self._connection.events():
                event = self._parse_event(payload)
                if self._is_final_event(event):
                    final_event = event
                    break
                if event is not None:
                    yield event
            if self._sender_error is not None:
                raise self._sender_error
        finally:
            await self.stop()
        if final_event is not None:
            yield final_event

    def _parse_event(self, payload: dict[str, Any]) -> EventT | None:
        return self._spec.parse_event(payload)

    def _is_final_event(self, event: EventT | None) -> bool:
        return event is not None and self._spec.is_final_event(
            event, input_finished=self._input_finished
        )

    async def _finish_input(self) -> None:
        await self._connection.send(self._spec.input_finished())

    async def _send_chunk(self, chunk: bytes) -> None:
        if chunk:
            await self._connection.send(self._spec.audio_append.from_audio(chunk))

    async def _drain_resampler(self) -> None:
        if self._resampler is not None:
            await self._send_chunk(self._resampler.drain())

    async def _send_audio(self) -> None:
        try:
            async for chunk in self._audio_input.stream_chunks():
                async with self._audio_send_lock:
                    if self._stop_called or not self._connection.is_connected:
                        return
                    if chunk and self._resampler is not None:
                        chunk = self._resampler.convert(chunk)
                    await self._send_chunk(chunk)
            async with self._audio_send_lock:
                self._input_finished = True
                if not self._stop_called and self._connection.is_connected:
                    await self._drain_resampler()
                    await self._finish_input()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Close the socket to wake the receiver so it can raise the sender's error.
            self._sender_error = exc
            await self._connection.close()


class Transcriber(
    _RealtimeStreamer[TranscriptionEvent],
    ports.Transcription,
):
    def __init__(
        self,
        *,
        audio_input: ports.AudioInput | None = None,
        provider: ports.Provider | None = None,
        api_key: str | None = None,
        safety_identifier: str | None = None,
        single_turn: bool = False,
        **options: Unpack[TranscriptionOptions],
    ) -> None:
        self.options = TranscriptionConfig(**options)
        resolved_provider = _resolve_provider(provider, api_key, safety_identifier)
        self._pending_transcriptions: set[str] = set()
        self._single_turn = single_turn
        self._turn_started = False
        self._turn_item_id: str | None = None
        self._input_cleared = False
        self._has_pending_audio = False
        super().__init__(
            spec=TRANSCRIPTION_SPEC,
            session_update=RealtimeTranscriptionSessionUpdate.from_config(self.options),
            audio_input=audio_input,
            provider=resolved_provider,
            model=self.options.model,
        )

    async def flush(self) -> None:
        async with self._audio_send_lock:
            if not self._session_started:
                raise RuntimeError("Cannot flush before stream() has started.")
            if not self._connection.is_connected:
                raise RuntimeError(
                    "Cannot flush after the realtime session has closed."
                )
            await self._drain_resampler()
            await self._commit_audio()

    async def _send_chunk(self, chunk: bytes) -> None:
        if chunk:
            await super()._send_chunk(chunk)
            self._has_pending_audio = True

    async def _commit_audio(self, *, event_id: str | None = None) -> None:
        if self._has_pending_audio:
            await self._connection.send(
                RealtimeTranscriptionAudioCommit(event_id=event_id)
            )
            self._has_pending_audio = False

    def _parse_event(self, payload: dict[str, Any]) -> TranscriptionEvent | None:
        if self._single_turn and not self._is_first_turn_event(payload):
            return None
        match payload.get("type"):
            case "input_audio_buffer.committed":
                self._pending_transcriptions.add(payload["item_id"])
            case "input_audio_buffer.cleared":
                self._input_cleared = True
            case "conversation.item.input_audio_transcription.completed":
                self._pending_transcriptions.discard(payload["item_id"])
            case "conversation.item.input_audio_transcription.failed":
                raise RuntimeError(payload["error"]["message"])
        event = self._spec.parse_event(payload)
        # Server-side VAD can commit before the final manual commit arrives.
        if (
            isinstance(event, Error)
            and event.error.event_id == _FINAL_COMMIT_ID
            and event.error.code == "input_audio_buffer_commit_empty"
        ):
            return None
        return event

    def _is_first_turn_event(self, payload: dict[str, Any]) -> bool:
        match payload.get("type"):
            case "input_audio_buffer.speech_started":
                if self._turn_started or self._turn_item_id is not None:
                    return False
                self._turn_started = True
            case "input_audio_buffer.committed" if self._turn_item_id is None:
                # Manual commits during VAD can assign a different item ID.
                self._turn_item_id = payload["item_id"]
        return (
            self._turn_item_id is None
            or payload.get("item_id", self._turn_item_id) == self._turn_item_id
        )

    def _is_final_event(self, event: TranscriptionEvent | None) -> bool:
        if self._single_turn and isinstance(event, TranscriptCompleted):
            return True
        return (
            self._input_finished
            and self._input_cleared
            and not self._pending_transcriptions
        )

    async def _finish_input(self) -> None:
        if self._turn_item_id is not None:
            return
        event_id = _FINAL_COMMIT_ID if self.options.turn_detection is not None else None
        await self._commit_audio(event_id=event_id)
        # The clear acknowledgement is a barrier after the final commit. Drain
        # every committed item, whose transcription may complete out of order.
        await self._connection.send(RealtimeTranscriptionAudioClear())


class Translator(
    _RealtimeStreamer[TranslationEvent],
    ports.Translation,
):
    def __init__(
        self,
        *,
        audio_input: ports.AudioInput | None = None,
        provider: ports.Provider | None = None,
        api_key: str | None = None,
        safety_identifier: str | None = None,
        **options: Unpack[TranslationOptions],
    ) -> None:
        self.options = TranslationConfig(**options)
        resolved_provider = _resolve_provider(provider, api_key, safety_identifier)
        super().__init__(
            spec=TRANSLATION_SPEC,
            session_update=RealtimeTranslationSessionUpdate.from_config(self.options),
            audio_input=audio_input,
            provider=resolved_provider,
            model=self.options.model,
        )
