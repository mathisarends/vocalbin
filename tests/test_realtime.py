import asyncio
import base64
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

from vocalbin.openai import realtime
from vocalbin.openai.realtime import (
    AudioStreamInput,
    MicrophoneInput,
    OpenAIProvider,
    SemanticVadConfig,
    SessionType,
    Transcriber,
    Translator,
)


async def chunks(*values: bytes) -> AsyncIterator[bytes]:
    for value in values:
        yield value


class DummyProvider(realtime.ports.Provider):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def build_url(
        self,
        session_type: SessionType,
        model: str,
    ) -> str:
        self.calls.append((session_type, model))
        return f"ws://test/{session_type}"

    def build_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer test"}


class FakeConnection:
    def __init__(
        self,
        messages: list[object] | None = None,
        *,
        wait_until_closed: bool = False,
    ) -> None:
        self.messages = list(messages or [])
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._wait_until_closed = wait_until_closed
        self._closed = asyncio.Event()
        self._message_sent = asyncio.Event()

    def __aiter__(self) -> "FakeConnection":
        return self

    async def __anext__(self) -> str:
        await asyncio.sleep(0)
        if self.messages:
            return json.dumps(self.messages.pop(0))
        if self._wait_until_closed and not self.closed:
            await self._closed.wait()
        raise StopAsyncIteration

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))
        self._message_sent.set()

    async def wait_until_sent(self, kind: str) -> None:
        async with asyncio.timeout(5):
            while all(message["type"] != kind for message in self.sent):
                self._message_sent.clear()
                await self._message_sent.wait()

    async def close(self) -> None:
        self.closed = True
        self._closed.set()


def install_websockets(monkeypatch: pytest.MonkeyPatch, connect: Any) -> None:
    monkeypatch.setitem(
        sys.modules, "websockets.asyncio.client", SimpleNamespace(connect=connect)
    )


def install_connection(
    monkeypatch: pytest.MonkeyPatch,
    *connections: FakeConnection,
) -> None:
    remaining = list(connections)

    async def connect(
        url: str, *, additional_headers: dict[str, str]
    ) -> FakeConnection:
        assert url.startswith("ws://test/")
        assert additional_headers == {"Authorization": "Bearer test"}
        return remaining.pop(0)

    install_websockets(monkeypatch, connect)


@pytest.fixture
def openai_handshakes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    handshakes: list[dict[str, str]] = []

    async def connect(
        url: str, *, additional_headers: dict[str, str]
    ) -> FakeConnection:
        assert url.startswith("wss://api.openai.com/")
        handshakes.append(additional_headers)
        return FakeConnection(wait_until_closed=True)

    install_websockets(monkeypatch, connect)
    return handshakes


async def activates(
    session: Transcriber | Translator, audio_input: realtime.ports.AudioInput
) -> bool:
    assert not audio_input.is_active
    async with session:
        assert isinstance(
            await anext(session.stream()), realtime.events.SessionConnected
        )
        return audio_input.is_active


async def test_realtime_keeps_falsy_audio_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EmptyInput(AudioStreamInput):
        def __len__(self) -> int:
            return 0

    install_connection(monkeypatch, FakeConnection(), FakeConnection())
    source = EmptyInput(chunks())
    transcriber = Transcriber(audio_input=source, provider=DummyProvider())
    translator = Translator(
        target_language="en", audio_input=source, provider=DummyProvider()
    )
    assert await activates(transcriber, source)
    assert await activates(translator, source)


async def test_realtime_transcriber_takes_its_options_as_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_connection(monkeypatch, FakeConnection())
    audio_input = AudioStreamInput(chunks())

    service = Transcriber(
        model="gpt-4o-transcribe",
        language=" de ",
        noise_reduction=None,
        turn_detection=SemanticVadConfig(eagerness="high"),
        include_logprobs=True,
        audio_input=audio_input,
        provider=DummyProvider(),
    )

    assert service.options.language == "de"
    assert service.options.noise_reduction is None
    assert service.options.turn_detection == SemanticVadConfig(eagerness="high")
    assert service.options.include_logprobs is True
    assert await activates(service, audio_input)


async def test_realtime_transcriber_builds_a_provider_from_credentials(
    openai_handshakes: list[dict[str, str]],
) -> None:
    audio_input = AudioStreamInput(chunks())
    service = Transcriber(
        delay="high",
        api_key="key",
        safety_identifier="user-1",
        audio_input=audio_input,
    )

    assert service.options.model == "gpt-realtime-whisper"
    assert service.options.delay == "high"
    assert service.options.turn_detection is None
    assert await activates(service, audio_input)
    assert openai_handshakes == [
        {"Authorization": "Bearer key", "OpenAI-Safety-Identifier": "user-1"}
    ]


async def test_realtime_translator_takes_its_options_as_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_connection(monkeypatch, FakeConnection())
    audio_input = AudioStreamInput(chunks())

    service = Translator(
        target_language="de",
        noise_reduction=None,
        include_source_transcript=False,
        audio_input=audio_input,
        provider=DummyProvider(),
    )

    assert service.options.target_language == "de"
    assert service.options.noise_reduction is None
    assert service.options.include_source_transcript is False
    assert await activates(service, audio_input)

    with pytest.raises(ValidationError, match="target_language"):
        cast(Any, Translator)(provider=DummyProvider())
    with pytest.raises(ValidationError, match="voice"):
        cast(Any, Transcriber)(voice="cedar", provider=DummyProvider())


async def test_realtime_translator_builds_a_provider_from_credentials(
    openai_handshakes: list[dict[str, str]],
) -> None:
    audio_input = AudioStreamInput(chunks())
    service = Translator(
        target_language="fr",
        api_key="key",
        safety_identifier="user-2",
        audio_input=audio_input,
    )

    assert service.options.include_source_transcript is True
    assert await activates(service, audio_input)
    assert openai_handshakes == [
        {"Authorization": "Bearer key", "OpenAI-Safety-Identifier": "user-2"}
    ]


def test_openai_realtime_provider_builds_urls_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OpenAIProvider(
        "key",
        safety_identifier="hashed-user",
        base_url="wss://example.test/v1/realtime/",
    )

    assert provider.build_url("transcription", "ignored") == (
        "wss://example.test/v1/realtime?intent=transcription"
    )
    assert provider.build_url("translation", "gpt-realtime-translate") == (
        "wss://example.test/v1/realtime/translations?model=gpt-realtime-translate"
    )
    assert provider.build_headers() == {
        "Authorization": "Bearer key",
        "OpenAI-Safety-Identifier": "hashed-user",
    }

    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    environment_provider = OpenAIProvider()
    assert environment_provider.build_headers() == {
        "Authorization": "Bearer environment-key"
    }

    with pytest.raises(ValueError, match="must not be blank"):
        OpenAIProvider("key", safety_identifier=" ")


def realtime_websocket(
    provider: realtime.ports.Provider,
) -> realtime.websocket.RealtimeWebSocket:
    return realtime.websocket.RealtimeWebSocket(
        provider, "transcription", "gpt-realtime-whisper"
    )


async def test_realtime_websocket_connects_through_the_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    expected = FakeConnection()

    async def connect(
        url: str, *, additional_headers: dict[str, str]
    ) -> FakeConnection:
        calls.append((url, additional_headers))
        return expected

    install_websockets(monkeypatch, connect)
    websocket = realtime_websocket(DummyProvider())

    await websocket.connect()
    await websocket.send(realtime.messages.RealtimeTranscriptionAudioCommit())

    assert expected.sent == [{"type": "input_audio_buffer.commit"}]
    assert calls == [("ws://test/transcription", {"Authorization": "Bearer test"})]


async def test_realtime_websocket_explains_the_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", None)

    with pytest.raises(ImportError, match=r"vocalbin\[realtime\]"):
        await realtime_websocket(DummyProvider()).connect()


async def test_realtime_websocket_connects_sends_reads_and_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = DummyProvider()
    first = FakeConnection()
    second = FakeConnection([{"type": "known"}])
    install_connection(monkeypatch, first, second)
    websocket = realtime_websocket(provider)

    assert websocket.is_connected is False
    await websocket.connect()
    await websocket.connect()
    await websocket.send(realtime.messages.RealtimeTranscriptionAudioCommit())
    assert [event async for event in websocket.events()] == [{"type": "known"}]
    await websocket.close()
    await websocket.close()

    assert first.closed is True
    assert second.sent == [{"type": "input_audio_buffer.commit"}]
    assert second.closed is True
    assert provider.calls == [
        ("transcription", "gpt-realtime-whisper"),
        ("transcription", "gpt-realtime-whisper"),
    ]

    with pytest.raises(RuntimeError, match="not connected"):
        await websocket.send(realtime.messages.RealtimeTranscriptionAudioCommit())
    with pytest.raises(RuntimeError, match="not connected"):
        await anext(websocket.events())


async def test_realtime_websocket_rejects_non_object_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection([["not", "an", "object"]])
    install_connection(monkeypatch, connection)
    websocket = realtime.websocket.RealtimeWebSocket(
        DummyProvider(),
        "translation",
        "gpt-realtime-translate",
    )
    await websocket.connect()

    with pytest.raises(ValueError, match="JSON object"):
        await anext(websocket.events())

    await websocket.close()


async def test_realtime_transcriber_streams_and_maps_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection(
        [
            {"type": "session.created"},
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "event_id": "evt-1",
                "item_id": "item-1",
                "delta": "Hal",
                "logprobs": [{"token": "Hal", "logprob": -0.1, "bytes": [72, 97]}],
            },
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "item-1",
                "audio_start_ms": 20,
            },
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": "item-1",
                "audio_end_ms": 420,
            },
            {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "message": "retry",
                    "code": "temporary",
                    "event_id": "client-1",
                    "param": "audio",
                },
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": "evt-2",
                "item_id": "item-1",
                "transcript": "Hallo",
                "logprobs": [],
                "usage": {"type": "duration", "seconds": 0.4},
            },
        ]
    )
    install_connection(monkeypatch, connection)
    service = Transcriber(
        model="gpt-4o-transcribe",
        language="de",
        noise_reduction=None,
        turn_detection=SemanticVadConfig(eagerness="high"),
        include_logprobs=True,
        audio_input=AudioStreamInput(chunks(b"", b"pcm")),
        provider=DummyProvider(),
    )

    received_events = [event async for event in service.stream()]

    assert isinstance(received_events[0], realtime.events.SessionConnected)
    assert isinstance(received_events[1], realtime.events.TranscriptDelta)
    assert received_events[1].delta == "Hal"
    assert received_events[1].logprobs == (
        realtime.events.Logprob(token="Hal", logprob=-0.1, bytes=(72, 97)),
    )
    assert isinstance(received_events[2], realtime.events.SpeechStarted)
    assert isinstance(received_events[3], realtime.events.SpeechStopped)
    assert isinstance(received_events[4], realtime.events.Error)
    assert str(received_events[4].error) == "[server_error] retry"
    assert isinstance(received_events[5], realtime.events.TranscriptCompleted)
    assert received_events[5].transcript == "Hallo"
    assert connection.sent == [
        {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {
                            "model": "gpt-4o-transcribe",
                            "language": "de",
                        },
                        "turn_detection": {
                            "type": "semantic_vad",
                            "eagerness": "high",
                        },
                        "noise_reduction": None,
                    }
                },
                "include": ["item.input_audio_transcription.logprobs"],
            },
        },
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"pcm").decode("ascii"),
        },
        {"type": "input_audio_buffer.commit", "event_id": "vocalbin-final-commit"},
        {"type": "input_audio_buffer.clear"},
    ]
    assert connection.closed is True


async def test_realtime_translator_streams_audio_and_transcripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded_audio = base64.b64encode(b"translated").decode("ascii")
    connection = FakeConnection(
        [
            {"type": "session.created"},
            {
                "type": "session.input_transcript.delta",
                "event_id": "evt-1",
                "delta": "hello",
                "elapsed_ms": 200,
            },
            {
                "type": "session.output_transcript.delta",
                "event_id": "evt-2",
                "delta": "hallo",
                "elapsed_ms": 400,
            },
            {
                "type": "session.output_audio.delta",
                "event_id": "evt-3",
                "delta": encoded_audio,
                "elapsed_ms": 400,
                "sample_rate": 16000,
                "channels": 2,
                "format": "pcm16",
            },
            {
                "type": "error",
                "error": {"type": "server_error", "message": "recoverable"},
            },
            {"type": "session.closed", "event_id": "evt-4"},
        ]
    )
    install_connection(monkeypatch, connection)
    service = Translator(
        target_language="de",
        noise_reduction=None,
        include_source_transcript=False,
        audio_input=AudioStreamInput(chunks(b"pcm")),
        provider=DummyProvider(),
    )

    received_events = [event async for event in service.stream()]

    assert isinstance(received_events[0], realtime.events.SessionConnected)
    assert received_events[1] == realtime.events.SourceTranscriptDelta(
        delta="hello", elapsed_ms=200, event_id="evt-1"
    )
    assert received_events[2] == realtime.events.TranslationTranscriptDelta(
        delta="hallo", elapsed_ms=400, event_id="evt-2"
    )
    assert received_events[3] == realtime.events.TranslationAudioDelta(
        audio=b"translated",
        elapsed_ms=400,
        sample_rate=16000,
        channels=2,
        event_id="evt-3",
    )
    assert isinstance(received_events[4], realtime.events.Error)
    assert received_events[5] == realtime.events.TranslationClosed(event_id="evt-4")
    assert connection.sent == [
        {
            "type": "session.update",
            "session": {
                "audio": {
                    "input": {
                        "transcription": None,
                        "noise_reduction": None,
                    },
                    "output": {"language": "de"},
                }
            },
        },
        {
            "type": "session.input_audio_buffer.append",
            "audio": base64.b64encode(b"pcm").decode("ascii"),
        },
        {"type": "session.close"},
    ]


class BlockingAudioInput(realtime.ports.AudioInput):
    def __init__(self) -> None:
        self.started = False
        self.stop_calls = 0
        self.reading_ended = False
        self.wait = asyncio.Event()

    @property
    def is_active(self) -> bool:
        return self.started

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stop_calls += 1
        self.started = False

    async def stream_chunks(self) -> AsyncIterator[bytes]:
        try:
            await self.wait.wait()
            yield b"late"
        finally:
            self.reading_ended = True


class AudioReleasedByStop(BlockingAudioInput):
    def __init__(self, *remaining: bytes) -> None:
        super().__init__()
        self.remaining = remaining
        self.remaining_read = False

    async def stop(self) -> None:
        await super().stop()
        self.wait.set()
        await asyncio.sleep(0)

    async def stream_chunks(self) -> AsyncIterator[bytes]:
        await self.wait.wait()
        self.remaining_read = True
        for chunk in self.remaining:
            yield chunk


async def test_transcriber_flush_and_lifecycle_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before_start = Transcriber(
        audio_input=AudioStreamInput(chunks()),
        provider=DummyProvider(),
    )
    with pytest.raises(RuntimeError, match="before stream"):
        await before_start.flush()
    await before_start.stop()
    await before_start.stop()
    with pytest.raises(RuntimeError, match="already been stopped"):
        before_start.stream()

    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    audio_input = BlockingAudioInput()
    service = Transcriber(
        audio_input=audio_input,
        provider=DummyProvider(),
    )
    stream = service.stream()
    assert isinstance(await anext(stream), realtime.events.SessionConnected)

    with pytest.raises(RuntimeError, match="single-use"):
        service.stream()
    await service.flush()
    await service.stop()
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    with pytest.raises(RuntimeError, match="has closed"):
        await service.flush()

    assert [message["type"] for message in connection.sent] == ["session.update"]
    assert audio_input.stop_calls == 1


async def test_sender_errors_are_raised_by_event_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken_source() -> AsyncIterator[bytes]:
        if False:
            yield b""
        raise RuntimeError("audio failed")

    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    service = Translator(
        target_language="fr",
        audio_input=AudioStreamInput(broken_source()),
        provider=DummyProvider(),
    )
    stream = service.stream()
    assert isinstance(await anext(stream), realtime.events.SessionConnected)

    with pytest.raises(RuntimeError, match="audio failed"):
        await anext(stream)

    assert connection.closed is True


@pytest.mark.parametrize(
    "remaining",
    [pytest.param([b"late"], id="late-chunk"), pytest.param([], id="input-ends")],
)
async def test_audio_released_while_stopping_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, remaining: list[bytes]
) -> None:
    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    audio_input = AudioReleasedByStop(*remaining)
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())
    stream = service.stream()
    assert isinstance(await anext(stream), realtime.events.SessionConnected)
    await asyncio.sleep(0)

    await service.stop()

    assert audio_input.remaining_read
    assert [message["type"] for message in connection.sent] == ["session.update"]
    assert await anext(stream, None) is None


async def test_cancelled_audio_source_is_not_reported_as_a_sender_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = asyncio.Event()

    async def cancelled_source() -> AsyncIterator[bytes]:
        if False:
            yield b""
        cancelled.set()
        raise asyncio.CancelledError

    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    service = Transcriber(
        audio_input=AudioStreamInput(cancelled_source()),
        provider=DummyProvider(),
    )
    async with service, asyncio.timeout(5):
        stream = service.stream()
        assert isinstance(await anext(stream), realtime.events.SessionConnected)
        await cancelled.wait()
        assert not connection.closed
        await service.stop()
        assert await anext(stream, None) is None

    assert [message["type"] for message in connection.sent] == ["session.update"]


class FakeInputDevice:
    def __init__(self) -> None:
        self.starts = 0

    def open(self, **kwargs: Any) -> "FakeInputDevice":
        return self

    def start(self) -> None:
        self.starts += 1

    def read(self, chunk_size: int) -> tuple[bytes, bool]:
        return b"", False

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


async def test_context_manager_and_default_realtime_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = FakeInputDevice()
    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(RawInputStream=device.open)
    )
    transcription = FakeConnection(wait_until_closed=True)
    translation = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, transcription, translation)
    transcriber = Transcriber(provider=DummyProvider())
    translator = Translator(
        target_language="es", noise_reduction="near_field", provider=DummyProvider()
    )

    async with transcriber as entered:
        assert entered is transcriber
        await anext(transcriber.stream())
        assert device.starts == 1
    await anext(translator.stream())
    assert device.starts == 2
    await translator.stop()

    transcriber_update = transcription.sent[0]
    translator_update = translation.sent[0]
    assert transcriber_update["session"]["audio"]["input"]["noise_reduction"] == {
        "type": "far_field"
    }
    assert translator_update["session"]["audio"] == {
        "input": {
            "transcription": {"model": "gpt-realtime-whisper"},
            "noise_reduction": {"type": "near_field"},
        },
        "output": {"language": "es"},
    }


def test_transcriber_rejects_a_provider_with_credentials() -> None:
    with pytest.raises(ValueError, match="either 'provider'"):
        Transcriber(provider=DummyProvider(), api_key="key")


def test_translator_rejects_a_provider_with_credentials() -> None:
    with pytest.raises(ValueError, match="either 'provider'"):
        Translator(
            target_language="en",
            provider=DummyProvider(),
            safety_identifier="user",
        )


def test_event_mappers_preserve_defaults_and_ignore_unknown_events() -> None:
    audio = realtime.base.TRANSLATION_SPEC.parse_event(
        {
            "type": "session.output_audio.delta",
            "delta": base64.b64encode(b"audio").decode("ascii"),
        }
    )

    assert audio == realtime.events.TranslationAudioDelta(audio=b"audio")
    assert realtime.base.TRANSLATION_SPEC.parse_event({"type": "unknown"}) is None
    assert realtime.base.TRANSCRIPTION_SPEC.parse_event({"type": "unknown"}) is None

    with pytest.raises(ValidationError):
        realtime.base.TRANSCRIPTION_SPEC.parse_event(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": "missing item id",
            }
        )


@pytest.mark.parametrize(
    "completion_order",
    [
        pytest.param(("first", "second"), id="in-order"),
        pytest.param(("second", "first"), id="out-of-order"),
    ],
)
@pytest.mark.parametrize("barrier_position", [0, 1, 2])
async def test_transcriber_drains_all_committed_turns(
    monkeypatch: pytest.MonkeyPatch,
    completion_order: tuple[str, str],
    barrier_position: int,
) -> None:
    completed = [
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": item,
            "transcript": item,
        }
        for item in completion_order
    ]
    completed.insert(barrier_position, {"type": "input_audio_buffer.cleared"})
    connection = FakeConnection(
        [
            {"type": "input_audio_buffer.committed", "item_id": "first"},
            {"type": "input_audio_buffer.committed", "item_id": "second"},
            *completed,
        ],
        wait_until_closed=True,
    )
    install_connection(monkeypatch, connection)
    service = Transcriber(
        audio_input=AudioStreamInput(chunks(b"audio")), provider=DummyProvider()
    )

    async def collect():
        return [event async for event in service.stream()]

    received = await asyncio.wait_for(collect(), timeout=1)
    assert [
        event.transcript
        for event in received
        if isinstance(event, realtime.events.TranscriptCompleted)
    ] == list(completion_order)
    assert connection.closed


async def test_transcriber_waits_for_final_commit_after_an_earlier_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection(
        [
            {"type": "input_audio_buffer.committed", "item_id": "first"},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "first",
                "transcript": "first",
            },
            {"type": "input_audio_buffer.committed", "item_id": "second"},
            {"type": "input_audio_buffer.cleared"},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "second",
                "transcript": "second",
            },
        ],
        wait_until_closed=True,
    )
    install_connection(monkeypatch, connection)
    service = Transcriber(
        audio_input=AudioStreamInput(chunks(b"audio")), provider=DummyProvider()
    )

    async def collect():
        return [event async for event in service.stream()]

    received = await asyncio.wait_for(collect(), timeout=1)
    assert [
        event.transcript
        for event in received
        if isinstance(event, realtime.events.TranscriptCompleted)
    ] == ["first", "second"]


async def test_transcriber_does_not_commit_again_when_input_ends_after_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    appended = asyncio.Event()
    end_input = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        yield b"audio"
        appended.set()
        await end_input.wait()

    connection = FakeConnection([{"type": "input_audio_buffer.cleared"}])
    install_connection(monkeypatch, connection)
    async with (
        asyncio.timeout(5),
        Transcriber(
            audio_input=AudioStreamInput(source()), provider=DummyProvider()
        ) as service,
    ):
        stream = service.stream()
        assert isinstance(await anext(stream), realtime.events.SessionConnected)
        await appended.wait()
        await service.flush()
        end_input.set()
        assert [event async for event in stream] == []

    assert [message["type"] for message in connection.sent] == [
        "session.update",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "input_audio_buffer.clear",
    ]


async def test_single_turn_waits_for_server_commit_when_audio_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    end_input = asyncio.Event()
    input_ended = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        yield b"audio"
        await end_input.wait()
        input_ended.set()

    connection = FakeConnection(
        [
            {"type": "input_audio_buffer.committed", "item_id": "first"},
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": "first",
                "audio_end_ms": 400,
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "first",
                "transcript": "Hallo.",
            },
        ]
    )
    install_connection(monkeypatch, connection)
    async with (
        asyncio.timeout(5),
        Transcriber(
            audio_input=AudioStreamInput(source()),
            model="gpt-transcribe",
            turn_detection=SemanticVadConfig(),
            provider=DummyProvider(),
            single_turn=True,
        ) as service,
    ):
        stream = service.stream()
        assert await anext(stream) == realtime.events.SessionConnected()
        assert await anext(stream) == realtime.events.SpeechStopped(
            item_id="first", audio_end_ms=400
        )
        end_input.set()
        await input_ended.wait()
        assert await anext(stream) == realtime.events.TranscriptCompleted(
            item_id="first", transcript="Hallo."
        )
        assert connection.closed

    assert [message["type"] for message in connection.sent] == [
        "session.update",
        "input_audio_buffer.append",
    ]


async def test_transcriber_ignores_only_its_empty_final_commit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    final_commit = {
        "type": "input_audio_buffer.commit",
        "event_id": "vocalbin-final-commit",
    }

    def error(code: str, event_id: str) -> dict[str, Any]:
        return {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": code,
                "code": code,
                "event_id": event_id,
            },
        }

    connection = FakeConnection(
        [
            error("input_audio_buffer_commit_empty", final_commit["event_id"]),
            error("input_audio_buffer_commit_empty", "manual-commit"),
            error("other_error", final_commit["event_id"]),
            {"type": "input_audio_buffer.cleared"},
        ],
        wait_until_closed=True,
    )
    install_connection(monkeypatch, connection)
    service = Transcriber(
        audio_input=AudioStreamInput(chunks(b"audio")),
        model="gpt-4o-transcribe",
        turn_detection=SemanticVadConfig(),
        provider=DummyProvider(),
    )

    async with asyncio.timeout(5):
        received = [event async for event in service.stream()]

    assert [
        (event.error.code, event.error.event_id)
        for event in received
        if isinstance(event, realtime.events.Error)
    ] == [
        ("input_audio_buffer_commit_empty", "manual-commit"),
        ("other_error", final_commit["event_id"]),
    ]
    assert final_commit in connection.sent
    assert connection.closed


async def test_transcriber_raises_for_failed_committed_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection(
        [
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": "first",
                "error": {"message": "transcription failed"},
            },
        ]
    )
    install_connection(monkeypatch, connection)
    service = Transcriber(
        audio_input=AudioStreamInput(chunks(b"audio")), provider=DummyProvider()
    )
    with pytest.raises(RuntimeError, match="transcription failed"):
        async for _ in service.stream():
            pass
    assert connection.closed


async def fail_startup(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("startup failed")


async def test_realtime_handshake_failure_releases_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_websockets(monkeypatch, fail_startup)
    audio_input = BlockingAudioInput()
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())

    with pytest.raises(RuntimeError, match="startup failed"):
        await anext(service.stream())

    assert audio_input.stop_calls == 1
    with pytest.raises(RuntimeError, match="before stream"):
        await service.flush()


async def test_realtime_session_update_failure_releases_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(connection, "send", fail_startup)
    install_connection(monkeypatch, connection)
    audio_input = BlockingAudioInput()
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())

    with pytest.raises(RuntimeError, match="startup failed"):
        await anext(service.stream())

    assert audio_input.stop_calls == 1
    assert connection.closed


async def test_realtime_audio_start_failure_releases_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    install_connection(monkeypatch, connection)
    audio_input = BlockingAudioInput()
    monkeypatch.setattr(audio_input, "start", fail_startup)
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())

    with pytest.raises(RuntimeError, match="startup failed"):
        await anext(service.stream())

    assert audio_input.stop_calls == 1
    assert connection.closed


async def test_realtime_cancelled_startup_closes_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    install_connection(monkeypatch, connection)
    audio_input = BlockingAudioInput()
    started = asyncio.Event()

    async def start() -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(audio_input, "start", start)
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())
    task = asyncio.create_task(anext(service.stream()))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert connection.closed
    assert audio_input.stop_calls == 1


async def test_realtime_cleanup_closes_socket_when_audio_stop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    audio_input = BlockingAudioInput()

    async def stop() -> None:
        raise RuntimeError("audio stop failed")

    monkeypatch.setattr(audio_input, "stop", stop)
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())
    stream = service.stream()
    await anext(stream)
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="audio stop failed"):
        await service.stop()
    assert connection.closed
    assert audio_input.reading_ended
    await stream.aclose()


async def test_stop_before_first_iteration_skips_startup() -> None:
    source = BlockingAudioInput()
    provider = DummyProvider()
    session = Transcriber(audio_input=source, provider=provider)
    stream = session.stream()
    await session.stop()
    assert await anext(stream, None) is None
    assert not source.started
    assert provider.calls == []


async def test_stop_interrupts_realtime_handshake(monkeypatch: pytest.MonkeyPatch):
    started = asyncio.Event()

    async def connect(url: str, *, additional_headers: dict[str, str]) -> None:
        started.set()
        await asyncio.Event().wait()

    install_websockets(monkeypatch, connect)
    source = BlockingAudioInput()
    session = Transcriber(audio_input=source, provider=DummyProvider())
    reading = asyncio.create_task(anext(session.stream(), None))
    async with asyncio.timeout(2):
        await started.wait()
        await session.stop()
        assert await reading is None
    assert not source.started


class FiniteMicrophone(MicrophoneInput):
    def __init__(self, sample_rate: int, source: AsyncIterator[bytes]) -> None:
        super().__init__(sample_rate=sample_rate)
        self.source = source

    async def start(self) -> None:
        pass

    def stream_chunks(self) -> AsyncIterator[bytes]:
        return self.source


def tone(rate: int, *, frequency: int, amplitude: int) -> np.ndarray:
    time = np.arange(rate // 5) / rate
    return amplitude * np.sin(2 * np.pi * frequency * time)


@dataclass(frozen=True)
class SessionMessages:
    session: type[Transcriber | Translator]
    options: dict[str, str]
    append: str
    finished: tuple[str, ...]


TRANSCRIPTION = SessionMessages(
    session=Transcriber,
    options={},
    append="input_audio_buffer.append",
    finished=("input_audio_buffer.commit", "input_audio_buffer.clear"),
)
TRANSLATION = SessionMessages(
    session=Translator,
    options={"target_language": "fr"},
    append="session.input_audio_buffer.append",
    finished=("session.close",),
)
each_session = pytest.mark.parametrize(
    "messages",
    [
        pytest.param(TRANSCRIPTION, id="transcription"),
        pytest.param(TRANSLATION, id="translation"),
    ],
)


async def upload_microphone(
    monkeypatch: pytest.MonkeyPatch, messages: SessionMessages, *, rate: int, pcm: bytes
) -> bytes:
    source = chunks(b"", *(pcm[i : i + 754] for i in range(0, len(pcm), 754)))
    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    session = messages.session(
        audio_input=FiniteMicrophone(rate, source),
        provider=DummyProvider(),
        **messages.options,
    )
    async with session:
        stream = session.stream()
        assert isinstance(await anext(stream), realtime.events.SessionConnected)
        await connection.wait_until_sent(messages.finished[-1])
        end_of_audio = -len(messages.finished)
        assert (
            tuple(msg["type"] for msg in connection.sent[end_of_audio:])
            == messages.finished
        )
        audio_events = connection.sent[1:end_of_audio]
        assert len(audio_events) > 1
        assert all(
            msg["type"] == messages.append and msg["audio"] for msg in audio_events
        )
        return b"".join(base64.b64decode(msg["audio"]) for msg in audio_events)


def spectrum_of_200_ms(audio: bytes) -> np.ndarray:
    output = np.frombuffer(audio, dtype="<i2")
    assert len(output) == 4800
    return abs(np.fft.rfft(output))


def spectrum_bin_of_200_ms(frequency: int) -> int:
    return frequency // 5


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
@each_session
async def test_realtime_resamples_microphone_before_finishing(
    monkeypatch: pytest.MonkeyPatch, rate: int, messages: SessionMessages
) -> None:
    pcm = tone(rate, frequency=1000, amplitude=10000).astype(np.int16).tobytes()

    audio = await upload_microphone(monkeypatch, messages, rate=rate, pcm=pcm)

    assert np.argmax(spectrum_of_200_ms(audio)) == spectrum_bin_of_200_ms(1000)


@each_session
async def test_realtime_sends_24_khz_microphone_audio_unchanged(
    monkeypatch: pytest.MonkeyPatch, messages: SessionMessages
) -> None:
    pcm = tone(24000, frequency=1000, amplitude=10000).astype(np.int16).tobytes()

    audio = await upload_microphone(monkeypatch, messages, rate=24000, pcm=pcm)

    assert audio == pcm


@each_session
async def test_realtime_resampling_removes_frequencies_above_the_target_band(
    monkeypatch: pytest.MonkeyPatch, messages: SessionMessages
) -> None:
    signal = tone(48000, frequency=1000, amplitude=10000)
    signal += tone(48000, frequency=16000, amplitude=9000)
    pcm = signal.astype(np.int16).tobytes()

    audio = await upload_microphone(monkeypatch, messages, rate=48000, pcm=pcm)

    spectrum = spectrum_of_200_ms(audio)
    tone_bin = spectrum_bin_of_200_ms(1000)
    alias_bin = spectrum_bin_of_200_ms(24000 - 16000)
    assert np.argmax(spectrum) == tone_bin
    assert spectrum[alias_bin] < spectrum[tone_bin] / 100


async def test_manual_realtime_flush_sends_buffered_samples_before_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready = asyncio.Event()
    release = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        yield b"\x10\x00" * 160
        ready.set()
        await release.wait()
        yield b"\x10\x00" * 160

    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    session = Transcriber(
        audio_input=FiniteMicrophone(16000, source()), provider=DummyProvider()
    )
    async with session, asyncio.timeout(5):
        stream = session.stream()
        assert isinstance(await anext(stream), realtime.events.SessionConnected)
        await ready.wait()
        await session.flush()
        manual_commit = len(connection.sent) - 1
        assert connection.sent[manual_commit]["type"] == "input_audio_buffer.commit"
        before_commit = connection.sent[1:manual_commit]
        assert sum(len(base64.b64decode(msg["audio"])) for msg in before_commit) == 480
        release.set()
        await connection.wait_until_sent("input_audio_buffer.clear")
        assert connection.sent[-2]["type"] == "input_audio_buffer.commit"
        after_commit = connection.sent[manual_commit + 1 : -2]
        assert sum(len(base64.b64decode(msg["audio"])) for msg in after_commit) == 480


async def test_microphone_resampling_explains_missing_audio_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "soxr", None)
    provider = DummyProvider()
    session = Transcriber(
        audio_input=MicrophoneInput(sample_rate=48000), provider=provider
    )
    with pytest.raises(ImportError, match=r"vocalbin\[audio\]"):
        await anext(session.stream())
    assert provider.calls == []


async def test_sender_error_while_consumer_is_paused(monkeypatch: pytest.MonkeyPatch):
    error = OSError("audio device disconnected")

    async def broken() -> AsyncIterator[bytes]:
        raise error
        yield b""

    connection = FakeConnection()
    install_connection(monkeypatch, connection)
    session = Transcriber(
        audio_input=AudioStreamInput(broken()), provider=DummyProvider()
    )
    stream = session.stream()
    await anext(stream)
    await connection._closed.wait()
    with pytest.raises(OSError) as raised:
        await anext(stream)
    assert raised.value is error


async def test_stop_as_microphone_finishes_startup(monkeypatch: pytest.MonkeyPatch):
    source = BlockingAudioInput()
    connection = FakeConnection()
    install_connection(monkeypatch, connection)
    session = Transcriber(audio_input=source, provider=DummyProvider())
    stopping: asyncio.Task[None] | None = None

    async def start() -> None:
        nonlocal stopping
        source.started = True
        stopping = asyncio.create_task(session.stop())

    monkeypatch.setattr(source, "start", start)
    assert await anext(session.stream(), None) is None
    assert stopping is not None
    await stopping
    assert connection.closed
    assert not source.started
