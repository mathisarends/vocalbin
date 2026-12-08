import asyncio
import base64
import json
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

import vocalbin.openai.realtime.clients as realtime_module
from vocalbin.openai.realtime import (
    AudioStreamInput,
    MicrophoneInput,
    Provider,
    SemanticVadConfig,
    SessionType,
    Transcriber,
    Translator,
    events,
    ports,
)
from vocalbin.openai.realtime.base import TRANSCRIPTION_SPEC, TRANSLATION_SPEC
from vocalbin.openai.realtime.messages import RealtimeTranscriptionAudioCommit


async def chunks(*values: bytes) -> AsyncIterator[bytes]:
    for value in values:
        yield value


class DummyProvider(ports.Provider):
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

    async def close(self) -> None:
        self.closed = True
        self._closed.set()


def install_connection(
    monkeypatch: pytest.MonkeyPatch,
    *connections: FakeConnection,
) -> None:
    remaining = list(connections)

    async def connect(url: str, headers: dict[str, str]) -> FakeConnection:
        assert url.startswith("ws://test/")
        assert headers == {"Authorization": "Bearer test"}
        return remaining.pop(0)

    monkeypatch.setattr(realtime_module, "_connect_websocket", connect)


def test_realtime_keeps_falsy_audio_input() -> None:
    class EmptyInput(AudioStreamInput):
        def __len__(self) -> int:
            return 0

    source = EmptyInput(chunks())
    transcriber = Transcriber(audio_input=source, provider=DummyProvider())
    translator = Translator(
        target_language="en", audio_input=source, provider=DummyProvider()
    )
    assert transcriber._audio_input is source
    assert translator._audio_input is source


def test_realtime_transcriber_takes_its_options_as_keywords() -> None:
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
    assert service._audio_input is audio_input

    default_service = Transcriber(
        delay="high", api_key="key", safety_identifier="user-1"
    )

    assert default_service.options.model == "gpt-realtime-whisper"
    assert default_service.options.delay == "high"
    assert default_service.options.turn_detection is None
    assert default_service._connection._provider.build_headers() == {
        "Authorization": "Bearer key",
        "OpenAI-Safety-Identifier": "user-1",
    }


def test_realtime_translator_takes_its_options_as_keywords() -> None:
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
    assert service._audio_input is audio_input

    default_service = Translator(
        target_language="fr", api_key="key", safety_identifier="user-2"
    )

    assert default_service.options.include_source_transcript is True
    assert default_service._connection._provider.build_headers() == {
        "Authorization": "Bearer key",
        "OpenAI-Safety-Identifier": "user-2",
    }

    with pytest.raises(ValidationError, match="target_language"):
        cast(Any, Translator)(provider=DummyProvider())
    with pytest.raises(ValidationError, match="voice"):
        cast(Any, Transcriber)(voice="cedar", provider=DummyProvider())


def test_openai_realtime_provider_builds_urls_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Provider(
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
    environment_provider = Provider()
    assert environment_provider.build_headers() == {
        "Authorization": "Bearer environment-key"
    }

    with pytest.raises(ValueError, match="must not be blank"):
        Provider("key", safety_identifier=" ")


async def test_connect_websocket_loads_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    expected = object()

    async def connect(url: str, additional_headers: dict[str, str]) -> object:
        calls.append((url, additional_headers))
        return expected

    def import_module(name: str) -> Any:
        assert name == "websockets.asyncio.client"
        return SimpleNamespace(connect=connect)

    monkeypatch.setattr(realtime_module.importlib, "import_module", import_module)

    result = await realtime_module._connect_websocket(
        "ws://test", {"Authorization": "Bearer key"}
    )

    assert result is expected
    assert calls == [("ws://test", {"Authorization": "Bearer key"})]


async def test_connect_websocket_explains_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def import_module(name: str) -> Any:
        assert name == "websockets.asyncio.client"
        raise ImportError

    monkeypatch.setattr(realtime_module.importlib, "import_module", import_module)

    with pytest.raises(ImportError, match=r"vocalbin\[realtime\]"):
        await realtime_module._connect_websocket("ws://test", {})


async def test_realtime_websocket_connects_sends_reads_and_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = DummyProvider()
    first = FakeConnection()
    second = FakeConnection([{"type": "known"}])
    install_connection(monkeypatch, first, second)
    websocket = realtime_module._RealtimeWebSocket(
        provider,
        "transcription",
        "gpt-realtime-whisper",
    )

    assert websocket.is_connected is False
    await websocket.connect()
    await websocket.connect()
    await websocket.send(RealtimeTranscriptionAudioCommit())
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
        await websocket.send(RealtimeTranscriptionAudioCommit())
    with pytest.raises(RuntimeError, match="not connected"):
        await anext(websocket.events())


async def test_realtime_websocket_rejects_non_object_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection([["not", "an", "object"]])
    install_connection(monkeypatch, connection)
    websocket = realtime_module._RealtimeWebSocket(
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
                "logprobs": [{"token": "Hal", "logprob": -0.1}],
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

    assert isinstance(received_events[0], events.SessionConnected)
    assert isinstance(received_events[1], events.TranscriptDelta)
    assert received_events[1].delta == "Hal"
    assert received_events[1].logprobs == [events.Logprob(token="Hal", logprob=-0.1)]
    assert isinstance(received_events[2], events.SpeechStarted)
    assert isinstance(received_events[3], events.SpeechStopped)
    assert isinstance(received_events[4], events.Error)
    assert str(received_events[4].error) == "[server_error] retry"
    assert isinstance(received_events[5], events.TranscriptCompleted)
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

    assert isinstance(received_events[0], events.SessionConnected)
    assert received_events[1] == events.SourceTranscriptDelta(
        delta="hello", elapsed_ms=200, event_id="evt-1"
    )
    assert received_events[2] == events.TranslationTranscriptDelta(
        delta="hallo", elapsed_ms=400, event_id="evt-2"
    )
    assert received_events[3] == events.TranslationAudioDelta(
        audio=b"translated",
        elapsed_ms=400,
        sample_rate=16000,
        channels=2,
        event_id="evt-3",
    )
    assert isinstance(received_events[4], events.Error)
    assert received_events[5] == events.TranslationClosed(event_id="evt-4")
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


class BlockingAudioInput(ports.AudioInput):
    def __init__(self) -> None:
        self.started = False
        self.stop_calls = 0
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
        await self.wait.wait()
        yield b"late"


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
    assert isinstance(await anext(stream), events.SessionConnected)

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
    assert isinstance(await anext(stream), events.SessionConnected)

    with pytest.raises(RuntimeError, match="audio failed"):
        await anext(stream)

    assert connection.closed is True


async def test_sender_returns_when_connection_is_not_open() -> None:
    service = Transcriber(
        audio_input=AudioStreamInput(chunks(b"ignored")),
        provider=DummyProvider(),
    )

    await service._audio_input.start()
    await service._send_audio()

    assert service._input_finished is False

    empty_service = Transcriber(
        audio_input=AudioStreamInput(chunks()),
        provider=DummyProvider(),
    )
    empty_service._stop_called = True
    await empty_service._audio_input.start()
    await empty_service._send_audio()

    assert empty_service._input_finished is True


async def test_sender_preserves_task_cancellation() -> None:
    async def cancelled_source() -> AsyncIterator[bytes]:
        if False:
            yield b""
        raise asyncio.CancelledError

    service = Transcriber(
        audio_input=AudioStreamInput(cancelled_source()),
        provider=DummyProvider(),
    )
    await service._audio_input.start()

    with pytest.raises(asyncio.CancelledError):
        await service._send_audio()


async def test_context_manager_and_default_realtime_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    transcriber = Transcriber(api_key="key")
    translator = Translator(
        target_language="es", noise_reduction="near_field", api_key="key"
    )

    assert isinstance(transcriber._audio_input, MicrophoneInput)
    assert isinstance(translator._audio_input, MicrophoneInput)
    transcriber_update = transcriber._session_update.model_dump(mode="json")
    translator_update = translator._session_update.model_dump(mode="json")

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

    async with transcriber as entered:
        assert entered is transcriber
    await translator.stop()


def test_provider_and_credentials_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'provider'"):
        Transcriber(provider=DummyProvider(), api_key="key")

    with pytest.raises(ValueError, match="either 'provider'"):
        Translator(
            target_language="en",
            provider=DummyProvider(),
            safety_identifier="user",
        )


def test_event_mappers_preserve_defaults_and_ignore_unknown_events() -> None:
    audio = TRANSLATION_SPEC.parse_event(
        {
            "type": "session.output_audio.delta",
            "delta": base64.b64encode(b"audio").decode("ascii"),
        }
    )

    assert audio == events.TranslationAudioDelta(audio=b"audio")
    assert TRANSLATION_SPEC.parse_event({"type": "unknown"}) is None
    assert TRANSCRIPTION_SPEC.parse_event({"type": "unknown"}) is None

    with pytest.raises(ValidationError):
        TRANSCRIPTION_SPEC.parse_event(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": "missing item id",
            }
        )


@pytest.mark.parametrize("completion_order", [("first", "second"), ("second", "first")])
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
        if isinstance(event, events.TranscriptCompleted)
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
        if isinstance(event, events.TranscriptCompleted)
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
        assert isinstance(await anext(stream), events.SessionConnected)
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

    async def source() -> AsyncIterator[bytes]:
        yield b"audio"
        await end_input.wait()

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
        assert await anext(stream) == events.SessionConnected()
        assert await anext(stream) == events.SpeechStopped(
            item_id="first", audio_end_ms=400
        )
        end_input.set()
        assert service._sender_task is not None
        await service._sender_task
        assert await anext(stream) == events.TranscriptCompleted(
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
        if isinstance(event, events.Error)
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


@pytest.mark.parametrize("phase", ["connect", "update", "audio"])
async def test_realtime_startup_failure_releases_resources(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    connection = FakeConnection()
    audio_input = BlockingAudioInput()
    install_connection(monkeypatch, connection)

    async def fail(*args: Any) -> None:
        raise RuntimeError("startup failed")

    if phase == "connect":
        monkeypatch.setattr(realtime_module, "_connect_websocket", fail)
    elif phase == "update":
        monkeypatch.setattr(connection, "send", fail)
    else:
        monkeypatch.setattr(audio_input, "start", fail)
    service = Transcriber(audio_input=audio_input, provider=DummyProvider())
    with pytest.raises(RuntimeError, match="startup failed"):
        await anext(service.stream())
    assert audio_input.stop_calls == 1
    assert not service._connection.is_connected
    assert connection.closed == (phase != "connect")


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
    sender = service._sender_task
    with pytest.raises(RuntimeError, match="audio stop failed"):
        await service.stop()
    assert connection.closed
    assert sender.done()
    await stream.aclose()


async def test_stop_before_first_iteration_skips_startup() -> None:
    source = BlockingAudioInput()
    session = Transcriber(audio_input=source, provider=DummyProvider())
    stream = session.stream()
    await session.stop()
    assert await anext(stream, None) is None
    assert not source.started
    assert not session._connection.is_connected


async def test_stop_interrupts_realtime_handshake(monkeypatch: pytest.MonkeyPatch):
    started = asyncio.Event()

    async def connect(*args: Any) -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(realtime_module, "_connect_websocket", connect)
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


@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
@pytest.mark.parametrize("translation", [False, True])
async def test_realtime_resamples_microphone_before_finishing(
    monkeypatch: pytest.MonkeyPatch, rate: int, translation: bool
) -> None:
    import numpy as np

    time = np.arange(rate // 5) / rate
    signal = 10000 * np.sin(2 * np.pi * 1000 * time)
    if rate == 48000:
        signal += 9000 * np.sin(2 * np.pi * 16000 * time)
    pcm = signal.astype(np.int16).tobytes()
    source = chunks(b"", *(pcm[i : i + 754] for i in range(0, len(pcm), 754)))
    microphone = FiniteMicrophone(rate, source)
    connection = FakeConnection(wait_until_closed=True)
    install_connection(monkeypatch, connection)
    if translation:
        session = Translator(
            target_language="fr",
            audio_input=microphone,
            provider=DummyProvider(),
        )
        append_type = "session.input_audio_buffer.append"
        finished = ["session.close"]
    else:
        session = Transcriber(audio_input=microphone, provider=DummyProvider())
        append_type = "input_audio_buffer.append"
        finished = ["input_audio_buffer.commit", "input_audio_buffer.clear"]
    stream = session.stream()
    try:
        assert isinstance(await anext(stream), events.SessionConnected)
        assert session._sender_task is not None
        await asyncio.wait_for(session._sender_task, 5)
        assert [msg["type"] for msg in connection.sent[-len(finished) :]] == finished
        audio_events = connection.sent[1 : -len(finished)]
        assert len(audio_events) > 1
        assert all(msg["type"] == append_type and msg["audio"] for msg in audio_events)
        audio = b"".join(base64.b64decode(msg["audio"]) for msg in audio_events)
        if rate == 24000:
            assert audio == pcm
        output = np.frombuffer(audio, dtype="<i2")
        assert len(output) == 4800
        spectrum = abs(np.fft.rfft(output))
        assert np.argmax(spectrum) == 200  # 1 kHz over a 200 ms input.
        if rate == 48000:
            assert spectrum[1600] < spectrum[200] / 100
    finally:
        await session.stop()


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
    stream = session.stream()
    try:
        assert isinstance(await anext(stream), events.SessionConnected)
        async with asyncio.timeout(5):
            await ready.wait()
            await session.flush()
            manual_commit = len(connection.sent) - 1
            assert connection.sent[manual_commit]["type"] == "input_audio_buffer.commit"
            before_commit = connection.sent[1:manual_commit]
            assert (
                sum(len(base64.b64decode(msg["audio"])) for msg in before_commit) == 480
            )
            release.set()
            assert session._sender_task is not None
            await session._sender_task
            assert connection.sent[-2]["type"] == "input_audio_buffer.commit"
            after_commit = connection.sent[manual_commit + 1 : -2]
            assert (
                sum(len(base64.b64decode(msg["audio"])) for msg in after_commit) == 480
            )
    finally:
        await stream.aclose()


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
