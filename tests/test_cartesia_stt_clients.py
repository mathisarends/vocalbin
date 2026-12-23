import asyncio
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vocalbin import SpeechToTextError, Stream, events
from vocalbin.cartesia import (
    Client,
    SpeechToTextConfig,
    SpeechToTextEncoding,
    SpeechToTextOptions,
)


class FakeConnection:
    def __init__(
        self,
        events: list[Any],
        send_error: Exception | None = None,
    ) -> None:
        self.events = events
        self.send_error = send_error
        self.audio: list[bytes] = []
        self.commands: list[dict[str, str]] = []
        self.closed = False

    async def send_raw(self, chunk: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.audio.append(chunk)

    async def send(self, command: dict[str, str]) -> None:
        self.commands.append(command)

    async def __aiter__(self) -> AsyncIterator[Any]:
        for event in self.events:
            await asyncio.sleep(0)
            yield event


class FakeManager:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> FakeConnection:
        self.entered = True
        return self.connection

    async def __aexit__(self, *args: object) -> None:
        self.exited = True
        self.connection.closed = True


class FakeAutoFinalize:
    def __init__(self, connection: FakeConnection) -> None:
        self.manager = FakeManager(connection)
        self.calls: list[dict[str, Any]] = []

    def websocket(self, **kwargs: Any) -> FakeManager:
        self.calls.append(kwargs)
        return self.manager


class FakeSdk:
    def __init__(self, connection: FakeConnection) -> None:
        self.auto_finalize = FakeAutoFinalize(connection)
        self.stt = SimpleNamespace(auto_finalize=self.auto_finalize)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def client_for(sdk: FakeSdk) -> Client:
    return Client(sdk_client=cast(Any, sdk))


def event(type_: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=type_, **values)


async def audio_stream(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in stream]


def test_cartesia_stt_option_keywords_mirror_the_validated_config() -> None:
    assert set(SpeechToTextOptions.__annotations__) == set(
        SpeechToTextConfig.model_fields
    )


async def test_cartesia_stt_listen_yields_shared_turn_events() -> None:
    connection = FakeConnection(
        [
            event("connected", request_id="id"),
            event("turn.start", request_id="id"),
            event("turn.update", request_id="id", transcript="Hello"),
            event("turn.eager_end", request_id="id", transcript="Hello there"),
            event("turn.resume", request_id="id"),
            event("turn.end", request_id="id", transcript="Hello there"),
        ]
    )
    sdk = FakeSdk(connection)
    stt = client_for(sdk).stt()

    stream = stt.listen(audio_stream(b"", b"one", b"two"))
    assert isinstance(stream, Stream)
    received = await collect(stream)

    assert [type(item) for item in received] == [
        events.Connected,
        events.TurnStart,
        events.TurnUpdate,
        events.TurnEagerEnd,
        events.TurnResume,
        events.TurnEnd,
    ]
    assert received[0].request_id == "id"
    assert received[1].transcript == ""
    assert received[-1].transcript == "Hello there"
    assert connection.audio == [b"one", b"two"]
    assert connection.commands == [{"type": "close"}]
    assert connection.closed
    assert sdk.auto_finalize.calls == [
        {
            "model": "ink-2",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
        }
    ]


async def test_cartesia_stt_listen_merges_handle_and_call_options() -> None:
    sdk = FakeSdk(FakeConnection([]))
    stt = client_for(sdk).stt(sample_rate=48000, keyterms=["vocalbin"])
    tuned = stt.with_options(turn_end_timeout_ms=640)

    assert (
        await collect(
            tuned.listen(
                audio_stream(b"audio"),
                model="ink-future",
                encoding=SpeechToTextEncoding.PCM_F32LE,
                keyterms=None,
            )
        )
        == []
    )
    call = sdk.auto_finalize.calls[0]
    assert call["model"] == "ink-future"
    assert call["encoding"] == "pcm_f32le"
    assert call["sample_rate"] == 48000
    assert call["turn_end_timeout_ms"] == 640
    assert "keyterm" not in call
    assert stt.options.keyterms == ("vocalbin",)
    assert stt.options.turn_end_timeout_ms is None


async def test_cartesia_stt_listen_waits_for_events_after_sending_audio() -> None:
    class SlowConnection(FakeConnection):
        async def __aiter__(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.01)
            if False:
                yield

    connection = SlowConnection([])
    stt = client_for(FakeSdk(connection)).stt()

    assert await collect(stt.listen(audio_stream(b"audio"))) == []
    assert connection.commands == [{"type": "close"}]


async def test_cartesia_stt_listen_receives_while_audio_is_still_sending() -> None:
    async def slow_audio() -> AsyncIterator[bytes]:
        await asyncio.sleep(0.01)
        yield b"audio"

    connection = FakeConnection([event("connected", request_id="id")])
    stt = client_for(FakeSdk(connection)).stt()

    received = await collect(stt.listen(slow_audio()))

    assert len(received) == 1
    assert isinstance(received[0], events.Connected)
    assert connection.closed


@pytest.mark.parametrize(
    ("doc_url", "message"),
    [
        ("https://docs.cartesia.ai", r"Invalid model \(see https://docs.cartesia.ai\)"),
        (None, "Invalid model$"),
    ],
)
async def test_cartesia_stt_listen_raises_typed_provider_error(
    doc_url: str | None, message: str
) -> None:
    connection = FakeConnection(
        [
            event(
                "error",
                message="Invalid model",
                error_code="model_not_found",
                status_code=400,
                request_id="id",
                doc_url=doc_url,
            )
        ]
    )
    stt = client_for(FakeSdk(connection)).stt()

    with pytest.raises(SpeechToTextError, match=message) as error:
        await collect(stt.listen(audio_stream(b"audio")))

    assert error.value.provider == "cartesia"
    assert error.value.error_code == "model_not_found"
    assert error.value.status_code == 400
    assert error.value.request_id == "id"
    assert connection.closed


async def test_cartesia_stt_sdk_failures_are_raised_as_vocalbin_errors(
    cartesia_error: Any,
) -> None:
    failure = cartesia_error("lost")
    connection = FakeConnection([], send_error=failure)
    stt = client_for(FakeSdk(connection)).stt()

    with pytest.raises(SpeechToTextError, match="lost") as error:
        await collect(stt.listen(audio_stream(b"audio")))

    assert error.value.__cause__ is failure
    assert connection.closed


async def test_cartesia_stt_listen_rejects_empty_audio() -> None:
    connection = FakeConnection([])
    stt = client_for(FakeSdk(connection)).stt()

    with pytest.raises(ValueError, match="at least one non-empty chunk"):
        await collect(stt.listen(audio_stream(b"")))

    assert connection.commands == []
    assert connection.closed


async def test_cartesia_stt_listen_propagates_sender_errors() -> None:
    connection = FakeConnection([], send_error=RuntimeError("socket failed"))
    stt = client_for(FakeSdk(connection)).stt()

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(stt.listen(audio_stream(b"audio")))

    assert connection.closed


async def test_cartesia_stt_consumer_can_stop_early() -> None:
    connection = FakeConnection(
        [
            event("connected", request_id="id"),
            event("turn.start", request_id="id"),
        ]
    )
    stt = client_for(FakeSdk(connection)).stt()

    async with stt.listen(audio_stream(b"audio")) as turns:
        async for received in turns:
            assert isinstance(received, events.Connected)
            break

    assert connection.closed


async def test_cartesia_stt_closes_the_client_it_owns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk(FakeConnection([]))
    monkeypatch.setenv("CARTESIA_API_KEY", "environment-key")
    monkeypatch.setitem(
        sys.modules,
        "cartesia",
        SimpleNamespace(
            AsyncCartesia=lambda *, api_key, http_client: sdk,
            DefaultAsyncHttpxClient=SimpleNamespace,
        ),
    )

    async with Client() as client:
        await collect(client.stt().listen(audio_stream(b"audio")))

    assert sdk.closed


async def test_cartesia_stt_continues_after_an_unknown_provider_event() -> None:
    connection = FakeConnection(
        [event("future.event"), event("turn.end", request_id="id", transcript="Hi")]
    )
    stt = client_for(FakeSdk(connection)).stt()

    assert await collect(stt.listen(audio_stream(b"audio"))) == [
        events.TurnEnd(request_id="id", transcript="Hi")
    ]
