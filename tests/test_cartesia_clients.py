import asyncio
import json
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import (
    AudioFormat,
    Container,
    Encoding,
    SpeechStream,
    TextToSpeechError,
    ports,
)
from vocalbin.cartesia import (
    AudioEncoding,
    Client,
    Mp3OutputFormat,
    RawOutputFormat,
    TextToSpeechConfig,
    TextToSpeechOptions,
    WavOutputFormat,
)
from vocalbin.tasks import stop_task


class FakeBinaryResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    async def read(self) -> bytes:
        return self.content


class FakeContext:
    def __init__(self, events: list[Any], push_error: Exception | None = None) -> None:
        self.events = events
        self.push_error = push_error
        self.pushed: list[str] = []
        self.flushes = 0
        self.finished = False
        self.cancelled = False
        self.receive_finished = False

    async def push(self, text: str, *, flush: bool = False) -> None:
        if self.push_error is not None:
            raise self.push_error
        if flush:
            assert text == ""
            self.flushes += 1
        else:
            self.pushed.append(text)

    async def no_more_inputs(self) -> None:
        self.finished = True

    async def receive(self) -> AsyncIterator[Any]:
        for event in self.events:
            await asyncio.sleep(0)
            yield event
        self.receive_finished = True

    async def cancel(self) -> None:
        self.cancelled = True


class FakeConnection:
    def __init__(self, contexts: list[FakeContext]) -> None:
        self.closed = asyncio.Event()
        self._connection = SimpleNamespace(
            wait_closed=self.closed.wait, state=SimpleNamespace(name="OPEN")
        )
        self.contexts = contexts
        self.calls: list[dict[str, Any]] = []

    def context(self, **kwargs: Any) -> FakeContext:
        self.calls.append(kwargs)
        return self.contexts.pop(0)


class FakeConnectionManager:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.entered = 0
        self.exited = 0

    async def __aenter__(self) -> FakeConnection:
        self.entered += 1
        await asyncio.sleep(0)
        return self.connection

    async def __aexit__(self, *args: object) -> None:
        self.exited += 1


class FakeTTS:
    def __init__(
        self,
        connection: FakeConnection,
        response: FakeBinaryResponse | None = None,
    ) -> None:
        self.connection = connection
        self.response = response or FakeBinaryResponse(b"generated")
        self.manager = FakeConnectionManager(connection)
        self.generate_calls: list[dict[str, Any]] = []
        self.websocket_calls = 0

    async def generate(self, **kwargs: Any) -> FakeBinaryResponse:
        self.generate_calls.append(kwargs)
        return self.response

    def websocket_connect(self) -> FakeConnectionManager:
        self.websocket_calls += 1
        return self.manager


class FakeSdk:
    def __init__(self, contexts: list[FakeContext] | None = None) -> None:
        self.connection = FakeConnection(contexts or [])
        self.tts = FakeTTS(self.connection)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def client_for(sdk: FakeSdk) -> Client:
    return Client(sdk_client=cast(Any, sdk))


def event(type_: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=type_, **values)


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [chunk async for chunk in stream]


async def text_stream(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


def test_cartesia_handles_implement_the_speech_ports() -> None:
    client = client_for(FakeSdk())
    tts = client.tts(voice_id="voice-id")

    assert isinstance(client, ports.AsyncClosable)
    assert isinstance(client, ports.Connectable)
    assert isinstance(tts, ports.IncrementalTextToSpeech)
    assert isinstance(tts, ports.TextToSpeech)
    assert isinstance(tts, ports.Connectable)
    assert isinstance(client.stt(), ports.StreamingSpeechToText)


def test_cartesia_option_keywords_mirror_the_validated_config() -> None:
    assert set(TextToSpeechOptions.__annotations__) == set(
        TextToSpeechConfig.model_fields
    )


@pytest.mark.parametrize(
    ("output_format", "audio_format"),
    [
        (RawOutputFormat(), AudioFormat(Encoding.PCM_S16LE, 24000)),
        (
            RawOutputFormat(encoding=AudioEncoding.PCM_MULAW, sample_rate=8000),
            AudioFormat(Encoding.MULAW, 8000),
        ),
        (
            WavOutputFormat(),
            AudioFormat(Encoding.PCM_S16LE, 44100, container=Container.WAV),
        ),
        (Mp3OutputFormat(), AudioFormat(Encoding.MP3, 44100)),
    ],
)
async def test_cartesia_generate_returns_audio_with_its_format(
    output_format: RawOutputFormat | WavOutputFormat | Mp3OutputFormat,
    audio_format: AudioFormat,
) -> None:
    sdk = FakeSdk()
    tts = client_for(sdk).tts(voice_id="default-voice")

    audio = await tts.generate(
        "Hallo",
        voice_id="voice-id",
        model="sonic-custom",
        output_format=output_format,
        language="de",
        emotion="positivity:high",
        speed=1.1,
        volume=1.2,
        pronunciation_dict_id="dictionary-id",
    )

    assert audio.data == b"generated"
    assert audio.format == audio_format
    assert sdk.tts.generate_calls == [
        {
            "model_id": "sonic-custom",
            "voice": {"mode": "id", "id": "voice-id"},
            "output_format": output_format.model_dump(mode="json"),
            "language": "de",
            "generation_config": {
                "emotion": "positivity:high",
                "speed": 1.1,
                "volume": 1.2,
            },
            "pronunciation_dict_id": "dictionary-id",
            "transcript": "Hallo",
        }
    ]


async def test_cartesia_generate_uses_handle_options_and_defaults() -> None:
    sdk = FakeSdk()
    tts = client_for(sdk).tts(voice_id="voice-id", language="de")

    await tts.generate("Hallo")

    assert sdk.tts.generate_calls == [
        {
            "model_id": "sonic-3.5",
            "voice": {"mode": "id", "id": "voice-id"},
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": 24000,
            },
            "language": "de",
            "transcript": "Hallo",
        }
    ]


def test_cartesia_text_to_speech_requires_a_voice() -> None:
    client = client_for(FakeSdk())

    with pytest.raises(ValidationError, match="voice_id"):
        client.tts(language="de")


async def test_cartesia_generate_rejects_blank_text() -> None:
    tts = client_for(FakeSdk()).tts(voice_id="voice-id")

    with pytest.raises(ValueError, match="text must not be blank"):
        await tts.generate("   ")
    with pytest.raises(ValueError, match="text must not be blank"):
        tts.stream("   ")


async def test_cartesia_stream_yields_audio_and_reuses_websocket() -> None:
    first = FakeContext(
        [
            event("timestamps"),
            event("chunk", audio=b"one"),
            event("chunk", audio=None),
            event("done"),
        ]
    )
    second = FakeContext([event("chunk", audio=b"two"), event("done")])
    sdk = FakeSdk([first, second])
    tts = client_for(sdk).tts(voice_id="voice-id", max_buffer_delay_ms=100)

    speech = tts.stream("Hallo", timeout_seconds=3)
    assert isinstance(speech, SpeechStream)
    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 24000)
    assert await collect(speech) == [b"one"]
    assert (await tts.stream("Hallo", timeout_seconds=3).read()).data == b"two"

    assert first.pushed == ["Hallo"]
    assert first.finished
    assert first.receive_finished and second.receive_finished
    assert sdk.tts.websocket_calls == 1
    assert sdk.connection.calls[0]["timeout"] == 3
    assert sdk.connection.calls[0]["max_buffer_delay_ms"] == 100
    assert sdk.connection.calls[0]["voice"] == {"mode": "id", "id": "voice-id"}


async def test_cartesia_stream_accepts_async_text_chunks() -> None:
    context = FakeContext([event("chunk", audio=b"audio"), event("done")])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    audio = await collect(tts.stream(text_stream("", "Hallo ", "Welt")))

    assert audio == [b"audio"]
    assert context.pushed == ["Hallo ", "Welt"]
    assert context.flushes == 0
    assert context.finished


async def test_cartesia_session_sends_text_and_flushes_on_demand() -> None:
    context = FakeContext([event("chunk", audio=b"audio"), event("done")])
    sdk = FakeSdk([context])
    tts = client_for(sdk).tts(voice_id="voice-id")

    async with tts.session(speed=1.1) as session:
        assert session.format == AudioFormat(Encoding.PCM_S16LE, 24000)
        await session.send("Erster Satz. ")
        await session.flush()
        await session.send("Zweiter Satz.")
        await session.finish()
        audio = await collect(session)

    assert audio == [b"audio"]
    assert context.pushed == ["Erster Satz. ", "Zweiter Satz."]
    assert context.flushes == 1
    assert context.finished
    assert sdk.connection.calls[0]["generation_config"] == {"speed": 1.1}


async def test_cartesia_session_cancel_stops_generation_on_the_server() -> None:
    class Hanging(FakeContext):
        async def receive(self) -> AsyncIterator[Any]:
            yield event("chunk", audio=b"audio")
            await asyncio.Event().wait()

    context = Hanging([])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    async with tts.session() as session:
        await session.send("Hallo")
        assert await anext(session) == b"audio"
        session.cancel()
        assert await collect(session) == []

    assert context.cancelled


async def test_cartesia_stream_raises_typed_provider_error() -> None:
    context = FakeContext(
        [
            event(
                "error",
                message=None,
                title="Invalid model",
                error_code="model_not_found",
                status_code=400,
            )
        ]
    )
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="Invalid model") as error:
        await collect(tts.stream("Hallo"))

    assert error.value.provider == "cartesia"
    assert error.value.error_code == "model_not_found"
    assert error.value.status_code == 400
    assert context.receive_finished
    assert not context.cancelled


async def test_cartesia_stream_uses_default_error_message() -> None:
    context = FakeContext(
        [
            event(
                "error",
                message=None,
                title=None,
                error_code=None,
                status_code=None,
            )
        ]
    )
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="Cartesia TTS failed"):
        await collect(tts.stream("Hallo"))


async def test_cartesia_stream_cancels_context_when_consumer_stops() -> None:
    context = FakeContext([event("chunk", audio=b"audio"), event("done")])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    async with tts.stream("Hallo") as speech:
        assert await anext(speech) == b"audio"

    assert context.cancelled


def test_cartesia_stream_rejects_non_raw_output() -> None:
    tts = client_for(FakeSdk()).tts(
        voice_id="voice-id", output_format=WavOutputFormat()
    )

    with pytest.raises(ValueError, match="requires raw output"):
        tts.stream("Hallo")
    with pytest.raises(ValueError, match="requires raw output"):
        tts.session()


async def test_cartesia_stream_rejects_empty_text_stream() -> None:
    context = FakeContext([])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    with pytest.raises(ValueError, match="at least one non-empty chunk"):
        await collect(tts.stream(text_stream("")))

    assert context.cancelled


async def test_cartesia_stream_cancels_when_response_ends_without_done() -> None:
    context = FakeContext([])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="without a terminal response"):
        await collect(tts.stream("Hallo"))
    assert context.cancelled


async def test_cartesia_stream_waits_for_response_after_sender_finishes() -> None:
    class SlowResponseContext(FakeContext):
        async def receive(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.01)
            yield event("done")

    context = SlowResponseContext([])
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    assert await collect(tts.stream("Hallo")) == []
    assert context.finished


async def test_cartesia_stream_propagates_sender_errors() -> None:
    context = FakeContext([], push_error=RuntimeError("socket failed"))
    tts = client_for(FakeSdk([context])).tts(voice_id="voice-id")

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(tts.stream("Hallo"))

    assert context.cancelled


async def test_cartesia_sdk_failures_are_raised_as_vocalbin_errors(
    monkeypatch: pytest.MonkeyPatch, cartesia_error: Any
) -> None:
    failure = cartesia_error("lost")
    sdk = FakeSdk([FakeContext([], push_error=failure)])

    async def fail(**kwargs: Any) -> FakeBinaryResponse:
        raise cartesia_error("")

    monkeypatch.setattr(sdk.tts, "generate", fail)
    tts = client_for(sdk).tts(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="lost") as streamed:
        await collect(tts.stream("Hallo"))
    with pytest.raises(TextToSpeechError, match=cartesia_error.__name__) as generated:
        await tts.generate("Hallo")

    assert streamed.value.__cause__ is failure
    assert generated.value.provider == "cartesia"
    assert generated.value.status_code is None


async def test_cartesia_connect_failures_are_raised_as_vocalbin_errors(
    cartesia_error: Any,
) -> None:
    sdk = FakeSdk()

    class FailingManager(FakeConnectionManager):
        async def __aenter__(self) -> FakeConnection:
            raise cartesia_error("handshake rejected")

    sdk.tts.manager = FailingManager(sdk.connection)

    with pytest.raises(TextToSpeechError, match="handshake rejected"):
        await client_for(sdk).connect()


async def test_cartesia_errors_pass_through_without_the_optional_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(**kwargs: Any) -> FakeBinaryResponse:
        raise RuntimeError("untouched")

    sdk = FakeSdk()
    monkeypatch.setattr(sdk.tts, "generate", fail)
    monkeypatch.setitem(sys.modules, "cartesia", None)

    with pytest.raises(RuntimeError, match="untouched"):
        await client_for(sdk).tts(voice_id="voice-id").generate("Hallo")


async def test_cartesia_connection_initialization_is_concurrency_safe() -> None:
    sdk = FakeSdk()
    client = client_for(sdk)

    await asyncio.gather(client.connect(), client.connect())

    assert sdk.tts.websocket_calls == 1
    assert sdk.tts.manager.entered == 1


async def test_cartesia_context_manager_closes_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = FakeContext([event("done")])
    sdk = FakeSdk([context])
    monkeypatch.setenv("CARTESIA_API_KEY", "environment-key")

    def create_sdk_client(*, api_key: str, http_client: Any) -> Any:
        assert api_key == "environment-key"
        return sdk

    monkeypatch.setitem(
        sys.modules,
        "cartesia",
        SimpleNamespace(
            AsyncCartesia=create_sdk_client, DefaultAsyncHttpxClient=SimpleNamespace
        ),
    )

    async with Client() as client:
        assert client.sdk is sdk
        await collect(client.tts(voice_id="voice-id").stream("Hallo"))

    assert sdk.closed
    assert sdk.tts.manager.exited == 1


async def test_cartesia_injected_sdk_client_is_not_closed() -> None:
    sdk = FakeSdk()

    async with client_for(sdk):
        pass

    assert not sdk.closed


def test_cartesia_api_key_and_sdk_client_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'sdk_client'"):
        Client(api_key="key", sdk_client=cast(Any, FakeSdk()))


def test_cartesia_client_uses_the_official_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "cartesia",
        SimpleNamespace(
            AsyncCartesia=SimpleNamespace, DefaultAsyncHttpxClient=SimpleNamespace
        ),
    )

    sdk = cast(Any, Client(api_key="key").sdk)

    assert sdk.api_key == "key"
    assert sdk.http_client.limits.keepalive_expiry == 120


def test_cartesia_client_explains_the_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cartesia", None)

    with pytest.raises(ImportError, match=r"vocalbin\[cartesia\]"):
        Client(api_key="key")


async def test_stop_task_cancels_pending_task() -> None:
    task = asyncio.create_task(asyncio.sleep(60))

    await stop_task(task)

    assert task.cancelled()


async def test_cartesia_overrides_inherit_handle_options() -> None:
    sdk = FakeSdk([FakeContext([event("done")])])
    tts = client_for(sdk).tts(
        voice_id="voice-id", language="de", emotion="calm", volume=1.2
    )

    await tts.generate("Hallo", speed=1.1)
    call = sdk.tts.generate_calls[0]
    assert call["voice"]["id"] == "voice-id"
    assert call["language"] == "de"
    assert call["generation_config"] == {"emotion": "calm", "speed": 1.1, "volume": 1.2}

    await collect(tts.stream("Hallo", timeout_seconds=2.0))
    assert sdk.connection.calls[0]["language"] == "de"
    assert sdk.connection.calls[0]["voice"]["id"] == "voice-id"
    assert sdk.connection.calls[0]["timeout"] == 2.0
    assert tts.options.speed is None
    assert tts.options.timeout_seconds is None


async def test_cartesia_none_clears_inherited_options() -> None:
    sdk = FakeSdk()
    tts = client_for(sdk).tts(
        voice_id="voice-id", speed=1.2, emotion="calm", language="de"
    )
    quiet = tts.with_options(volume=0.6)

    await tts.generate("Hallo", speed=None, language=None)
    await quiet.generate("Hallo", emotion=None, speed=None, volume=None)

    assert sdk.tts.generate_calls[0]["generation_config"] == {"emotion": "calm"}
    assert "language" not in sdk.tts.generate_calls[0]
    assert "generation_config" not in sdk.tts.generate_calls[1]
    assert tts.options.speed == 1.2
    assert quiet.options.volume == 0.6


async def test_cartesia_connect_prepares_and_reuses_the_socket_without_speech() -> None:
    sdk = FakeSdk([FakeContext([event("chunk", audio=b"audio"), event("done")])])
    client = client_for(sdk)
    tts = client.tts(voice_id="voice-id")

    await asyncio.gather(tts.connect(), client.connect())
    assert sdk.tts.websocket_calls == 1
    assert sdk.connection.calls == []
    assert await collect(tts.stream("Hallo")) == [b"audio"]
    assert sdk.tts.websocket_calls == 1
    await client.aclose()
    assert sdk.tts.manager.exited == 1
    with pytest.raises(RuntimeError, match="closed"):
        await tts.connect()


async def test_cartesia_close_during_connect_releases_the_late_socket() -> None:
    sdk = FakeSdk()
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowManager(FakeConnectionManager):
        async def __aenter__(self) -> FakeConnection:
            entered.set()
            await release.wait()
            return await super().__aenter__()

    sdk.tts.manager = SlowManager(sdk.connection)
    client = client_for(sdk)
    opening = asyncio.create_task(client.connect())
    async with asyncio.timeout(5):
        await entered.wait()
        closing = asyncio.create_task(client.aclose())
        release.set()
        await asyncio.gather(opening, closing)
    assert sdk.tts.manager.exited == 1


async def test_cartesia_disconnect_wakes_readers_and_reopens_socket() -> None:
    class Hanging(FakeContext):
        async def receive(self) -> AsyncIterator[Any]:
            await asyncio.Event().wait()
            yield

    sdk = FakeSdk([Hanging([]), Hanging([])])
    client = client_for(sdk)
    tts = client.tts(voice_id="test")
    tasks = [asyncio.create_task(collect(tts.stream("hello"))) for _ in range(2)]
    async with asyncio.timeout(2):
        while sdk.connection.contexts:
            await asyncio.sleep(0)
        sdk.connection._connection.state.name = "CLOSED"
        sdk.connection.closed.set()
        for task in tasks:
            with pytest.raises(TextToSpeechError, match="disconnected"):
                await task
        replacement = FakeSdk([FakeContext([event("done")])])
        sdk.tts = replacement.tts
        assert await collect(tts.stream("again")) == []
    await client.aclose()


async def test_cartesia_audio_property_read_once() -> None:
    class Chunk:
        type = "chunk"
        reads = 0

        @property
        def audio(self) -> bytes:
            self.reads += 1
            return b"audio"

    chunk = Chunk()
    context = FakeContext([chunk, event("done")])
    async with client_for(FakeSdk([context])) as client:
        assert await collect(client.tts(voice_id="v").stream("hello")) == [b"audio"]
        assert chunk.reads == 1


class RecordingConnectionManager:
    def __init__(self, manager: Any, connections: list[Any]) -> None:
        self.manager = manager
        self.connections = connections

    async def __aenter__(self) -> Any:
        connection = await self.manager.__aenter__()
        self.connections.append(connection)
        return connection

    async def __aexit__(self, *args: object) -> None:
        await self.manager.__aexit__(*args)


async def test_cartesia_sdk_context_cleanup_and_disconnect_on_local_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cartesia = pytest.importorskip("cartesia")
    websockets = pytest.importorskip("websockets.asyncio.server")
    flushes: list[dict[str, Any]] = []

    async def serve(socket: Any) -> None:
        action = ""
        async for frame in socket:
            request = json.loads(frame)
            if request.get("flush"):
                flushes.append(request)
                continue
            if request["continue"]:
                action = request["transcript"]
                continue
            if action == "drop":
                await socket.close()
                return
            response = {
                "context_id": request["context_id"],
                "done": True,
                "status_code": 400 if action == "error" else 200,
                "type": "error" if action == "error" else "done",
                "message": "invalid voice",
            }
            if action == "finish":
                chunk = dict(response, type="chunk", done=False, data="YQ==")
                await socket.send(json.dumps(chunk))
            await socket.send(json.dumps(response))
            if action == "finish":
                await socket.close()
                return

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with (
            cartesia.AsyncCartesia(
                api_key="local", websocket_base_url=f"ws://127.0.0.1:{port}"
            ) as sdk,
            Client(sdk_client=sdk) as client,
            asyncio.timeout(10),
        ):
            connections: list[Any] = []
            connect = sdk.tts.websocket_connect
            monkeypatch.setattr(
                sdk.tts,
                "websocket_connect",
                lambda: RecordingConnectionManager(connect(), connections),
            )
            tts = client.tts(voice_id="test")
            await client.connect()
            for _ in range(20):
                await collect(tts.stream("hello"))
            async with tts.session() as session:
                await session.send("hello")
                await session.flush()
                await session.finish()
                assert await collect(session) == []
            assert [flush["transcript"] for flush in flushes] == [""]
            assert flushes[0]["continue"] is True
            with pytest.raises(TextToSpeechError, match="invalid voice"):
                await collect(tts.stream("error"))
            assert connections[0]._context_queues == {}
            with pytest.raises(TextToSpeechError, match="disconnected"):
                await collect(tts.stream("drop"))
            assert await collect(tts.stream("again")) == []
            assert len(connections) == 2
            stream = tts.stream("finish", timeout_seconds=2)
            assert await anext(stream) == b"a"
            await connections[1]._connection.wait_closed()
            assert await anext(stream, None) is None


async def test_cartesia_replaces_socket_closed_between_requests() -> None:
    sdk = FakeSdk()
    client = client_for(sdk)
    await client.connect()
    sdk.connection._connection.state.name = "CLOSED"
    previous = sdk.tts.manager
    sdk.tts = FakeSdk([FakeContext([event("done")])]).tts
    await collect(client.tts(voice_id="test").stream("hello"))
    assert previous.exited == 1
    await client.aclose()
