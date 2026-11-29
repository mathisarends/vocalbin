import asyncio
import builtins
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vocalbin.cartesia import (
    Mp3OutputFormat,
    RawOutputFormat,
    TextToSpeech,
    TextToSpeechConfig,
    TextToSpeechError,
    WavOutputFormat,
)
from vocalbin.cartesia.tts import client as cartesia_clients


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
        self.finished = False
        self.cancelled = False
        self.receive_finished = False

    async def push(self, text: str) -> None:
        if self.push_error is not None:
            raise self.push_error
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


class FakeClient:
    def __init__(self, contexts: list[FakeContext] | None = None) -> None:
        self.connection = FakeConnection(contexts or [])
        self.tts = FakeTTS(self.connection)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def event(type_: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=type_, **values)


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [chunk async for chunk in stream]


async def text_stream(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


@pytest.mark.parametrize(
    ("output_format", "content_type"),
    [
        (RawOutputFormat(), "audio/pcm"),
        (WavOutputFormat(), "audio/wav"),
        (Mp3OutputFormat(), "audio/mpeg"),
    ],
)
async def test_cartesia_generate_returns_normalized_response(
    output_format: RawOutputFormat | WavOutputFormat | Mp3OutputFormat,
    content_type: str,
) -> None:
    fake_client = FakeClient()
    service = TextToSpeech(client=cast(Any, fake_client))

    response = await service.generate(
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

    assert response.audio == b"generated"
    assert response.content_type == content_type
    assert response.output_format == output_format
    assert fake_client.tts.generate_calls == [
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


async def test_cartesia_generate_accepts_legacy_config() -> None:
    fake_client = FakeClient()
    service = TextToSpeech(client=cast(Any, fake_client))
    config = TextToSpeechConfig(voice_id="voice-id", language="de")

    response = await service.generate("Hallo", config=config)

    assert response.voice_id == "voice-id"
    assert fake_client.tts.generate_calls == [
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


async def test_cartesia_generate_rejects_config_with_flat_parameters() -> None:
    service = TextToSpeech(client=cast(Any, FakeClient()))

    with pytest.raises(ValueError, match="either 'config' or flat parameters"):
        await cast(Any, service).generate(
            "Hallo",
            voice_id="voice-id",
            config=TextToSpeechConfig(voice_id="other-voice"),
        )


async def test_cartesia_generate_requires_voice_id_for_flat_parameters() -> None:
    service = TextToSpeech(client=cast(Any, FakeClient()))

    with pytest.raises(ValueError, match="'voice_id' is required"):
        await cast(Any, service).generate("Hallo", language="de")


async def test_cartesia_generate_uses_constructor_defaults() -> None:
    fake_client = FakeClient()
    service = TextToSpeech(
        client=cast(Any, fake_client),
        voice_id="voice-id",
        language="de",
        output_format=RawOutputFormat(sample_rate=24000),
    )

    response = await service.generate("Hallo")

    assert response.audio == b"generated"
    assert response.voice_id == "voice-id"
    assert fake_client.tts.generate_calls[0]["language"] == "de"
    assert fake_client.tts.generate_calls[0]["output_format"]["sample_rate"] == 24000


async def test_cartesia_generate_requires_config() -> None:
    service = TextToSpeech(client=cast(Any, FakeClient()))

    with pytest.raises(ValueError, match="Provide configuration"):
        await service.generate("Hallo")


async def test_cartesia_generate_rejects_blank_text() -> None:
    service = TextToSpeech(client=cast(Any, FakeClient()))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(ValueError, match="text must not be blank"):
        await service.generate("   ", config=config)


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
    fake_client = FakeClient([first, second])
    service = TextToSpeech(client=cast(Any, fake_client))

    assert await collect(
        service.stream(
            "Hallo",
            voice_id="voice-id",
            max_buffer_delay_ms=100,
            timeout=3,
        )
    ) == [b"one"]
    assert await collect(
        service.stream(
            "Hallo",
            voice_id="voice-id",
            max_buffer_delay_ms=100,
            timeout=3,
        )
    ) == [b"two"]

    assert first.pushed == ["Hallo"]
    assert first.finished
    assert first.receive_finished and second.receive_finished
    assert fake_client.tts.websocket_calls == 1
    assert fake_client.connection.calls[0]["timeout"] == 3
    assert fake_client.connection.calls[0]["max_buffer_delay_ms"] == 100


async def test_cartesia_stream_incremental_accepts_async_text_chunks() -> None:
    context = FakeContext([event("chunk", audio=b"audio"), event("done")])
    fake_client = FakeClient([context])
    service = TextToSpeech(client=cast(Any, fake_client))
    audio = await collect(
        service.stream_incremental(
            text_stream("", "Hallo ", "Welt"), voice_id="voice-id"
        )
    )

    assert audio == [b"audio"]
    assert context.pushed == ["Hallo ", "Welt"]
    assert context.finished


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
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="Invalid model") as error:
        await collect(service.stream("Hallo", config=config))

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
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="Cartesia TTS failed"):
        await collect(service.stream("Hallo", config=config))


async def test_cartesia_stream_cancels_context_when_consumer_stops() -> None:
    context = FakeContext([event("chunk", audio=b"audio"), event("done")])
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")
    stream = service.stream("Hallo", config=config)

    assert await anext(stream) == b"audio"
    await stream.aclose()

    assert context.cancelled


async def test_cartesia_stream_rejects_non_raw_output() -> None:
    service = TextToSpeech(client=cast(Any, FakeClient()))
    config = TextToSpeechConfig(
        voice_id="voice-id",
        output_format=WavOutputFormat(),
    )

    with pytest.raises(ValueError, match="requires raw output"):
        await collect(service.stream("Hallo", config=config))


async def test_cartesia_stream_rejects_empty_text_stream() -> None:
    context = FakeContext([])
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(ValueError, match="at least one non-empty chunk"):
        await collect(service.stream_incremental(text_stream(""), config=config))

    assert context.cancelled


async def test_cartesia_stream_cancels_when_response_ends_without_done() -> None:
    context = FakeContext([])
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(TextToSpeechError, match="without a terminal response"):
        await collect(service.stream("Hallo", config=config))
    assert context.cancelled


async def test_cartesia_stream_waits_for_response_after_sender_finishes() -> None:
    class SlowResponseContext(FakeContext):
        async def receive(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.01)
            yield event("done")

    context = SlowResponseContext([])
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    assert await collect(service.stream("Hallo", config=config)) == []
    assert context.finished


async def test_cartesia_stream_propagates_sender_errors() -> None:
    context = FakeContext([], push_error=RuntimeError("socket failed"))
    service = TextToSpeech(client=cast(Any, FakeClient([context])))
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(service.stream("Hallo", config=config))

    assert context.cancelled


async def test_cartesia_connection_initialization_is_concurrency_safe() -> None:
    fake_client = FakeClient()
    service = TextToSpeech(client=cast(Any, fake_client))

    first, second = await asyncio.gather(
        service._get_connection(), service._get_connection()
    )

    assert first is second
    assert fake_client.tts.websocket_calls == 1


async def test_cartesia_context_manager_closes_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = FakeContext([event("done")])
    fake_client = FakeClient([context])
    monkeypatch.setenv("CARTESIA_API_KEY", "environment-key")

    def create_client(api_key: str) -> Any:
        assert api_key == "environment-key"
        return fake_client

    monkeypatch.setattr(cartesia_clients, "_create_client", create_client)

    async with TextToSpeech() as service:
        await collect(
            service.stream("Hallo", config=TextToSpeechConfig(voice_id="voice-id"))
        )

    assert fake_client.closed
    assert fake_client.tts.manager.exited == 1


async def test_cartesia_injected_client_is_not_closed() -> None:
    fake_client = FakeClient()
    service = TextToSpeech(client=cast(Any, fake_client))

    await service.aclose()

    assert not fake_client.closed


def test_cartesia_api_key_and_client_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'client'"):
        TextToSpeech(api_key="key", client=cast(Any, FakeClient()))


def test_create_client_uses_official_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cartesia":
            return SimpleNamespace(
                AsyncCartesia=lambda *, api_key: SimpleNamespace(api_key=api_key)
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    client = cartesia_clients._create_client("key")

    assert client.api_key == "key"


def test_create_client_explains_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cartesia":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(ImportError, match=r"vocalbin\[cartesia\]"):
        cartesia_clients._create_client("key")


async def test_stop_task_cancels_pending_task() -> None:
    task = asyncio.create_task(asyncio.sleep(60))

    await cartesia_clients._stop_task(task)

    assert task.cancelled()


async def test_cartesia_overrides_preserve_voice_and_generation_defaults() -> None:
    client = FakeClient([FakeContext([event("done")])])
    service = TextToSpeech(
        client=cast(Any, client),
        voice_id="voice-id",
        language="de",
        emotion="calm",
        volume=1.2,
    )
    await service.generate("Hallo", speed=1.1)
    call = client.tts.generate_calls[0]
    assert call["voice"]["id"] == "voice-id"
    assert call["language"] == "de"
    assert call["generation_config"] == {"emotion": "calm", "speed": 1.1, "volume": 1.2}
    await collect(service.stream("Hallo", timeout=2.0))
    assert client.connection.calls[0]["language"] == "de"
    assert client.connection.calls[0]["voice"]["id"] == "voice-id"
    assert service.default_config.generation_config.speed is None


async def test_cartesia_can_reset_nested_generation_options() -> None:
    from vocalbin import RESET

    client = FakeClient()
    service = TextToSpeech(
        client=cast(Any, client),
        voice_id="voice-id",
        speed=1.2,
        emotion="calm",
        language="de",
    )
    await service.generate("Hallo", speed=RESET, language=RESET)
    call = client.tts.generate_calls[-1]
    assert call["generation_config"] == {"emotion": "calm"}
    assert "language" not in call
    assert service.default_config.generation_config.speed == 1.2


async def test_cartesia_connect_prepares_and_reuses_the_socket_without_speech() -> None:
    client = FakeClient([FakeContext([event("chunk", audio=b"audio"), event("done")])])
    service = TextToSpeech(client=cast(Any, client), voice_id="voice-id")
    await asyncio.gather(service.connect(), service.connect())
    assert client.tts.websocket_calls == 1
    assert client.connection.calls == []
    assert await collect(service.stream("Hallo")) == [b"audio"]
    assert client.tts.websocket_calls == 1
    await service.aclose()
    assert client.tts.manager.exited == 1
    with pytest.raises(RuntimeError, match="closed"):
        await service.connect()


async def test_cartesia_close_during_connect_releases_the_late_socket() -> None:
    client = FakeClient()
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowManager(FakeConnectionManager):
        async def __aenter__(self) -> FakeConnection:
            entered.set()
            await release.wait()
            return await super().__aenter__()

    client.tts.manager = SlowManager(client.connection)
    service = TextToSpeech(client=cast(Any, client))
    opening = asyncio.create_task(service.connect())
    await entered.wait()
    closing = asyncio.create_task(service.aclose())
    release.set()
    await asyncio.gather(opening, closing)
    assert client.tts.manager.exited == 1


async def test_cartesia_disconnect_wakes_readers_and_reopens_socket() -> None:
    class Hanging(FakeContext):
        async def receive(self) -> AsyncIterator[Any]:
            await asyncio.Event().wait()
            yield

    client = FakeClient([Hanging([]), Hanging([])])
    service = TextToSpeech(client=cast(Any, client), voice_id="test")
    tasks = [asyncio.create_task(collect(service.stream("hello"))) for _ in range(2)]
    async with asyncio.timeout(2):
        while client.connection.contexts:
            await asyncio.sleep(0)
        client.connection._connection.state.name = "CLOSED"
        client.connection.closed.set()
        for task in tasks:
            with pytest.raises(TextToSpeechError, match="disconnected"):
                await task
        replacement = FakeClient([FakeContext([event("done")])])
        client.tts = replacement.tts
        assert await collect(service.stream("again")) == []
    await service.aclose()


async def test_cartesia_audio_property_read_once() -> None:
    class Chunk:
        type = "chunk"
        reads = 0

        @property
        def audio(self) -> bytes:
            self.reads += 1
            return b"audio"

    chunk = Chunk()
    ctx = FakeContext([chunk, event("done")])
    async with TextToSpeech(client=cast(Any, FakeClient([ctx])), voice_id="v") as tts:
        assert await collect(tts.stream("hello")) == [b"audio"]
        assert chunk.reads == 1


async def test_cartesia_sdk_context_cleanup_and_disconnect_on_local_wire() -> None:
    cartesia = pytest.importorskip("cartesia")
    websockets = pytest.importorskip("websockets.asyncio.server")

    async def serve(socket: Any) -> None:
        action = ""
        async for frame in socket:
            request = json.loads(frame)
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
            ) as client,
            TextToSpeech(client=client, voice_id="test") as service,
            asyncio.timeout(10),
        ):
            connection = await service._get_connection()
            for _ in range(20):
                await collect(service.stream("hello"))
            with pytest.raises(TextToSpeechError, match="invalid voice"):
                await collect(service.stream("error"))
            assert connection._context_queues == {}
            with pytest.raises(TextToSpeechError, match="disconnected"):
                await collect(service.stream("drop"))
            assert await collect(service.stream("again")) == []
            connection = await service._get_connection()
            stream = service.stream("finish", timeout=2)
            assert await anext(stream) == b"a"
            await connection._connection.wait_closed()
            assert await anext(stream, None) is None


async def test_cartesia_replaces_socket_closed_between_requests() -> None:
    client = FakeClient()
    service = TextToSpeech(client=cast(Any, client), voice_id="test")
    await service.connect()
    client.connection._connection.state.name = "CLOSED"
    previous = client.tts.manager
    client.tts = FakeClient([FakeContext([event("done")])]).tts
    await collect(service.stream("hello"))
    assert previous.exited == 1
    await service.aclose()
