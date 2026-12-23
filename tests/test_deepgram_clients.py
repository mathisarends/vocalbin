import asyncio
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError

from vocalbin import (
    Audio,
    AudioFormat,
    Connectable,
    Container,
    Encoding,
    IncrementalTextToSpeech,
    ProviderError,
    SpeechToTextError,
    TextToSpeechError,
    deepgram,
    ports,
)
from vocalbin.deepgram import (
    AudioContainer,
    AudioEncoding,
    Client,
    FlushMode,
    TextToSpeech,
    TextToSpeechModel,
)


class MetadataMessage(BaseModel):
    type: str = "Metadata"
    request_id: str = "request-id"


class ControlMessage(BaseModel):
    type: str


class WarningMessage(BaseModel):
    type: str = "Warning"
    description: str
    code: str


class FakeConnection:
    def __init__(
        self, messages: list[Any], send_error: Exception | None = None
    ) -> None:
        self.messages = messages
        self.send_error = send_error
        self.texts: list[Any] = []
        self.controls: list[Any] = []
        self.closed = False

    async def send_text(self, message: Any) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.texts.append(message)

    async def send_flush(self) -> None:
        self.controls.append("Flush")

    async def __aiter__(self) -> AsyncIterator[Any]:
        for message in self.messages:
            await asyncio.sleep(0)
            yield message


class FakeManager:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, *args: object) -> None:
        self.connection.closed = True


class FakeSpeakV1:
    def __init__(self, connection: FakeConnection, chunks: list[bytes]) -> None:
        self.connection = connection
        self.calls: list[dict[str, Any]] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.audio = SimpleNamespace(generate=self._generate)

    def connect(self, **kwargs: Any) -> FakeManager:
        self.calls.append(kwargs)
        return FakeManager(self.connection)

    async def _generate(self, **kwargs: Any) -> AsyncIterator[bytes]:
        self.generate_calls.append(kwargs)
        for chunk in (b"au", b"dio"):
            yield chunk


class FlushingConnection(FakeConnection):
    def __init__(self) -> None:
        super().__init__([])
        self.responses: asyncio.Queue[Any] = asyncio.Queue()
        self.text = ""

    async def send_text(self, message: Any) -> None:
        self.text += message["text"]

    async def send_flush(self) -> None:
        self.controls.append("Flush")
        self.responses.put_nowait(self.text.encode())
        self.responses.put_nowait(ControlMessage(type="Flushed"))
        self.text = ""
        await asyncio.sleep(0)

    async def __aiter__(self) -> AsyncIterator[Any]:
        while True:
            yield await self.responses.get()


class FakeSdk:
    def __init__(self, connection: FakeConnection | None = None) -> None:
        self.v1 = FakeSpeakV1(connection or FakeConnection([]), [])
        self.speak = SimpleNamespace(v1=self.v1)


class FakeTransport:
    def __init__(self) -> None:
        self.closed = False
        self.keepalive_seconds: float | None = None

    async def aclose(self) -> None:
        self.closed = True


class FakeDeepgramModules:
    def __init__(self) -> None:
        self.client = FakeSdk()
        self.transport = FakeTransport()
        self.api_keys: list[str] = []
        self.client_transports: list[Any] = []

    def create_client(self, *, api_key: str, httpx_client: Any) -> FakeSdk:
        self.api_keys.append(api_key)
        self.client_transports.append(httpx_client)
        return self.client

    def create_transport(
        self, *, timeout: float, follow_redirects: bool, limits: Any
    ) -> FakeTransport:
        self.transport.keepalive_seconds = limits.keepalive_expiry
        return self.transport


def make_tts(sdk: FakeSdk, **options: Any) -> TextToSpeech:
    return Client(sdk_client=cast(Any, sdk)).tts(**options)


async def text_stream(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in stream]


@pytest.fixture(autouse=True)
def socket_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "deepgram.speak.v1.types",
        SimpleNamespace(SpeakV1Text=lambda *, text: {"type": "Speak", "text": text}),
    )


@pytest.fixture
def deepgram_sdk(monkeypatch: pytest.MonkeyPatch) -> FakeDeepgramModules:
    modules = FakeDeepgramModules()
    monkeypatch.setitem(
        sys.modules,
        "deepgram",
        SimpleNamespace(AsyncDeepgramClient=modules.create_client),
    )
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        SimpleNamespace(AsyncClient=modules.create_transport, Limits=SimpleNamespace),
    )
    return modules


async def test_deepgram_tts_generates_audio_with_defaults() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk)

    audio = await tts.generate("Hallo aus vocalbin!")

    assert audio == Audio(
        b"audio", AudioFormat(Encoding.PCM_S16LE, 24000, container=Container.WAV)
    )
    assert audio.content_type == "audio/wav"
    assert sdk.v1.generate_calls == [
        {
            "text": "Hallo aus vocalbin!",
            "model": "aura-2-thalia-en",
            "encoding": "linear16",
            "sample_rate": 24000,
        }
    ]


async def test_deepgram_tts_generate_accepts_call_overrides() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk)

    audio = await tts.generate(
        "Hallo",
        model="aura-2-hera-en",
        encoding=AudioEncoding.MP3,
        bit_rate=48000,
    )

    assert audio.format == AudioFormat(Encoding.MP3, 22050)
    assert audio.content_type == "audio/mpeg"
    assert sdk.v1.generate_calls[0] == {
        "text": "Hallo",
        "model": "aura-2-hera-en",
        "encoding": "mp3",
        "bit_rate": 48000,
    }


async def test_deepgram_tts_generate_uses_handle_options() -> None:
    sdk = FakeSdk()
    tts = make_tts(
        sdk, container=AudioContainer.WAV, sample_rate=16000, flush_on=FlushMode.CHUNK
    )

    audio = await tts.generate("Hallo")

    assert audio.format == AudioFormat(
        Encoding.PCM_S16LE, 16000, container=Container.WAV
    )
    assert sdk.v1.generate_calls[0] == {
        "text": "Hallo",
        "model": "aura-2-thalia-en",
        "encoding": "linear16",
        "container": "wav",
        "sample_rate": 16000,
    }


async def test_deepgram_tts_with_options_derives_an_independent_handle() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk, model="aura-2-hera-en")

    telephony = tts.with_options(encoding=AudioEncoding.MULAW)
    await telephony.generate("Hallo")

    assert sdk.v1.generate_calls[0]["model"] == "aura-2-hera-en"
    assert sdk.v1.generate_calls[0]["sample_rate"] == 8000
    assert telephony.options.encoding == AudioEncoding.MULAW
    assert tts.options.encoding == AudioEncoding.LINEAR16
    assert tts.options.model == TextToSpeechModel.AURA_2_HERA_EN


def test_deepgram_tts_rejects_unknown_options() -> None:
    with pytest.raises(ValidationError, match="voice"):
        make_tts(FakeSdk(), voice="thalia")


def test_deepgram_handles_implement_the_shared_ports() -> None:
    client = Client(sdk_client=cast(Any, FakeSdk()))

    assert isinstance(client.tts(), IncrementalTextToSpeech)
    assert isinstance(client.tts(), Connectable)
    assert isinstance(client.stt(), ports.SpeechToText)
    assert isinstance(client.streaming_stt(), ports.StreamingSpeechToText)
    assert client.sdk is not None


async def test_deepgram_tts_generate_rejects_blank_text() -> None:
    tts = make_tts(FakeSdk())

    with pytest.raises(ValueError, match="text must not be blank"):
        await tts.generate("   ")


async def test_deepgram_tts_generate_rejects_long_text() -> None:
    tts = make_tts(FakeSdk())

    with pytest.raises(ValueError, match="must not exceed 2000 characters"):
        await tts.generate("a" * 2001)


async def test_deepgram_tts_streams_audio_chunks() -> None:
    connection = FakeConnection(
        [MetadataMessage(), b"au", b"dio", ControlMessage(type="Flushed")]
    )
    sdk = FakeSdk(connection)
    tts = make_tts(sdk)

    async with tts.stream("Hallo aus vocalbin!") as speech:
        chunks = await collect(speech)

    assert chunks == [b"au", b"dio"]
    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 24000)
    assert connection.texts == [{"type": "Speak", "text": "Hallo aus vocalbin!"}]
    assert connection.controls == ["Flush"]
    assert connection.closed
    assert sdk.v1.calls == [
        {"model": "aura-2-thalia-en", "encoding": "linear16", "sample_rate": "24000"}
    ]


async def test_deepgram_tts_streams_text_chunks() -> None:
    connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
    sdk = FakeSdk(connection)
    tts = make_tts(sdk)

    speech = tts.stream(
        text_stream("Dieser Text ", "", "wird gestreamt."),
        model="aura-2-orion-en",
        sample_rate=16000,
    )

    assert await speech.read() == Audio(
        b"audio", AudioFormat(Encoding.PCM_S16LE, 16000)
    )
    assert connection.texts == [
        {"type": "Speak", "text": "Dieser Text "},
        {"type": "Speak", "text": "wird gestreamt."},
    ]
    assert sdk.v1.calls[0]["model"] == "aura-2-orion-en"
    assert sdk.v1.calls[0]["sample_rate"] == "16000"


async def test_deepgram_tts_stream_validates_text_before_connecting() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk)

    with pytest.raises(ValueError, match="text must not be blank"):
        tts.stream(" ")
    with pytest.raises(ValueError, match="must not exceed 2000 characters"):
        tts.stream("a" * 2001)

    assert not sdk.v1.calls


async def test_deepgram_tts_stream_stops_when_the_socket_closes() -> None:
    connection = FakeConnection([b"audio"])
    tts = make_tts(FakeSdk(connection))

    await tts.connect()
    stream = tts.stream("Hallo")
    assert await anext(stream) == b"audio"
    with pytest.raises(TextToSpeechError, match="before synthesis was confirmed"):
        await anext(stream)
    assert connection.closed


async def test_deepgram_tts_stream_ignores_unknown_messages() -> None:
    connection = FakeConnection(
        [b"audio", {"type": "NewMessage"}, ControlMessage(type="Flushed")]
    )

    assert await collect(make_tts(FakeSdk(connection)).stream("Hallo")) == [b"audio"]


async def test_deepgram_tts_stream_raises_typed_provider_error() -> None:
    connection = FakeConnection(
        [WarningMessage(description="Text is too long", code="TEXT_TOO_LONG")]
    )
    tts = make_tts(FakeSdk(connection))

    with pytest.raises(TextToSpeechError, match="Text is too long") as error:
        await collect(tts.stream("Hallo"))

    assert isinstance(error.value, ProviderError)
    assert error.value.provider == "deepgram"
    assert error.value.error_code == "TEXT_TOO_LONG"
    assert connection.closed


async def test_deepgram_tts_streaming_rejects_compressed_encodings() -> None:
    tts = make_tts(FakeSdk(), encoding=AudioEncoding.MP3)

    with pytest.raises(ValueError, match="linear16, mulaw, or alaw"):
        tts.stream("Hallo")
    with pytest.raises(ValueError, match="linear16, mulaw, or alaw"):
        tts.session()
    with pytest.raises(ValueError, match="linear16, mulaw, or alaw"):
        await tts.connect()


async def test_deepgram_tts_streaming_rejects_containers() -> None:
    tts = make_tts(FakeSdk(), container=AudioContainer.WAV)

    with pytest.raises(ValueError, match="requires no container"):
        tts.stream("Hallo")


async def test_deepgram_tts_stream_accepts_the_none_container() -> None:
    connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
    tts = make_tts(FakeSdk(connection), container=AudioContainer.NONE)

    assert await collect(tts.stream("Hallo")) == [b"audio"]


async def test_deepgram_tts_stream_rejects_empty_text_chunks() -> None:
    connection = FakeConnection([])
    tts = make_tts(FakeSdk(connection))

    with pytest.raises(ValueError, match="at least one non-empty chunk"):
        await collect(tts.stream(text_stream("")))

    assert connection.controls == []


async def test_deepgram_tts_stream_propagates_sender_errors() -> None:
    connection = FakeConnection([], send_error=RuntimeError("socket failed"))
    tts = make_tts(FakeSdk(connection))

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(tts.stream("Hallo"))

    assert connection.closed


async def test_deepgram_tts_stream_waits_for_audio_after_sending_text() -> None:
    class SlowConnection(FakeConnection):
        async def __aiter__(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.01)
            yield ControlMessage(type="Flushed")

    connection = SlowConnection([])
    tts = make_tts(FakeSdk(connection))

    assert await collect(tts.stream("Hallo")) == []


async def test_deepgram_tts_stream_receives_while_text_is_still_sending() -> None:
    release = asyncio.Event()

    async def slow_text() -> AsyncIterator[str]:
        yield "Hallo"
        await release.wait()

    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection))
    stream = tts.stream(slow_text(), flush_on=FlushMode.FIRST_CHUNK)
    async with asyncio.timeout(2):
        assert await anext(stream) == b"Hallo"
        release.set()
        assert await anext(stream, None) is None


async def test_deepgram_tts_consumer_can_stop_early() -> None:
    connection = FakeConnection([b"au", b"dio", ControlMessage(type="Flushed")])
    tts = make_tts(FakeSdk(connection))

    async with tts.stream("Hallo") as speech:
        assert await anext(speech) == b"au"

    assert connection.closed


async def test_deepgram_tts_connects_once_per_stream() -> None:
    connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
    sdk = FakeSdk(connection)
    tts = make_tts(sdk)

    await collect(tts.stream("Hallo"))
    await collect(tts.stream("Hallo", sample_rate=16000))

    assert [call["sample_rate"] for call in sdk.v1.calls] == ["24000", "16000"]
    assert connection.closed


async def test_deepgram_client_closes_the_owned_transport(
    monkeypatch: pytest.MonkeyPatch, deepgram_sdk: FakeDeepgramModules
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "environment-key")

    async with Client() as client:
        await client.tts().generate("Hallo")

    assert deepgram_sdk.api_keys == ["environment-key"]
    assert deepgram_sdk.transport.closed


async def test_deepgram_client_uses_an_explicit_api_key(
    deepgram_sdk: FakeDeepgramModules,
) -> None:
    Client(api_key="explicit-key")

    assert deepgram_sdk.api_keys == ["explicit-key"]


async def test_deepgram_injected_sdk_client_keeps_its_transport(
    deepgram_sdk: FakeDeepgramModules,
) -> None:
    client = Client(sdk_client=cast(Any, deepgram_sdk.client))

    await client.aclose()

    assert client.sdk is deepgram_sdk.client
    assert not deepgram_sdk.transport.closed


def test_deepgram_api_key_and_sdk_client_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'sdk_client'"):
        Client(api_key="key", sdk_client=cast(Any, FakeSdk()))


def test_deepgram_client_uses_the_official_sdk(
    deepgram_sdk: FakeDeepgramModules,
) -> None:
    client = Client("key")

    assert client.sdk is deepgram_sdk.client
    assert deepgram_sdk.api_keys == ["key"]
    assert deepgram_sdk.client_transports == [deepgram_sdk.transport]
    assert deepgram_sdk.transport.keepalive_seconds == 120


def test_deepgram_client_explains_the_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "deepgram", None)

    with pytest.raises(ImportError, match=r"vocalbin\[deepgram\]"):
        Client("key")


async def test_deepgram_tts_socket_messages_use_the_official_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "deepgram.speak.v1.types",
        SimpleNamespace(SpeakV1Text=lambda *, text: ("Speak", text)),
    )
    connection = FakeConnection([ControlMessage(type="Flushed")])

    await collect(make_tts(FakeSdk(connection)).stream("Hallo"))

    assert connection.texts == [("Speak", "Hallo")]


async def test_deepgram_tts_overrides_use_the_codec_sample_rate() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk)

    await tts.generate("Hallo", encoding=AudioEncoding.FLAC)

    assert sdk.v1.generate_calls[0]["sample_rate"] == 48000
    assert sdk.v1.generate_calls[0]["model"] == "aura-2-thalia-en"


async def test_deepgram_tts_overrides_preserve_handle_options() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk, model="aura-2-hera-en", sample_rate=16000)

    audio = await tts.generate("Hallo", container=AudioContainer.WAV)

    assert audio.format.sample_rate == 16000
    assert sdk.v1.generate_calls[0]["model"] == "aura-2-hera-en"
    assert sdk.v1.generate_calls[0]["sample_rate"] == 16000


@pytest.mark.parametrize(
    ("encoding", "rate"),
    [
        ("mp3", None),
        ("opus", None),
        ("aac", None),
        ("mulaw", 8000),
        ("alaw", 8000),
        ("flac", 48000),
    ],
)
async def test_deepgram_tts_sends_codec_specific_sample_rates(
    encoding: str, rate: int | None
) -> None:
    sdk = FakeSdk()
    await make_tts(sdk).generate("Hello", encoding=AudioEncoding(encoding))
    assert sdk.v1.generate_calls[0].get("sample_rate") == rate
    await make_tts(sdk, encoding=AudioEncoding(encoding)).generate("Hello")
    assert sdk.v1.generate_calls[1].get("sample_rate") == rate


@pytest.mark.parametrize(
    ("encoding", "container", "content_type", "sample_rate"),
    [
        ("linear16", "wav", "audio/wav", 24000),
        ("mulaw", "wav", "audio/wav", 8000),
        ("alaw", "wav", "audio/wav", 8000),
        ("opus", "ogg", "audio/ogg", 48000),
        ("mp3", None, "audio/mpeg", 22050),
        ("aac", None, "audio/aac", 22050),
        ("flac", None, "audio/flac", 48000),
    ],
)
async def test_deepgram_rest_audio_format_matches_provider_defaults(
    encoding: str,
    container: str | None,
    content_type: str,
    sample_rate: int,
) -> None:
    audio = await make_tts(FakeSdk(), encoding=AudioEncoding(encoding)).generate(
        "Hello"
    )

    assert audio.format.container == container
    assert audio.content_type == content_type
    assert audio.format.sample_rate == sample_rate


async def test_deepgram_rest_audio_format_preserves_explicit_raw_output() -> None:
    sdk = FakeSdk()

    audio = await make_tts(sdk, container=AudioContainer.NONE).generate("Hello")

    assert audio.format.container is None
    assert audio.content_type == "audio/pcm"
    assert sdk.v1.generate_calls[0]["container"] == "none"


async def test_deepgram_none_selects_the_default_of_the_new_encoding() -> None:
    sdk = FakeSdk()
    tts = make_tts(sdk, sample_rate=48000)

    audio = await tts.generate("Hallo", encoding=AudioEncoding.MULAW, sample_rate=None)

    assert audio.format.sample_rate == 8000
    assert sdk.v1.generate_calls[-1]["sample_rate"] == 8000
    assert tts.options.sample_rate == 48000


async def test_deepgram_connect_reuses_the_socket_across_requests() -> None:
    connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
    sdk = FakeSdk(connection)
    client = Client(sdk_client=cast(Any, sdk))
    tts = client.tts()

    await asyncio.gather(tts.connect(), tts.connect())
    assert len(sdk.v1.calls) == 1
    assert connection.texts == []
    assert await collect(tts.stream("First")) == [b"audio"]
    handle_with_equal_options = client.tts()
    assert await collect(handle_with_equal_options.stream("Second")) == [b"audio"]
    assert len(sdk.v1.calls) == 1
    assert not connection.closed

    await client.aclose()
    await client.aclose()
    assert connection.closed
    with pytest.raises(RuntimeError, match="closed"):
        await tts.connect()


async def test_deepgram_connect_replaces_a_closed_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    connections: list[FakeConnection] = []

    def connect(**params: Any) -> FakeManager:
        sdk.v1.calls.append(params)
        connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
        connection._websocket = SimpleNamespace(state=SimpleNamespace(name="OPEN"))
        connections.append(connection)
        return FakeManager(connection)

    monkeypatch.setattr(sdk.v1, "connect", connect)
    async with Client(sdk_client=cast(Any, sdk)) as client:
        tts = client.tts()
        await tts.connect()
        await tts.connect()
        assert len(connections) == 1
        connections[0]._websocket.state.name = "CLOSED"
        await tts.connect()
        assert await collect(tts.stream("Moin")) == [b"audio"]

    assert len(connections) == 2
    assert connections[0].closed and connections[1].closed


async def test_deepgram_warm_sockets_serve_only_their_own_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    connections: list[FakeConnection] = []

    def connect(**params: Any) -> FakeManager:
        sdk.v1.calls.append(params)
        connection = FakeConnection([b"audio", ControlMessage(type="Flushed")])
        connections.append(connection)
        return FakeManager(connection)

    monkeypatch.setattr(sdk.v1, "connect", connect)
    client = Client(sdk_client=cast(Any, sdk))
    tts = client.tts()
    await tts.connect()

    await collect(tts.stream("First", sample_rate=16000))
    assert not connections[0].closed
    assert connections[1].closed

    narrowband = tts.with_options(sample_rate=16000)
    await narrowband.connect()
    await collect(narrowband.stream("Second"))
    await collect(tts.stream("Third"))
    assert len(sdk.v1.calls) == 3

    await client.aclose()
    assert connections[0].closed
    assert connections[2].closed


async def test_deepgram_discards_incomplete_reused_streams() -> None:
    connection = FakeConnection([b"audio", b"more", ControlMessage(type="Flushed")])
    sdk = FakeSdk(connection)
    client = Client(sdk_client=cast(Any, sdk))
    tts = client.tts()
    await tts.connect()

    stream = tts.stream("First")
    assert await anext(stream) == b"audio"
    await stream.aclose()
    assert connection.closed

    await collect(tts.stream("Second"))
    assert len(sdk.v1.calls) == 2
    await client.aclose()


async def test_deepgram_close_during_connect_releases_the_late_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowManager(FakeManager):
        async def __aenter__(self) -> FakeConnection:
            entered.set()
            await release.wait()
            return self.connection

    monkeypatch.setattr(
        sdk.v1, "connect", lambda **params: SlowManager(sdk.v1.connection)
    )
    client = Client(sdk_client=cast(Any, sdk))
    opening = asyncio.create_task(client.tts().connect())
    async with asyncio.timeout(5):
        await entered.wait()
        closing = asyncio.create_task(client.aclose())
        release.set()
        await asyncio.gather(opening, closing)

    assert sdk.v1.connection.closed


async def test_deepgram_opens_independent_sockets_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    all_handshakes_started = asyncio.Barrier(3)

    class HandshakeManager(FakeManager):
        async def __aenter__(self) -> FakeConnection:
            await all_handshakes_started.wait()
            return self.connection

    monkeypatch.setattr(
        sdk.v1, "connect", lambda **params: HandshakeManager(FlushingConnection())
    )
    async with asyncio.timeout(5), Client(sdk_client=cast(Any, sdk)) as client:
        tts = client.tts()
        audio = await asyncio.gather(
            collect(tts.stream("one")),
            collect(tts.stream("two")),
            client.tts(sample_rate=16000).connect(),
        )

    assert audio == [[b"one"], [b"two"], None]


async def test_deepgram_close_during_a_stream_handshake_releases_its_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk(FlushingConnection())
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowManager(FakeManager):
        async def __aenter__(self) -> FakeConnection:
            entered.set()
            await release.wait()
            return self.connection

    monkeypatch.setattr(
        sdk.v1, "connect", lambda **params: SlowManager(sdk.v1.connection)
    )
    client = Client(sdk_client=cast(Any, sdk))
    async with asyncio.timeout(5):
        streaming = asyncio.create_task(collect(client.tts().stream("Moin")))
        await entered.wait()
        closing = asyncio.create_task(client.aclose())
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        await closing
        assert sdk.v1.connection.closed
        await streaming


async def test_deepgram_serializes_requests_without_mixing_audio() -> None:
    class EchoConnection(FakeConnection):
        def __init__(self) -> None:
            super().__init__([])
            self.responses: asyncio.Queue[Any] = asyncio.Queue()
            self.text = ""

        async def send_text(self, message: Any) -> None:
            self.text += message["text"]

        async def send_flush(self) -> None:
            self.responses.put_nowait(self.text.encode())
            self.responses.put_nowait(ControlMessage(type="Flushed"))
            self.text = ""

        async def __aiter__(self) -> AsyncIterator[Any]:
            while True:
                yield await self.responses.get()

    connection = EchoConnection()
    sdk = FakeSdk(connection)
    async with Client(sdk_client=cast(Any, sdk)) as client:
        tts = client.tts()
        await tts.connect()
        first, second = await asyncio.gather(
            collect(tts.stream("first")), collect(tts.stream("second"))
        )
        assert first == [b"first"]
        assert second == [b"second"]
        assert len(sdk.v1.calls) == 1
    assert connection.closed


async def test_deepgram_cancellation_during_text_input_invalidates_the_socket() -> None:
    started = asyncio.Event()

    async def text() -> AsyncIterator[str]:
        yield "First"
        started.set()
        await asyncio.Event().wait()

    class WaitingConnection(FakeConnection):
        async def __aiter__(self) -> AsyncIterator[Any]:
            await asyncio.Event().wait()
            yield b"unreachable"

    connection = WaitingConnection([])
    client = Client(sdk_client=cast(Any, FakeSdk(connection)))
    tts = client.tts()
    await tts.connect()
    task = asyncio.create_task(collect(tts.stream(text())))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert connection.closed
    await client.aclose()


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (FlushMode.END, [b"onetwothree"]),
        (FlushMode.FIRST_CHUNK, [b"one", b"twothree"]),
        (FlushMode.CHUNK, [b"one", b"two", b"three"]),
    ],
)
async def test_deepgram_flush_modes_drain_all_acknowledgements(
    mode: FlushMode, expected: list[bytes]
) -> None:
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection), flush_on=mode)

    assert await collect(tts.stream(text_stream("one", "", "two", "three"))) == expected
    assert len(connection.controls) == len(expected)
    assert connection.closed


@pytest.mark.parametrize("mode", [FlushMode.FIRST_CHUNK, FlushMode.CHUNK])
async def test_deepgram_flushes_first_audio_before_text_input_finishes(
    mode: FlushMode,
) -> None:
    connection = FlushingConnection()
    sdk = FakeSdk(connection)
    release = asyncio.Event()

    async def phrases() -> AsyncIterator[str]:
        yield "First."
        await release.wait()
        yield "Second."

    async with Client(sdk_client=cast(Any, sdk)) as client:
        tts = client.tts()
        await tts.connect()
        async with tts.stream(phrases(), flush_on=mode) as stream:
            assert await asyncio.wait_for(anext(stream), 2) == b"First."
            assert not release.is_set()
            release.set()
            assert [chunk async for chunk in stream] == [b"Second."]
            assert not connection.closed
            assert await collect(tts.stream("Next.")) == [b"Next."]
            assert len(sdk.v1.calls) == 1


async def test_deepgram_flush_mode_can_be_overridden_per_call() -> None:
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection), flush_on=FlushMode.CHUNK)

    await collect(tts.stream(text_stream("one", "two"), flush_on=FlushMode.END))
    assert len(connection.controls) == 1
    assert tts.options.flush_on == "chunk"

    await collect(tts.stream("single", flush_on=FlushMode.FIRST_CHUNK))
    assert len(connection.controls) == 2


async def test_deepgram_rejects_invalid_flush_modes_before_connecting() -> None:
    sdk = FakeSdk()

    with pytest.raises(ValidationError, match="flush_on"):
        make_tts(sdk, flush_on="unknown")
    with pytest.raises(ValidationError, match="flush_on"):
        make_tts(sdk).stream("Hi", flush_on=cast(Any, "unknown"))

    assert not sdk.v1.calls


async def test_deepgram_flushes_respect_the_rolling_provider_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [10.0]
    waits: list[float] = []

    async def sleep(delay: float) -> None:
        waits.append(delay)
        now[0] += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(deepgram.tts.connection, "monotonic", lambda: now[0])
    monkeypatch.setattr(deepgram.tts.connection, "sleep", sleep)
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection), flush_on=FlushMode.CHUNK)

    result = await collect(tts.stream(text_stream(*["phrase"] * 21)))

    assert result == [b"phrase"] * 21
    assert waits == [60.0]
    assert len(connection.controls) == 21


async def test_deepgram_default_streams_use_independent_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    connections: list[FlushingConnection] = []

    def connect(**params: Any) -> FakeManager:
        connection = FlushingConnection()
        connections.append(connection)
        return FakeManager(connection)

    monkeypatch.setattr(sdk.v1, "connect", connect)
    client = Client(sdk_client=cast(Any, sdk))
    tts = client.tts()
    async with tts.stream("first") as first:
        assert await anext(first) == b"first"
        async with asyncio.timeout(2):
            assert await collect(tts.stream("second")) == [b"second"]
        assert connections[1].closed
        assert not connections[0].closed
        await client.aclose()
        assert connections[0].closed
        with pytest.raises(RuntimeError, match="closed"):
            await anext(tts.stream("third"))


async def test_deepgram_session_ignores_flush_on_and_follows_the_caller() -> None:
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection), flush_on=FlushMode.CHUNK)

    async with tts.session() as speech:
        await speech.flush()
        await speech.send("one")
        await speech.flush()
        await speech.flush()
        await speech.send("two")
        await speech.send("three")
        await speech.finish()
        chunks = await collect(speech)

    assert chunks == [b"one", b"twothree"]
    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 24000)
    assert len(connection.controls) == 2
    assert connection.closed


async def test_deepgram_session_delivers_audio_before_the_text_is_finished() -> None:
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection))

    async with tts.session(sample_rate=16000) as speech, asyncio.timeout(2):
        await speech.send("First.")
        await speech.flush()
        assert await anext(speech) == b"First."
        await speech.send("Second.")
        await speech.finish()
        assert await collect(speech) == [b"Second."]

    assert speech.format.sample_rate == 16000


async def test_deepgram_session_can_be_left_before_it_finishes() -> None:
    connection = FlushingConnection()
    tts = make_tts(FakeSdk(connection))

    async with tts.session() as speech:
        await speech.send("Hallo")
        await asyncio.sleep(0)

    assert connection.closed


async def test_deepgram_rest_failures_are_raised_as_vocalbin_errors(
    deepgram_api_error: Any,
) -> None:
    sdk = FakeSdk()

    async def generate(**kwargs: Any) -> AsyncIterator[bytes]:
        raise deepgram_api_error(
            status_code=400,
            headers={"dg-request-id": "header-id"},
            body={"err_code": "INVALID", "err_msg": "Bad model", "request_id": "id"},
        )
        yield b""

    sdk.v1.audio = SimpleNamespace(generate=generate)

    with pytest.raises(TextToSpeechError, match="Bad model") as error:
        await make_tts(sdk).generate("Hallo")

    assert error.value.provider == "deepgram"
    assert error.value.error_code == "INVALID"
    assert error.value.status_code == 400
    assert error.value.request_id == "id"


async def test_deepgram_handshake_failures_do_not_leak_the_api_key(
    monkeypatch: pytest.MonkeyPatch, deepgram_api_error: Any
) -> None:
    sdk = FakeSdk()

    class RejectingManager(FakeManager):
        async def __aenter__(self) -> FakeConnection:
            raise deepgram_api_error(
                status_code=401,
                headers={"Authorization": "Token secret"},
                body="Websocket initialized with invalid credentials.",
            )

    monkeypatch.setattr(
        sdk.v1, "connect", lambda **params: RejectingManager(sdk.v1.connection)
    )
    client = Client(sdk_client=cast(Any, sdk))
    tts = client.tts()

    with pytest.raises(TextToSpeechError, match="invalid credentials") as error:
        await collect(tts.stream("Hallo"))
    assert error.value.status_code == 401
    assert "secret" not in str(error.value.__cause__)

    with pytest.raises(TextToSpeechError, match="invalid credentials"):
        await tts.connect()
    await client.aclose()


async def test_deepgram_errors_without_a_body_keep_the_request_id(
    deepgram_api_error: Any,
) -> None:
    async def transcribe_file(**kwargs: Any) -> Any:
        raise deepgram_api_error(
            status_code=502, headers={"DG-Request-Id": "header-id"}
        )

    media = SimpleNamespace(transcribe_file=transcribe_file)
    sdk = SimpleNamespace(listen=SimpleNamespace(v1=SimpleNamespace(media=media)))

    with pytest.raises(SpeechToTextError, match="status 502") as error:
        await Client(sdk_client=cast(Any, sdk)).stt().transcribe(b"audio")

    assert error.value.request_id == "header-id"
    assert error.value.error_code is None


async def test_deepgram_socket_failures_are_raised_as_vocalbin_errors(
    deepgram_api_error: Any, websocket_exception: Any
) -> None:
    connection = FakeConnection([], send_error=websocket_exception("socket broke"))
    tts = make_tts(FakeSdk(connection))

    with pytest.raises(TextToSpeechError, match="socket broke") as error:
        await collect(tts.stream("Hallo"))

    assert error.value.status_code is None


async def test_deepgram_errors_pass_through_without_the_optional_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "deepgram.core.api_error", None)
    connection = FakeConnection([], send_error=RuntimeError("unrelated"))

    with pytest.raises(RuntimeError, match="unrelated"):
        await collect(make_tts(FakeSdk(connection)).stream("Hallo"))
