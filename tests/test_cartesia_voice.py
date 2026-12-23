import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import Audio, AudioFormat, Container, Encoding, ProviderError
from vocalbin.cartesia import Voice, VoiceConfig, VoiceId, VoiceOptions

PCM = AudioFormat(Encoding.PCM_S16LE, 24000)
MP3 = AudioFormat(Encoding.MP3)


class FakeContext:
    def __init__(self, *events: Any, push_error: Exception | None = None) -> None:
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
        for item in self.events:
            await asyncio.sleep(0)
            yield item
        self.receive_finished = True

    async def cancel(self) -> None:
        self.cancelled = True


class HangingContext(FakeContext):
    async def receive(self) -> AsyncIterator[Any]:
        await asyncio.Event().wait()
        yield


class FakeSocket:
    def __init__(self, *contexts: FakeContext) -> None:
        self.contexts = list(contexts)
        self.requests: list[dict[str, Any]] = []
        self.lost = asyncio.Event()
        self.state = SimpleNamespace(name="OPEN")
        self._connection = SimpleNamespace(wait_closed=self.lost.wait, state=self.state)
        self.opened = 0
        self.closed = 0

    def context(self, **params: Any) -> FakeContext:
        self.requests.append(params)
        return self.contexts.pop(0)

    def lose_connection(self) -> None:
        self.state.name = "CLOSED"
        self.lost.set()

    async def __aenter__(self) -> "FakeSocket":
        await asyncio.sleep(0)
        self.opened += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed += 1


class FakeSdk:
    def __init__(self, *sockets: FakeSocket) -> None:
        self.sockets = list(sockets)
        self.requests: list[dict[str, Any]] = []
        self.failure: Exception | None = None
        self.closed = False
        self.tts = SimpleNamespace(
            websocket_connect=lambda: self.sockets.pop(0),
            with_streaming_response=SimpleNamespace(generate=self._generate),
        )

    @asynccontextmanager
    async def _generate(self, **params: Any) -> AsyncIterator[Any]:
        if self.failure is not None:
            raise self.failure

        async def iter_bytes() -> AsyncIterator[bytes]:
            yield b"gene"
            yield b"rated"

        self.requests.append(params)
        yield SimpleNamespace(iter_bytes=iter_bytes)

    async def close(self) -> None:
        self.closed = True


def make_voice(sdk: FakeSdk, voice: str = "voice-id", **options: Any) -> Voice:
    return Voice(voice, sdk=cast(Any, sdk), **options)


def voice_speaking(*contexts: FakeContext, **options: Any) -> Voice:
    return make_voice(FakeSdk(FakeSocket(*contexts)), **options)


def event(type_: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=type_, **values)


def audio(data: bytes) -> SimpleNamespace:
    return event("chunk", audio=data)


DONE = event("done")


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [chunk async for chunk in stream]


async def phrases(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


async def test_raw_audio_is_spoken_over_one_shared_socket() -> None:
    first = FakeContext(
        event("timestamps"), audio(b"one"), event("chunk", audio=None), DONE
    )
    second = FakeContext(audio(b"two"), DONE)
    socket = FakeSocket(first, second)
    voice = make_voice(FakeSdk(socket), max_buffer_delay_ms=100, timeout_seconds=3)

    async with voice.speak("Hallo") as speech:
        assert speech.format == PCM
        assert await collect(speech) == [b"one"]
    assert await voice.with_options(speed=1.1).speak("Hallo") == Audio(b"two", PCM)

    assert first.pushed == ["Hallo"]
    assert first.finished and first.receive_finished and second.receive_finished
    assert not first.cancelled
    assert socket.opened == 1
    assert socket.requests[0] == {
        "timeout": 3,
        "max_buffer_delay_ms": 100,
        "model_id": "sonic-3.5",
        "voice": {"mode": "id", "id": "voice-id"},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 24000,
        },
    }
    assert socket.requests[1]["generation_config"] == {"speed": 1.1}


async def test_text_chunks_are_sent_as_they_arrive() -> None:
    context = FakeContext(audio(b"audio"), DONE)

    spoken = await voice_speaking(context).speak(phrases("", "Hallo ", "Welt"))

    assert spoken.data == b"audio"
    assert context.pushed == ["Hallo ", "Welt"]
    assert context.finished


@pytest.mark.parametrize(
    ("requested", "resolved", "output_format"),
    [
        pytest.param(
            MP3,
            AudioFormat(Encoding.MP3, 44100, bit_rate=128000),
            {"container": "mp3", "sample_rate": 44100, "bit_rate": 128000},
            id="mp3",
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_F32LE, 48000, container=Container.WAV),
            AudioFormat(Encoding.PCM_F32LE, 48000, container=Container.WAV),
            {"container": "wav", "encoding": "pcm_f32le", "sample_rate": 48000},
            id="wav",
        ),
    ],
)
async def test_files_are_requested_over_http(
    requested: AudioFormat, resolved: AudioFormat, output_format: dict[str, Any]
) -> None:
    sdk = FakeSdk()
    voice = make_voice(sdk, format=requested)

    await voice.warm_up()
    spoken = await voice.speak(phrases("Hal", "lo"))

    assert spoken == Audio(b"generated", resolved)
    assert sdk.requests == [
        {
            "transcript": "Hallo",
            "model_id": "sonic-3.5",
            "voice": {"mode": "id", "id": "voice-id"},
            "output_format": output_format,
        }
    ]


def test_every_option_is_sent_under_cartesias_name() -> None:
    config = VoiceConfig(
        voice=VoiceId.SKYLAR_FRIENDLY_GUIDE,
        model="sonic-future",
        format=AudioFormat(Encoding.MULAW, 8000),
        language=" DE ",
        emotion="happy",
        speed=1.2,
        volume=0.8,
        pronunciation_dict_id="dictionary-id",
        max_buffer_delay_ms=50,
        timeout_seconds=3,
    )

    assert config.request_params() == {
        "model_id": "sonic-future",
        "voice": {"mode": "id", "id": VoiceId.SKYLAR_FRIENDLY_GUIDE.value},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_mulaw",
            "sample_rate": 8000,
        },
        "language": "de",
        "pronunciation_dict_id": "dictionary-id",
        "generation_config": {"emotion": "happy", "speed": 1.2, "volume": 0.8},
    }


def test_option_keywords_mirror_the_validated_config() -> None:
    assert {"voice", *VoiceOptions.__annotations__} == set(VoiceConfig.model_fields)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"voice": " "}, id="blank-voice"),
        pytest.param({"emotion": " "}, id="blank-emotion"),
        pytest.param({"pronunciation_dict_id": " "}, id="blank-dictionary"),
        pytest.param({"language": "eng"}, id="three-letter-language"),
        pytest.param({"speed": 0.59}, id="slow-speed"),
        pytest.param({"volume": 2.01}, id="loud-volume"),
        pytest.param({"max_buffer_delay_ms": -1}, id="negative-delay"),
        pytest.param({"timeout_seconds": 0}, id="zero-timeout"),
        pytest.param({"generation_config": {"speed": 1.0}}, id="wire-field"),
        pytest.param({"format": AudioFormat(Encoding.OPUS)}, id="opus"),
        pytest.param({"format": AudioFormat(Encoding.PCM_S16LE, 12345)}, id="rate"),
        pytest.param(
            {"format": AudioFormat(Encoding.MP3, container=Container.WAV)}, id="mp3-wav"
        ),
        pytest.param({"format": AudioFormat(Encoding.MP3, bit_rate=1)}, id="mp3-bits"),
        pytest.param(
            {"format": AudioFormat(Encoding.PCM_S16LE, bit_rate=128000)}, id="pcm-bits"
        ),
        pytest.param(
            {"format": AudioFormat(Encoding.PCM_S16LE, channels=2)}, id="stereo"
        ),
    ],
)
def test_options_cartesia_would_refuse_are_rejected_up_front(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        VoiceConfig(**{"voice": "voice-id", **options})


async def test_with_options_changes_only_what_is_named() -> None:
    voice = make_voice(FakeSdk(), language="de", emotion="calm")
    derived = voice.with_options("other", emotion=None)

    assert derived.sdk is voice.sdk
    assert derived.options == VoiceConfig(voice="other", language="de")
    assert voice.options.emotion == "calm"


async def test_blank_text_is_rejected() -> None:
    context = FakeContext()
    voice = voice_speaking(context)

    with pytest.raises(ValueError, match="text must not be blank"):
        voice.speak("   ")
    with pytest.raises(ValueError, match="at least one non-blank chunk"):
        await voice.speak(phrases(""))
    assert context.cancelled


async def test_leaving_the_speech_early_stops_generation_on_the_server() -> None:
    context = FakeContext(audio(b"audio"), DONE)

    async with voice_speaking(context).speak("Hallo") as speech:
        assert await anext(speech) == b"audio"

    assert context.cancelled


@pytest.mark.parametrize(
    ("title", "message"),
    [("Invalid model", "Invalid model"), (None, "Cartesia could not speak")],
)
async def test_failed_generations_are_provider_errors(
    title: str | None, message: str
) -> None:
    failure = event(
        "error", message=None, title=title, error_code="not_found", status_code=400
    )
    context = FakeContext(failure)

    with pytest.raises(ProviderError, match=message) as error:
        await voice_speaking(context).speak("Hallo")

    assert error.value.provider == "cartesia"
    assert error.value.error_code == "not_found"
    assert error.value.status_code == 400
    assert context.receive_finished
    assert not context.cancelled


async def test_a_response_without_an_end_is_a_provider_error() -> None:
    context = FakeContext()
    with pytest.raises(ProviderError, match="without a terminal response"):
        await voice_speaking(context).speak("Hallo")
    assert context.cancelled


async def test_sending_failures_end_the_speech() -> None:
    context = FakeContext(push_error=RuntimeError("socket failed"))
    with pytest.raises(RuntimeError, match="socket failed"):
        await voice_speaking(context).speak("Hallo")
    assert context.cancelled


async def test_sdk_failures_are_provider_errors(cartesia_error: Any) -> None:
    failure = cartesia_error("lost")
    sdk = FakeSdk(FakeSocket(FakeContext(push_error=failure)))
    sdk.failure = cartesia_error("")
    voice = make_voice(sdk)

    with pytest.raises(ProviderError, match="lost") as over_socket:
        await voice.speak("Hallo")
    with pytest.raises(ProviderError, match=cartesia_error.__name__) as over_http:
        await voice.with_options(format=MP3).speak("Hallo")

    assert over_socket.value.__cause__ is failure
    assert over_http.value.provider == "cartesia"
    assert over_http.value.status_code is None


async def test_rejected_handshakes_are_provider_errors(cartesia_error: Any) -> None:
    class RejectingSocket(FakeSocket):
        async def __aenter__(self) -> FakeSocket:
            raise cartesia_error("handshake rejected")

    with pytest.raises(ProviderError, match="handshake rejected"):
        await make_voice(FakeSdk(RejectingSocket())).warm_up()


async def test_errors_pass_through_without_the_optional_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cartesia", None)
    sdk = FakeSdk()
    sdk.failure = RuntimeError("untouched")

    with pytest.raises(RuntimeError, match="untouched"):
        await make_voice(sdk, format=MP3).speak("Hallo")


async def test_warm_up_opens_the_socket_once_without_speaking() -> None:
    socket = FakeSocket(FakeContext(audio(b"audio"), DONE))
    voice = make_voice(FakeSdk(socket))
    derived = voice.with_options(language="de")

    await asyncio.gather(voice.warm_up(), derived.warm_up())
    assert socket.requests == []
    assert (await voice.speak("Hallo")).data == b"audio"
    assert socket.opened == 1

    await derived.aclose()
    assert socket.closed == 0
    await voice.aclose()
    assert socket.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        await derived.warm_up()


async def test_closing_during_warm_up_releases_the_late_socket() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowSocket(FakeSocket):
        async def __aenter__(self) -> FakeSocket:
            entered.set()
            await release.wait()
            return await super().__aenter__()

    socket = SlowSocket()
    voice = make_voice(FakeSdk(socket))
    async with asyncio.timeout(5):
        opening = asyncio.create_task(voice.warm_up())
        await entered.wait()
        closing = asyncio.create_task(voice.aclose())
        release.set()
        await asyncio.gather(opening, closing)
    assert socket.closed == 1


async def test_a_lost_connection_wakes_every_reader_and_is_replaced() -> None:
    lost = FakeSocket(HangingContext(), HangingContext())
    voice = make_voice(FakeSdk(lost, FakeSocket(FakeContext(DONE))))

    async with asyncio.timeout(5):
        readers = [asyncio.create_task(collect(voice.speak("hello"))) for _ in range(2)]
        while lost.contexts:
            await asyncio.sleep(0)
        lost.lose_connection()
        for reader in readers:
            with pytest.raises(ProviderError, match="closed the connection"):
                await reader
        assert (await voice.speak("again")).data == b""
    assert lost.closed == 1


async def test_a_socket_that_closed_between_requests_is_replaced() -> None:
    previous = FakeSocket()
    voice = make_voice(FakeSdk(previous, FakeSocket(FakeContext(DONE))))

    await voice.warm_up()
    previous.lose_connection()
    await voice.speak("hello")

    assert previous.closed == 1


async def test_audio_is_decoded_only_once() -> None:
    class Chunk:
        type = "chunk"
        reads = 0

        @property
        def audio(self) -> bytes:
            self.reads += 1
            return b"audio"

    chunk = Chunk()
    assert (await voice_speaking(FakeContext(chunk, DONE)).speak("Hi")).data == b"audio"
    assert chunk.reads == 1


async def test_a_voice_closes_the_sdk_it_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[str, Any]] = []
    sdk = FakeSdk()

    def create(*, api_key: str, http_client: Any) -> FakeSdk:
        created.append((api_key, http_client))
        return sdk

    module = SimpleNamespace(
        AsyncCartesia=create, DefaultAsyncHttpxClient=SimpleNamespace
    )
    monkeypatch.setitem(sys.modules, "cartesia", module)
    monkeypatch.setenv("CARTESIA_API_KEY", "environment-key")

    async with Voice("voice-id") as voice:
        assert voice.sdk is cast(Any, sdk)
    Voice("voice-id", api_key="explicit-key")

    assert sdk.closed
    assert [api_key for api_key, _ in created] == ["environment-key", "explicit-key"]
    assert created[0][1].limits.keepalive_expiry == 120


async def test_an_injected_sdk_stays_open() -> None:
    sdk = FakeSdk()
    async with make_voice(sdk):
        pass
    assert not sdk.closed


def test_an_api_key_and_an_sdk_exclude_each_other() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'sdk'"):
        Voice("voice-id", api_key="key", sdk=cast(Any, FakeSdk()))


def test_the_missing_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cartesia", None)
    with pytest.raises(ImportError, match=r"vocalbin\[cartesia\]"):
        Voice("voice-id", api_key="key")


async def test_the_real_sdk_reuses_and_replaces_its_socket() -> None:
    cartesia = pytest.importorskip("cartesia")
    websockets = pytest.importorskip("websockets.asyncio.server")
    connections = 0

    async def serve(socket: Any) -> None:
        nonlocal connections
        connections += 1
        text = ""
        async for frame in socket:
            request = json.loads(frame)
            if request["continue"]:
                text = request["transcript"]
                continue
            if text == "drop":
                await socket.close()
                return
            is_error = text == "error"
            response = {
                "context_id": request["context_id"],
                "done": True,
                "status_code": 400 if is_error else 200,
                "type": "error" if is_error else "done",
                "message": "invalid voice",
            }
            chunk = dict(response, type="chunk", done=False, data="YQ==")
            if not is_error:
                await socket.send(json.dumps(chunk))
            await socket.send(json.dumps(response))
            if text == "finish":
                await socket.close()
                return

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        async with (
            asyncio.timeout(10),
            cartesia.AsyncCartesia(api_key="local", websocket_base_url=url) as sdk,
            Voice("test", sdk=sdk) as voice,
        ):
            await voice.warm_up()
            for _ in range(20):
                assert (await voice.speak("hello")).data == b"a"
            with pytest.raises(ProviderError, match="invalid voice"):
                await voice.speak("error")
            assert connections == 1
            with pytest.raises(ProviderError, match="closed the connection"):
                await voice.speak("drop")
            assert (await voice.speak("again")).data == b"a"
            assert connections == 2
            assert (await voice.speak("finish")).data == b"a"
