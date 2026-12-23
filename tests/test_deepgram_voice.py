import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    ProviderError,
    deepgram,
)
from vocalbin.deepgram import Voice

PCM = AudioFormat(Encoding.PCM_S16LE, 24000)
PCM_16K = AudioFormat(Encoding.PCM_S16LE, 16000)
MP3 = AudioFormat(Encoding.MP3)


class ControlMessage(BaseModel):
    type: str


class WarningMessage(BaseModel):
    type: str = "Warning"
    description: str
    code: str


class FakeSocket:
    def __init__(
        self, messages: list[Any], send_error: Exception | None = None
    ) -> None:
        self.messages = messages
        self.send_error = send_error
        self.texts: list[Any] = []
        self.flushes = 0
        self.closed = False

    async def send_text(self, message: Any) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.texts.append(message)

    async def send_flush(self) -> None:
        self.flushes += 1

    async def __aiter__(self) -> AsyncIterator[Any]:
        for message in self.messages:
            await asyncio.sleep(0)
            yield message


class EchoSocket(FakeSocket):
    def __init__(self) -> None:
        super().__init__([])
        self.responses: asyncio.Queue[Any] = asyncio.Queue()
        self.text = ""

    async def send_text(self, message: Any) -> None:
        self.text += message["text"]

    async def send_flush(self) -> None:
        self.flushes += 1
        self.responses.put_nowait(self.text.encode())
        self.responses.put_nowait(ControlMessage(type="Flushed"))
        self.text = ""
        await asyncio.sleep(0)

    async def __aiter__(self) -> AsyncIterator[Any]:
        while True:
            yield await self.responses.get()


class SilentSocket(FakeSocket):
    async def __aiter__(self) -> AsyncIterator[Any]:
        await asyncio.Event().wait()
        yield b"unreachable"


class FakeManager:
    def __init__(self, socket: FakeSocket) -> None:
        self.socket = socket

    async def __aenter__(self) -> FakeSocket:
        return self.socket

    async def __aexit__(self, *args: object) -> None:
        self.socket.closed = True


class SlowManager(FakeManager):
    def __init__(self, socket: FakeSocket) -> None:
        super().__init__(socket)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __aenter__(self) -> FakeSocket:
        self.entered.set()
        await self.release.wait()
        return self.socket


class FakeSpeakV1:
    def __init__(self, manager: Callable[[], FakeManager]) -> None:
        self._manager = manager
        self.connects: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.audio = SimpleNamespace(generate=self._generate)

    def connect(self, **params: Any) -> FakeManager:
        self.connects.append(params)
        return self._manager()

    async def _generate(self, **params: Any) -> AsyncIterator[bytes]:
        self.requests.append(params)
        for chunk in (b"au", b"dio"):
            yield chunk


class FakeSdk:
    def __init__(self, manager: Callable[[], FakeManager]) -> None:
        self.v1 = FakeSpeakV1(manager)
        self.speak = SimpleNamespace(v1=self.v1)


def sdk_with(socket: FakeSocket | None = None) -> FakeSdk:
    shared = socket or FakeSocket([])
    return FakeSdk(lambda: FakeManager(shared))


def sdk_with_echo_sockets() -> tuple[FakeSdk, list[EchoSocket]]:
    opened: list[EchoSocket] = []

    def open_socket() -> FakeManager:
        opened.append(EchoSocket())
        return FakeManager(opened[-1])

    return FakeSdk(open_socket), opened


def make_voice(sdk: FakeSdk, voice: str = "aura-2-thalia-en", **options: Any) -> Voice:
    return Voice(voice, sdk=cast(Any, sdk), **options)


async def phrases(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [item async for item in stream]


@pytest.fixture(autouse=True)
def socket_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "deepgram.speak.v1.types",
        SimpleNamespace(SpeakV1Text=lambda *, text: {"type": "Speak", "text": text}),
    )


async def test_a_complete_text_needs_no_socket() -> None:
    sdk = sdk_with()

    audio = await make_voice(sdk).speak("Hallo aus vocalbin!")

    assert audio == Audio(b"audio", PCM)
    assert sdk.v1.connects == []
    assert sdk.v1.requests == [
        {
            "text": "Hallo aus vocalbin!",
            "model": "aura-2-thalia-en",
            "encoding": "linear16",
            "sample_rate": 24000,
            "container": "none",
        }
    ]


async def test_a_complete_text_can_be_iterated() -> None:
    async with make_voice(sdk_with()).speak("Hallo") as speech:
        assert speech.format == PCM
        assert await collect(speech) == [b"au", b"dio"]


async def test_compressed_audio_collects_text_chunks_into_one_request() -> None:
    sdk = sdk_with()
    voice = make_voice(sdk, "aura-2-hera-en", format=MP3)

    audio = await voice.speak(phrases("Hal", "", "lo"))

    assert audio.format == AudioFormat(Encoding.MP3, 22050)
    assert sdk.v1.connects == []
    assert sdk.v1.requests == [
        {"text": "Hallo", "model": "aura-2-hera-en", "encoding": "mp3"}
    ]


async def test_text_is_validated_before_a_request() -> None:
    sdk = sdk_with()
    voice = make_voice(sdk)

    with pytest.raises(ValueError, match="text must not be blank"):
        voice.speak("   ")
    with pytest.raises(ValueError, match="must not exceed 2000 characters"):
        voice.speak("a" * 2001)
    with pytest.raises(ValueError, match="must not exceed 2000 characters"):
        await voice.with_options(format=MP3).speak(phrases("a" * 1500, "b" * 1500))

    assert sdk.v1.connects == sdk.v1.requests == []


async def test_text_chunks_are_sent_over_a_socket_as_they_arrive() -> None:
    socket = FakeSocket(
        [ControlMessage(type="Metadata"), b"au", b"dio", ControlMessage(type="Flushed")]
    )
    sdk = sdk_with(socket)

    async with make_voice(sdk).speak(phrases("Dieser Text ", "", "strömt.")) as speech:
        assert await collect(speech) == [b"au", b"dio"]

    assert [message["text"] for message in socket.texts] == ["Dieser Text ", "strömt."]
    assert socket.flushes == 1
    assert socket.closed
    assert sdk.v1.connects == [
        {"model": "aura-2-thalia-en", "encoding": "linear16", "sample_rate": "24000"}
    ]


async def test_the_first_sentence_is_audible_while_text_is_still_written() -> None:
    class SpeakingSocket(EchoSocket):
        async def send_text(self, message: Any) -> None:
            self.responses.put_nowait(message["text"].encode())

        async def send_flush(self) -> None:
            self.responses.put_nowait(ControlMessage(type="Flushed"))

    release = asyncio.Event()

    async def llm() -> AsyncIterator[str]:
        yield "First. "
        await release.wait()
        yield "Second."

    async with asyncio.timeout(5):
        async with make_voice(sdk_with(SpeakingSocket())).speak(llm()) as speech:
            assert await anext(speech) == b"First. "
            release.set()
            assert await collect(speech) == [b"Second."]


async def test_replies_beyond_the_flush_limit_wait_for_the_next_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [10.0]
    waits: list[float] = []

    async def sleep(delay: float) -> None:
        waits.append(delay)
        now[0] += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(deepgram.sockets, "monotonic", lambda: now[0])
    monkeypatch.setattr(deepgram.sockets, "sleep", sleep)
    socket = EchoSocket()
    voice = make_voice(sdk_with(socket))

    for _ in range(20):
        assert await collect(voice.speak(phrases("Yes. ", "No."))) == [b"Yes. No."]
    assert (socket.flushes, waits) == (20, [])
    await collect(voice.speak(phrases("Moin")))
    assert waits == [60.0]


async def test_text_chunks_without_text_are_rejected() -> None:
    socket = FakeSocket([])

    with pytest.raises(ValueError, match="at least one non-blank chunk"):
        await collect(make_voice(sdk_with(socket)).speak(phrases("")))

    assert socket.flushes == 0


async def test_audio_is_awaited_after_all_text_was_sent() -> None:
    class SlowSocket(FakeSocket):
        async def __aiter__(self) -> AsyncIterator[Any]:
            while not self.flushes:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            yield ControlMessage(type="Flushed")

    voice = make_voice(sdk_with(SlowSocket([])))

    assert await collect(voice.speak(phrases("Hallo"))) == []


async def test_a_socket_that_closes_early_is_a_provider_error() -> None:
    socket = FakeSocket([b"audio"])
    speech = make_voice(sdk_with(socket)).speak(phrases("Hallo"))

    assert await anext(speech) == b"audio"
    with pytest.raises(ProviderError, match="before synthesis was confirmed"):
        await anext(speech)
    assert socket.closed


async def test_unknown_messages_are_ignored() -> None:
    socket = FakeSocket([b"audio", {"type": "New"}, ControlMessage(type="Flushed")])

    speech = make_voice(sdk_with(socket)).speak(phrases("Hallo"))
    assert await collect(speech) == [b"audio"]


async def test_aura_warnings_are_provider_errors() -> None:
    socket = FakeSocket([WarningMessage(description="Too long", code="TEXT_TOO_LONG")])

    with pytest.raises(ProviderError, match="Too long") as error:
        await collect(make_voice(sdk_with(socket)).speak(phrases("Hallo")))

    assert error.value.provider == "deepgram"
    assert error.value.error_code == "TEXT_TOO_LONG"
    assert socket.closed


async def test_socket_failures_are_provider_errors(
    deepgram_api_error: Any, websocket_exception: Any
) -> None:
    socket = FakeSocket([], send_error=websocket_exception("socket broke"))

    with pytest.raises(ProviderError, match="socket broke") as error:
        await collect(make_voice(sdk_with(socket)).speak(phrases("Hallo")))

    assert error.value.status_code is None


async def test_errors_of_the_text_source_are_not_blamed_on_deepgram(
    deepgram_api_error: Any, websocket_exception: Any
) -> None:
    failure = websocket_exception("the language model hung up")

    async def llm() -> AsyncIterator[str]:
        yield "Hallo"
        raise failure

    socket = SilentSocket([])
    with pytest.raises(websocket_exception, match="hung up") as error:
        await collect(make_voice(sdk_with(socket)).speak(llm()))

    assert error.value is failure
    assert socket.closed


async def test_errors_pass_through_without_the_optional_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "deepgram.core.api_error", None)
    socket = FakeSocket([], send_error=RuntimeError("unrelated"))

    with pytest.raises(RuntimeError, match="unrelated"):
        await collect(make_voice(sdk_with(socket)).speak(phrases("Hallo")))


async def test_http_failures_are_provider_errors(deepgram_api_error: Any) -> None:
    sdk = sdk_with()

    async def generate(**params: Any) -> AsyncIterator[bytes]:
        raise deepgram_api_error(
            status_code=400,
            headers={"dg-request-id": "header-id"},
            body={"err_code": "INVALID", "err_msg": "Bad model", "request_id": "id"},
        )
        yield b""

    sdk.v1.audio = SimpleNamespace(generate=generate)

    with pytest.raises(ProviderError, match="Bad model") as error:
        await make_voice(sdk).speak("Hallo")

    assert error.value.provider == "deepgram"
    assert error.value.error_code == "INVALID"
    assert error.value.status_code == 400
    assert error.value.request_id == "id"


async def test_rejected_handshakes_do_not_leak_the_api_key(
    deepgram_api_error: Any,
) -> None:
    class RejectingManager(FakeManager):
        async def __aenter__(self) -> FakeSocket:
            raise deepgram_api_error(
                status_code=401,
                headers={"Authorization": "Token secret"},
                body="Websocket initialized with invalid credentials.",
            )

    voice = make_voice(FakeSdk(lambda: RejectingManager(FakeSocket([]))))

    with pytest.raises(ProviderError, match="invalid credentials") as error:
        await collect(voice.speak(phrases("Hallo")))
    assert error.value.status_code == 401
    assert "secret" not in str(error.value.__cause__)

    with pytest.raises(ProviderError, match="invalid credentials"):
        await voice.warm_up()
    await voice.aclose()


async def test_leaving_the_speech_early_closes_its_socket() -> None:
    socket = FakeSocket([b"au", b"dio", ControlMessage(type="Flushed")])

    async with make_voice(sdk_with(socket)).speak(phrases("Hallo")) as speech:
        assert await anext(speech) == b"au"

    assert socket.closed


async def test_a_warm_socket_serves_every_text_of_the_voice() -> None:
    socket = EchoSocket()
    sdk = sdk_with(socket)
    voice = make_voice(sdk)

    await asyncio.gather(voice.warm_up(), voice.warm_up())
    first, second = await asyncio.gather(voice.speak("first"), voice.speak("second"))
    third = await voice.with_options().speak(phrases("third"))

    assert [first.data, second.data, third.data] == [b"first", b"second", b"third"]
    assert len(sdk.v1.connects) == 1
    assert sdk.v1.requests == []
    assert not socket.closed

    await voice.aclose()
    await voice.aclose()
    assert socket.closed
    with pytest.raises(RuntimeError, match="closed"):
        await voice.warm_up()


async def test_warm_up_does_nothing_for_audio_a_socket_cannot_carry() -> None:
    sdk = sdk_with()
    await make_voice(sdk, format=MP3).warm_up()
    assert sdk.v1.connects == []


async def test_a_closed_warm_socket_is_replaced() -> None:
    sdk, opened = sdk_with_echo_sockets()
    async with make_voice(sdk) as voice:
        await voice.warm_up()
        state = SimpleNamespace(name="OPEN")
        cast(Any, opened[0])._websocket = SimpleNamespace(state=state)
        await voice.warm_up()
        assert len(opened) == 1
        state.name = "CLOSED"
        assert (await voice.speak("Moin")).data == b"Moin"

    assert [socket.closed for socket in opened] == [True, True]


async def test_warm_sockets_serve_only_their_own_options() -> None:
    sdk, opened = sdk_with_echo_sockets()
    async with make_voice(sdk) as voice:
        await voice.warm_up()
        narrowband = voice.with_options(format=PCM_16K)

        await narrowband.speak(phrases("own socket"))
        assert not opened[0].closed
        assert opened[1].closed

        await narrowband.warm_up()
        await narrowband.speak("warm")
        await voice.speak("warm")
        assert len(opened) == 3
        await narrowband.aclose()
        assert not opened[2].closed

    assert opened[0].closed and opened[2].closed


async def test_an_abandoned_speech_discards_the_warm_socket() -> None:
    sdk, opened = sdk_with_echo_sockets()
    async with make_voice(sdk) as voice:
        await voice.warm_up()
        speech = voice.speak("First")
        assert await anext(speech) == b"First"
        await speech.aclose()
        assert opened[0].closed

        assert (await voice.speak("Second")).data == b"Second"
        assert len(opened) == 2


async def test_cancelling_a_waiting_reader_discards_the_warm_socket() -> None:
    waiting = asyncio.Event()

    async def llm() -> AsyncIterator[str]:
        yield "First"
        waiting.set()
        await asyncio.Event().wait()

    socket = SilentSocket([])
    async with make_voice(sdk_with(socket)) as voice, asyncio.timeout(5):
        await voice.warm_up()
        reader = asyncio.create_task(collect(voice.speak(llm())))
        await waiting.wait()
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        assert socket.closed


async def test_closing_during_warm_up_releases_the_late_socket() -> None:
    socket = FakeSocket([])
    manager = SlowManager(socket)
    voice = make_voice(FakeSdk(lambda: manager))
    async with asyncio.timeout(5):
        opening = asyncio.create_task(voice.warm_up())
        await manager.entered.wait()
        closing = asyncio.create_task(voice.aclose())
        manager.release.set()
        await asyncio.gather(opening, closing)

    assert socket.closed


async def test_closing_during_a_handshake_releases_the_late_socket() -> None:
    socket = EchoSocket()
    manager = SlowManager(socket)
    voice = make_voice(FakeSdk(lambda: manager))
    async with asyncio.timeout(5):
        reader = asyncio.create_task(collect(voice.speak(phrases("Moin"))))
        await manager.entered.wait()
        closing = asyncio.create_task(voice.aclose())
        await asyncio.sleep(0)
        assert not closing.done()
        manager.release.set()
        await closing
        assert socket.closed
        await reader


async def test_parallel_handshakes_do_not_wait_for_each_other() -> None:
    all_started = asyncio.Barrier(3)

    class HandshakeManager(FakeManager):
        async def __aenter__(self) -> FakeSocket:
            await all_started.wait()
            return self.socket

    sdk = FakeSdk(lambda: HandshakeManager(EchoSocket()))
    async with asyncio.timeout(5), make_voice(sdk) as voice:
        first, second, _ = await asyncio.gather(
            voice.speak(phrases("one")),
            voice.speak(phrases("two")),
            voice.with_options(format=PCM_16K).warm_up(),
        )

    assert (first.data, second.data) == (b"one", b"two")


async def test_options_derive_a_voice_that_shares_the_connection() -> None:
    sdk = sdk_with()
    hera = make_voice(sdk, "aura-2-hera-en")
    telephony = hera.with_options(format=AudioFormat(Encoding.MULAW))
    luna = telephony.with_options("aura-2-luna-en")

    assert telephony.sdk is hera.sdk
    assert hera.options.format == PCM
    assert telephony.options.voice == "aura-2-hera-en"
    assert telephony.options.format == AudioFormat(Encoding.MULAW, 8000)
    assert luna.options.voice == "aura-2-luna-en"
    assert luna.options.format == telephony.options.format


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(ValidationError, match="model"):
        make_voice(sdk_with(), model="aura-2-hera-en")


class FakeHttp:
    def __init__(self) -> None:
        self.closed = False
        self.keepalive_seconds: float | None = None

    async def aclose(self) -> None:
        self.closed = True


class FakeModules:
    def __init__(self) -> None:
        self.sdk = sdk_with()
        self.http = FakeHttp()
        self.api_keys: list[str] = []

    def create_sdk(self, *, api_key: str, httpx_client: Any) -> FakeSdk:
        assert httpx_client is self.http
        self.api_keys.append(api_key)
        return self.sdk

    def create_http(
        self, *, timeout: float, follow_redirects: bool, limits: Any
    ) -> FakeHttp:
        self.http.keepalive_seconds = limits.keepalive_expiry
        return self.http


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> FakeModules:
    modules = FakeModules()
    monkeypatch.setitem(
        sys.modules, "deepgram", SimpleNamespace(AsyncDeepgramClient=modules.create_sdk)
    )
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        SimpleNamespace(AsyncClient=modules.create_http, Limits=SimpleNamespace),
    )
    return modules


async def test_the_api_key_comes_from_the_environment_or_the_caller(
    monkeypatch: pytest.MonkeyPatch, modules: FakeModules
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "environment-key")

    async with Voice() as voice, voice.with_options(format=MP3) as derived:
        assert voice.sdk is cast(Any, modules.sdk)
        await derived.aclose()
        assert not modules.http.closed
    Voice(api_key="explicit-key")

    assert modules.http.closed
    assert modules.http.keepalive_seconds == 120
    assert modules.api_keys == ["environment-key", "explicit-key"]


async def test_an_injected_sdk_stays_open(modules: FakeModules) -> None:
    await make_voice(modules.sdk).aclose()
    assert not modules.http.closed


def test_an_api_key_and_an_sdk_exclude_each_other() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'sdk'"):
        Voice(api_key="key", sdk=cast(Any, sdk_with()))


def test_the_missing_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "deepgram", None)
    with pytest.raises(ImportError, match=r"vocalbin\[deepgram\]"):
        Voice(api_key="key")


def test_formats_resolve_to_what_deepgram_really_sends() -> None:
    wav = AudioFormat(Encoding.PCM_S16LE, container=Container.WAV)
    voice = make_voice(sdk_with(), format=wav)
    assert voice.options.format == AudioFormat(
        Encoding.PCM_S16LE, 24000, container=Container.WAV
    )
