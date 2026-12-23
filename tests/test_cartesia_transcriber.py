import asyncio
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import Encoding, LiveAudio, ProviderError, Transcript, events
from vocalbin.cartesia import Transcriber, TurnDetection


class FakeSocket:
    def __init__(self, *messages: Any, send_error: Exception | None = None) -> None:
        self.messages = messages
        self.send_error = send_error
        self.audio: list[bytes] = []
        self.commands: list[dict[str, str]] = []
        self.closed = False

    async def __aenter__(self) -> "FakeSocket":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True

    async def send_raw(self, chunk: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.audio.append(chunk)

    async def send(self, command: dict[str, str]) -> None:
        self.commands.append(command)

    async def __aiter__(self) -> AsyncIterator[Any]:
        for message in self.messages:
            await asyncio.sleep(0)
            yield message


class FakeSdk:
    def __init__(self, socket: FakeSocket) -> None:
        self.socket = socket
        self.queries: list[dict[str, Any]] = []
        self.stt = SimpleNamespace(
            auto_finalize=SimpleNamespace(websocket=self._connect)
        )
        self.closed = False

    def _connect(self, **query: Any) -> FakeSocket:
        self.queries.append(query)
        return self.socket

    async def close(self) -> None:
        self.closed = True


def make_transcriber(socket: FakeSocket, **options: Any) -> Transcriber:
    return Transcriber(sdk=cast(Any, FakeSdk(socket)), **options)


def message(type_: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=type_, request_id="id", **values)


def live(*chunks: bytes, sample_rate: int = 16000, **options: Any) -> LiveAudio:
    async def microphone() -> AsyncIterator[bytes]:
        for chunk in chunks or (b"audio",):
            yield chunk

    return LiveAudio(microphone(), sample_rate=sample_rate, **options)


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in stream]


async def test_live_audio_yields_the_shared_turn_events() -> None:
    socket = FakeSocket(
        message("connected"),
        message("turn.start"),
        message("future.event"),
        message("turn.update", transcript="Hello"),
        message("turn.eager_end", transcript="Hello there"),
        message("turn.resume"),
        message("turn.end", transcript="Hello there"),
    )

    received = await collect(make_transcriber(socket).listen(live(b"", b"1", b"2")))

    assert received == [
        events.Connected(request_id="id"),
        events.TurnStart(request_id="id"),
        events.TurnUpdate(request_id="id", transcript="Hello"),
        events.TurnEagerEnd(request_id="id", transcript="Hello there"),
        events.TurnResume(request_id="id"),
        events.TurnEnd(request_id="id", transcript="Hello there"),
    ]
    assert socket.audio == [b"1", b"2"]
    assert socket.commands == [{"type": "close"}]
    assert socket.closed


async def test_awaiting_returns_the_first_finished_turn() -> None:
    socket = FakeSocket(
        message("turn.end", transcript="light on"), message("turn.end", transcript="no")
    )
    assert (await make_transcriber(socket).listen(live())).text == "light on"
    assert await make_transcriber(FakeSocket()).listen(live()) == Transcript(
        text="", raw=""
    )


async def test_options_and_the_audio_format_become_the_query() -> None:
    sdk = FakeSdk(FakeSocket())
    transcriber = Transcriber(sdk=cast(Any, sdk), keyterms=["vocalbin", "Ink 2"])
    tuned = transcriber.with_options(
        model="ink-future",
        turn_detection=TurnDetection(
            turn_start_threshold=0.9,
            turn_eager_end_threshold=0.5,
            turn_end_threshold=0.1,
            turn_end_timeout_ms=8000,
        ),
    )

    await transcriber.with_options(keyterms=None).listen(live())
    await tuned.listen(live(sample_rate=8000, encoding=Encoding.MULAW))

    assert sdk.queries == [
        {"model": "ink-2", "encoding": "pcm_s16le", "sample_rate": 16000},
        {
            "model": "ink-future",
            "encoding": "pcm_mulaw",
            "sample_rate": 8000,
            "keyterm": ["vocalbin", "Ink 2"],
            "turn_start_threshold": 0.9,
            "turn_eager_end_threshold": 0.5,
            "turn_end_threshold": 0.1,
            "turn_end_timeout_ms": 8000,
        },
    ]
    assert tuned.sdk is transcriber.sdk
    assert transcriber.options.turn_detection is None


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"model": ""}, id="blank-model"),
        pytest.param({"keyterms": [" "]}, id="blank-keyterm"),
        pytest.param({"keyterms": ["x"] * 101}, id="too-many-keyterms"),
        pytest.param({"keyterms": ["x" * 1201]}, id="too-long-keyterms"),
        pytest.param({"language": "en"}, id="unknown-option"),
        pytest.param(
            {"turn_detection": {"turn_start_threshold": 0.49}}, id="low-start"
        ),
        pytest.param({"turn_detection": {"turn_end_timeout_ms": 639}}, id="timeout"),
        pytest.param(
            {
                "turn_detection": {
                    "turn_start_threshold": 0.5,
                    "turn_eager_end_threshold": 0.5,
                }
            },
            id="misordered-thresholds",
        ),
    ],
)
def test_options_cartesia_would_refuse_are_rejected_up_front(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        make_transcriber(FakeSocket(), **options)


def test_live_audio_must_be_in_an_encoding_cartesia_hears() -> None:
    with pytest.raises(ValueError, match="Cartesia listens live to pcm_s16le"):
        make_transcriber(FakeSocket()).listen(live(encoding=Encoding.OPUS))


async def test_events_arrive_while_audio_is_still_recorded() -> None:
    async def microphone() -> AsyncIterator[bytes]:
        yield b"audio"
        await asyncio.Event().wait()

    socket = FakeSocket(message("connected"), message("turn.start"))
    async with asyncio.timeout(5):
        audio = LiveAudio(microphone(), sample_rate=16000)
        async with make_transcriber(socket).listen(audio) as turns:
            assert isinstance(await anext(turns), events.Connected)

    assert socket.closed


@pytest.mark.parametrize(
    ("doc_url", "text"),
    [
        ("https://docs.cartesia.ai", r"Invalid model \(see https://docs.cartesia.ai\)"),
        (None, "Invalid model$"),
    ],
)
async def test_failures_are_provider_errors(doc_url: str | None, text: str) -> None:
    socket = FakeSocket(
        message(
            "error",
            message="Invalid model",
            error_code="model_not_found",
            status_code=400,
            doc_url=doc_url,
        )
    )

    with pytest.raises(ProviderError, match=text) as error:
        await make_transcriber(socket).listen(live())

    assert error.value.provider == "cartesia"
    assert error.value.error_code == "model_not_found"
    assert error.value.status_code == 400
    assert error.value.request_id == "id"
    assert socket.closed


async def test_sdk_failures_are_provider_errors(cartesia_error: Any) -> None:
    failure = cartesia_error("lost")
    socket = FakeSocket(send_error=failure)

    with pytest.raises(ProviderError, match="lost") as error:
        await make_transcriber(socket).listen(live())

    assert error.value.__cause__ is failure
    assert socket.closed


async def test_live_audio_without_sound_is_rejected() -> None:
    socket = FakeSocket()

    with pytest.raises(ValueError, match="at least one chunk"):
        await make_transcriber(socket).listen(live(b""))

    assert socket.commands == []
    assert socket.closed


async def test_a_transcriber_closes_the_sdk_it_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk(FakeSocket())
    module = SimpleNamespace(
        AsyncCartesia=lambda *, api_key, http_client: sdk,
        DefaultAsyncHttpxClient=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "cartesia", module)

    async with Transcriber(api_key="key") as transcriber:
        await transcriber.with_options(keyterms=["vocalbin"]).aclose()
        assert not sdk.closed

    assert sdk.closed
