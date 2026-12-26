import asyncio
import base64
import json
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from openai import AsyncOpenAI
from websockets.asyncio.server import ServerConnection, serve

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    LiveAudio,
    ProviderError,
    events,
    openai,
    ports,
)
from vocalbin.openai import SemanticVad, ServerVad, Transcriber

COMMIT = "input_audio_buffer.commit"
CLEAR = "input_audio_buffer.clear"
SAMPLES = b"\x00\x01" * 240


class Server:
    def __init__(self, connection: ServerConnection) -> None:
        self._connection = connection
        self.received: list[dict[str, Any]] = []

    async def send(self, kind: str, **fields: Any) -> None:
        await self._connection.send(json.dumps({"type": kind, **fields}))

    async def wait_for(self, kind: str) -> dict[str, Any]:
        while True:
            message = json.loads(await self._connection.recv())
            self.received.append(message)
            if message["type"] == kind:
                return message

    async def speech_started(self, item: str) -> None:
        await self.send(
            "input_audio_buffer.speech_started", item_id=item, audio_start_ms=0
        )

    async def committed(self, item: str) -> None:
        await self.send("input_audio_buffer.committed", item_id=item)

    async def delta(self, item: str, text: str) -> None:
        kind = "conversation.item.input_audio_transcription.delta"
        await self.send(kind, item_id=item, delta=text)

    async def completed(self, item: str, text: str, **fields: Any) -> None:
        kind = "conversation.item.input_audio_transcription.completed"
        await self.send(kind, item_id=item, transcript=text, **fields)

    async def turn(self, item: str, text: str) -> None:
        await self.speech_started(item)
        await self.committed(item)
        await self.completed(item, text)

    async def wait_closed(self) -> None:
        await self._connection.wait_closed()


@asynccontextmanager
async def realtime(
    script: Callable[[Server], Awaitable[None]], **options: Any
) -> AsyncGenerator[tuple[Transcriber, list[str]]]:
    failures: list[BaseException] = []
    requests: list[str] = []

    async def handle(connection: ServerConnection) -> None:
        assert connection.request is not None
        requests.append(connection.request.path)
        assert connection.request.headers["Authorization"] == "Bearer test"
        try:
            await script(Server(connection))
        except AssertionError as exc:
            failures.append(exc)

    async with asyncio.timeout(10), serve(handle, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        sdk = AsyncOpenAI(api_key="test", base_url=f"http://127.0.0.1:{port}/v1")
        async with sdk:
            yield Transcriber(sdk=sdk, **options), requests
    assert failures == []


async def chunks(*values: bytes) -> AsyncIterator[bytes]:
    for value in values:
        yield value


def finite_audio(*values: bytes) -> LiveAudio:
    return LiveAudio(chunks(*(values or (SAMPLES,))), sample_rate=24_000)


async def take(
    stream: AsyncIterator[events.Event], count: int
) -> AsyncIterator[events.Event]:
    for _ in range(count):
        yield await anext(stream)


async def open_microphone(closed: asyncio.Event) -> AsyncGenerator[bytes]:
    try:
        while True:
            yield SAMPLES
            await asyncio.sleep(0.01)
    finally:
        closed.set()


async def test_iterating_live_audio_follows_every_turn() -> None:
    async def script(server: Server) -> None:
        await server.wait_for("input_audio_buffer.append")
        await server.speech_started("first")
        await server.committed("first")
        await server.delta("first", "light ")
        await server.delta("first", "on")
        await server.completed("first", " Light on. ")
        await server.turn("second", "Light off.")
        await server.wait_closed()

    closed = asyncio.Event()
    async with realtime(script) as (transcriber, requests):
        assert isinstance(transcriber, ports.Transcriber)
        received: list[events.Event] = []
        call = LiveAudio(open_microphone(closed), sample_rate=24_000)
        async with transcriber.listen(call) as turns:
            async for event in turns:
                received.append(event)
                if len(received) == 7:
                    break
        assert closed.is_set()

    assert requests == ["/v1/realtime?intent=transcription"]
    assert received == [
        events.Connected(),
        events.TurnStart(),
        events.TurnUpdate(transcript="light "),
        events.TurnUpdate(transcript="light on"),
        openai.events.TurnEnd(transcript="Light on."),
        events.TurnStart(),
        openai.events.TurnEnd(transcript="Light off."),
    ]


async def test_awaiting_live_audio_returns_the_first_turn() -> None:
    async def script(server: Server) -> None:
        await server.wait_for("input_audio_buffer.append")
        await server.speech_started("first")
        await server.committed("first")
        await server.completed(
            "first",
            "Light on.",
            logprobs=[{"token": "Light", "logprob": -0.1, "bytes": [76]}],
            usage={"seconds": 1},
        )
        await server.wait_closed()

    closed = asyncio.Event()
    async with realtime(script) as (transcriber, _):
        call = LiveAudio(open_microphone(closed), sample_rate=24_000)
        command = await transcriber.listen(call)
    assert command.text == "Light on."
    assert isinstance(command.raw, dict)
    assert command.raw["usage"] == {"seconds": 1}
    assert closed.is_set()
    turn = openai.events.TurnEnd.model_validate(command.raw)
    assert turn.logprobs == (
        openai.events.Logprob(token="Light", logprob=-0.1, bytes=(76,)),
    )


async def test_a_turn_keeps_the_usage_openai_reports_and_skips_new_messages() -> None:
    usage = {
        "type": "tokens",
        "total_tokens": 26,
        "input_tokens": 17,
        "input_token_details": {"text_tokens": 0, "audio_tokens": 17},
        "output_tokens": 9,
        "tokens_of_a_later_api_version": 1,
    }

    async def script(server: Server) -> None:
        await server.wait_for("input_audio_buffer.append")
        await server.send("session.message_of_a_later_api_version", item_id="first")
        await server.speech_started("first")
        await server.committed("first")
        await server.completed(
            "first",
            "Light on.",
            event_id="event",
            content_index=0,
            logprobs=None,
            usage=usage,
        )
        await server.wait_closed()

    call = LiveAudio(open_microphone(asyncio.Event()), sample_rate=24_000)
    async with (
        realtime(script) as (transcriber, _),
        transcriber.listen(call) as turns,
    ):
        received = [event async for event in take(turns, 3)]

    assert received == [
        events.Connected(),
        events.TurnStart(),
        openai.events.TurnEnd(transcript="Light on.", usage=usage),
    ]


async def test_finished_audio_is_transcribed_to_the_end() -> None:
    async def script(server: Server) -> None:
        await server.speech_started("detected")
        commit = await server.wait_for(COMMIT)
        assert commit["event_id"] == "vocalbin-final-commit"
        await server.committed("manual")
        await server.wait_for(CLEAR)
        await server.send("input_audio_buffer.cleared")
        await server.delta("manual", "bye")
        await server.completed("manual", "Bye.")
        await server.wait_closed()

    async with (
        realtime(script) as (transcriber, _),
        transcriber.listen(finite_audio(b"", SAMPLES)) as turns,
    ):
        received = [event async for event in turns]
    assert received[1:] == [
        events.TurnStart(),
        events.TurnUpdate(transcript="bye"),
        openai.events.TurnEnd(transcript="Bye."),
    ]


async def test_silence_after_the_last_turn_is_not_a_turn() -> None:
    async def script(server: Server) -> None:
        await server.wait_for(CLEAR)
        await server.committed("silence")
        await server.delta("silence", "um")
        await server.completed("silence", "um")
        await server.send("input_audio_buffer.cleared")
        await server.wait_closed()

    async with realtime(script) as (transcriber, _):
        assert (await transcriber.listen(finite_audio())).text == ""


async def test_only_the_redundant_final_commit_is_ignored() -> None:
    async def script(server: Server) -> None:
        await server.wait_for(CLEAR)
        error = {"code": "input_audio_buffer_commit_empty", "message": "buffer empty"}
        await server.send("error", error={**error, "event_id": "vocalbin-final-commit"})
        await server.send("error", error={**error, "event_id": "other"})
        await server.wait_closed()

    async with realtime(script) as (transcriber, _):
        with pytest.raises(ProviderError, match="buffer empty") as raised:
            await transcriber.listen(finite_audio())
    assert raised.value.error_code == "input_audio_buffer_commit_empty"


async def test_turns_can_be_ended_by_hand() -> None:
    async def script(server: Server) -> None:
        await server.wait_for("input_audio_buffer.append")
        assert "event_id" not in await server.wait_for(COMMIT)
        await server.committed("manual")
        await server.completed("manual", "Push to talk.")
        await server.wait_closed()

    async def one_phrase(spoken: asyncio.Event) -> AsyncIterator[bytes]:
        yield SAMPLES
        spoken.set()
        await asyncio.Event().wait()

    spoken = asyncio.Event()
    options = {"model": "gpt-realtime-whisper"}
    async with realtime(script, **options) as (transcriber, _):
        turns = transcriber.listen(LiveAudio(one_phrase(spoken), sample_rate=24_000))
        with pytest.raises(RuntimeError, match="while listening"):
            await turns.end_turn()
        async with turns:
            assert await anext(turns) == events.Connected()
            await asyncio.wait_for(spoken.wait(), 5)
            await turns.end_turn()
            await turns.end_turn()
            assert await anext(turns) == openai.events.TurnEnd(
                transcript="Push to talk."
            )
        with pytest.raises(RuntimeError, match="while listening"):
            await turns.end_turn()


async def test_a_session_closed_by_openai_ends_the_transcription() -> None:
    async def script(server: Server) -> None:
        await server.wait_for("input_audio_buffer.append")

    closed = asyncio.Event()
    async with realtime(script) as (transcriber, _):
        call = LiveAudio(open_microphone(closed), sample_rate=24_000)
        assert (await transcriber.listen(call)).text == ""


async def test_empty_live_audio_is_rejected() -> None:
    async def script(server: Server) -> None:
        await server.wait_closed()

    async with realtime(script) as (transcriber, _):
        with pytest.raises(ValueError, match="at least one chunk"):
            await transcriber.listen(finite_audio(b""))


async def configured(**options: Any) -> dict[str, Any]:
    update: asyncio.Future[dict[str, Any]] = asyncio.Future()

    async def script(server: Server) -> None:
        update.set_result(await server.wait_for("session.update"))

    async with (
        realtime(script, **options) as (transcriber, _),
        transcriber.listen(finite_audio()) as turns,
    ):
        assert await anext(turns) == events.Connected()
        message = await asyncio.wait_for(update, 5)
    session: dict[str, Any] = message["session"]
    return session


async def test_the_default_session_detects_turns() -> None:
    assert await configured() == {
        "type": "transcription",
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24_000},
                "transcription": {"model": "gpt-transcribe"},
                "turn_detection": {"type": "semantic_vad", "eagerness": "medium"},
                "noise_reduction": {"type": "far_field"},
            }
        },
    }


async def test_live_options_are_sent_to_openai() -> None:
    session = await configured(
        language=["de", "en"],
        prompt="Smart home",
        keyterms=["Sonos"],
        turn_detection=ServerVad(threshold=0.4),
        noise_reduction=None,
        include_logprobs=True,
    )
    assert session["include"] == ["item.input_audio_transcription.logprobs"]
    assert session["audio"]["input"] == {
        "format": {"type": "audio/pcm", "rate": 24_000},
        "transcription": {
            "model": "gpt-transcribe",
            "languages": ["de", "en"],
            "prompt": "Smart home",
            "keywords": ["Sonos"],
        },
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.4,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 500,
        },
        "noise_reduction": None,
    }


@pytest.mark.parametrize(
    ("options", "settings"),
    [
        pytest.param(
            {"model": "gpt-live-transcribe", "language": "de", "delay": "low"},
            {"model": "gpt-live-transcribe", "languages": ["de"], "delay": "low"},
            id="hinted-language",
        ),
        pytest.param(
            {"model": "gpt-4o-transcribe", "language": "de", "turn_detection": None},
            {"model": "gpt-4o-transcribe", "language": "de"},
            id="fixed-language",
        ),
    ],
)
async def test_the_language_uses_the_field_of_the_model(
    options: dict[str, Any], settings: dict[str, Any]
) -> None:
    session = await configured(**options)
    assert session["audio"]["input"]["transcription"] == settings
    assert session["audio"]["input"]["turn_detection"] is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param(
            {"model": "gpt-realtime-whisper", "turn_detection": SemanticVad()},
            "turn_detection",
            id="turn-detection",
        ),
        pytest.param({"delay": "low"}, "delay", id="delay"),
        pytest.param(
            {"turn_detection": None, "language": "deutsch"}, "ISO-639-1", id="language"
        ),
        pytest.param(
            {"model": "whisper-1", "keyterms": ["Sonos"]}, "keyterms", id="keyterms"
        ),
        pytest.param(
            {"model": "gpt-realtime-whisper", "prompt": "Names"}, "prompt", id="prompt"
        ),
    ],
)
def test_live_models_reject_unsupported_options(
    options: dict[str, Any], message: str
) -> None:
    transcriber = Transcriber(api_key="test")
    with pytest.raises(ValueError, match=message):
        transcriber.with_options(**options).listen(finite_audio())


def test_options_must_fit_the_audio() -> None:
    call = finite_audio()
    recording = Audio(b"mp3", AudioFormat(Encoding.MP3))
    with pytest.raises(ValueError, match=r"temperature with live audio"):
        Transcriber(api_key="test", temperature=0).listen(call)
    with pytest.raises(ValueError, match=r"turn_detection with a recording"):
        Transcriber(api_key="test", turn_detection=None).listen(recording)


def test_options_that_fit_no_audio_fail_at_once() -> None:
    with pytest.raises(ValueError, match="turn_detection with a recording"):
        Transcriber(api_key="test", temperature=0, turn_detection=None)
    with pytest.raises(ValueError, match="gpt-transcribe does not support delay"):
        Transcriber(api_key="test", delay="low")
    with pytest.raises(ValueError, match="pcm_s16le"):
        Transcriber(api_key="test").listen(
            LiveAudio(chunks(b"x"), sample_rate=8_000, encoding=Encoding.MULAW)
        )


def tone(rate: int, *, frequency: int) -> bytes:
    time = np.arange(rate // 5) / rate
    signal = 10_000 * np.sin(2 * np.pi * frequency * time)
    return bytes(signal.astype("<i2").tobytes())


async def audio_reaching_openai(pcm: bytes, *, rate: int) -> bytes:
    sent = bytearray()

    async def script(server: Server) -> None:
        await server.wait_for(CLEAR)
        for message in server.received:
            sent.extend(base64.b64decode(message.get("audio", "")))
        await server.send("input_audio_buffer.cleared")
        await server.wait_closed()

    pieces = [pcm[start : start + 754] for start in range(0, len(pcm), 754)]
    async with realtime(script) as (transcriber, _):
        await transcriber.listen(LiveAudio(chunks(*pieces), sample_rate=rate))
    return bytes(sent)


async def test_live_audio_at_24_khz_is_sent_unchanged() -> None:
    pcm = tone(24_000, frequency=1000)
    assert await audio_reaching_openai(pcm, rate=24_000) == pcm


@pytest.mark.parametrize("rate", [16_000, 48_000])
async def test_live_audio_is_resampled_to_24_khz(rate: int) -> None:
    pcm = tone(rate, frequency=1000)
    samples = np.frombuffer(await audio_reaching_openai(pcm, rate=rate), dtype="<i2")
    assert len(samples) == 4800
    assert np.argmax(abs(np.fft.rfft(samples))) == 1000 // 5


@pytest.mark.parametrize(
    ("module", "rate"),
    [
        pytest.param("websockets.asyncio.client", 24_000, id="websockets"),
        pytest.param("soxr", 16_000, id="resampling"),
    ],
)
async def test_live_audio_explains_the_missing_extra(
    monkeypatch: pytest.MonkeyPatch, module: str, rate: int
) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    transcriber = Transcriber(api_key="test")
    with pytest.raises(ImportError, match=r"vocalbin\[realtime\]"):
        await transcriber.listen(LiveAudio(chunks(SAMPLES), sample_rate=rate))


def recording_server(requests: list[httpx2.Request]) -> AsyncOpenAI:
    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if b"verbose" in request.content:
            return httpx2.Response(429, json={"error": {"message": "quota exceeded"}})
        if b'name="response_format"\r\n\r\ntext' in request.content:
            return httpx2.Response(200, text="plain")
        return httpx2.Response(200, json={"text": "hello"})

    transport = httpx2.MockTransport(respond)
    return AsyncOpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )


@pytest.mark.parametrize(
    ("audio_format", "name"),
    [
        pytest.param(AudioFormat(Encoding.MP3), b"recording.mp3", id="mp3"),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, 24_000), b"recording.wav", id="pcm"
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, 24_000, container=Container.WAV),
            b"recording.wav",
            id="wav",
        ),
    ],
)
async def test_recordings_are_uploaded_under_a_matching_name(
    audio_format: AudioFormat, name: bytes
) -> None:
    requests: list[httpx2.Request] = []
    transcriber = Transcriber(sdk=recording_server(requests), language="de")
    transcript = await transcriber.listen(Audio(SAMPLES, audio_format))
    assert transcript.text == "hello"
    assert isinstance(transcript.raw, dict)
    assert transcript.raw["text"] == "hello"
    body = requests[0].content
    assert b'filename="' + name + b'"' in body
    assert SAMPLES in body
    assert (b"RIFF" in body) is (audio_format == AudioFormat("pcm_s16le", 24_000))


async def test_hints_reach_openai_from_memory_and_from_a_file(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []
    transcriber = Transcriber(
        sdk=recording_server(requests), language=["de", "en"], keyterms=["Sonos"]
    )
    audio = Audio(SAMPLES, AudioFormat(Encoding.PCM_S16LE, 24_000))
    audio.save(tmp_path / "call.wav")

    await transcriber.listen(audio)
    await transcriber.listen(tmp_path / "call.wav")

    assert len(requests) == 2
    for request in requests:
        assert b'name="languages[]"\r\n\r\nde\r\n' in request.content
        assert b'name="languages[]"\r\n\r\nen\r\n' in request.content
        assert b'name="keywords[]"\r\n\r\nSonos\r\n' in request.content


async def test_plain_text_formats_keep_the_string() -> None:
    transcriber = Transcriber(sdk=recording_server([]), response_format="text")
    transcript = await transcriber.listen(Audio(b"x", AudioFormat(Encoding.MP3)))
    assert transcript.text == transcript.raw == "plain"


async def test_failures_of_recordings_are_provider_errors() -> None:
    transcriber = Transcriber(
        sdk=recording_server([]), model="whisper-1", response_format="verbose_json"
    )
    with pytest.raises(ProviderError, match="quota exceeded") as raised:
        await transcriber.listen(Audio(b"x", AudioFormat(Encoding.MP3)))
    assert raised.value.status_code == 429


def test_an_empty_recording_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        Transcriber(api_key="test").listen(Audio(b"", AudioFormat(Encoding.MP3)))


async def test_derived_transcribers_share_the_connection_and_copy_options() -> None:
    extra_body: Any = {"tags": ["a"]}
    transcriber = Transcriber(api_key="test", language="de", extra_body=extra_body)
    extra_body["tags"].append("b")
    transcriber.options["language"] = "fr"
    async with transcriber.with_options(prompt="Names") as derived:
        assert derived.sdk is transcriber.sdk
        assert derived.options == {
            "language": "de",
            "extra_body": {"tags": ["a"]},
            "prompt": "Names",
        }
    assert not transcriber.sdk.is_closed()
    await transcriber.aclose()
    assert transcriber.sdk.is_closed()
