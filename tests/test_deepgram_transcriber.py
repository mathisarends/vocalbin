import asyncio
import io
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    LiveAudio,
    ProviderError,
    deepgram,
    events,
)
from vocalbin.deepgram import Transcriber, Transcript, TurnDetection

MP3 = Audio(b"audio", AudioFormat(Encoding.MP3))


class FakeSocket:
    def __init__(
        self, messages: list[Any], send_error: Exception | None = None
    ) -> None:
        self.messages = messages
        self.send_error = send_error
        self.audio: list[bytes] = []
        self.is_finished = False
        self.closed = False

    async def __aenter__(self) -> "FakeSocket":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True

    async def send_media(self, chunk: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.audio.append(chunk)

    async def send_close_stream(self) -> None:
        self.is_finished = True

    async def __aiter__(self) -> AsyncIterator[Any]:
        for message in self.messages:
            await asyncio.sleep(0)
            yield message


class FakeSdk:
    def __init__(self, *, socket: FakeSocket | None = None, result: Any = None) -> None:
        self.socket = socket or FakeSocket([])
        self.result = result
        self.queries: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.media = SimpleNamespace(transcribe_file=self._transcribe)
        self.listen = SimpleNamespace(
            v1=SimpleNamespace(media=self.media),
            v2=SimpleNamespace(connect=self._connect),
        )

    def _connect(self, **query: Any) -> FakeSocket:
        self.queries.append(query)
        return self.socket

    async def _transcribe(self, *, request: Any, **params: Any) -> Any:
        if not isinstance(request, bytes):
            request = b"".join([chunk async for chunk in request])
        self.requests.append({"request": request, **params})
        return self.result


def make_transcriber(sdk: FakeSdk, **options: Any) -> Transcriber:
    return Transcriber(sdk=cast(Any, sdk), **options)


def listening_to(*messages: Any, **options: Any) -> tuple[Transcriber, FakeSocket]:
    socket = FakeSocket(list(messages))
    return make_transcriber(FakeSdk(socket=socket), **options), socket


def response(text: str | None = "hello world", *, channels: Any = None) -> Any:
    alternative = SimpleNamespace(transcript=text, confidence=0.98)
    channel = SimpleNamespace(alternatives=[alternative], detected_language="en")
    return SimpleNamespace(
        results=SimpleNamespace(channels=[channel] if channels is None else channels),
        metadata=SimpleNamespace(request_id="request-id"),
        model_dump=lambda mode: {"results": {"channels": "..."}},
    )


def turn(event: str, text: str = "", **details: Any) -> dict[str, Any]:
    return {
        "type": "TurnInfo",
        "request_id": "id",
        "event": event,
        "turn_index": 0,
        "transcript": text,
        "words": [],
        "end_of_turn_confidence": 0.5,
        **details,
    }


def live(*chunks: bytes, sample_rate: int = 16000, **options: Any) -> LiveAudio:
    async def microphone() -> AsyncIterator[bytes]:
        for chunk in chunks or (b"audio",):
            yield chunk

    return LiveAudio(microphone(), sample_rate=sample_rate, **options)


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in stream]


async def test_a_recording_is_transcribed_with_deepgram_details() -> None:
    sdk = FakeSdk(result=response())

    transcript = await make_transcriber(sdk).listen(MP3)

    assert transcript == Transcript(
        text="hello world",
        raw={"results": {"channels": "..."}},
        request_id="request-id",
        confidence=0.98,
        detected_language="en",
    )
    assert sdk.requests == [{"request": b"audio", "model": "nova-3"}]


async def test_recording_options_are_sent_under_deepgrams_names() -> None:
    sdk = FakeSdk(result=response())
    transcriber = make_transcriber(
        sdk,
        model="nova-3-medical",
        language=["de"],
        keyterms=["vocalbin"],
        smart_format=True,
        diarize=False,
    )

    await transcriber.listen(MP3)

    assert sdk.requests[0] == {
        "request": b"audio",
        "model": "nova-3-medical",
        "language": "de",
        "keyterm": ["vocalbin"],
        "smart_format": True,
        "diarize": False,
    }


async def test_headerless_phone_audio_is_described_to_deepgram() -> None:
    sdk = FakeSdk(result=response())
    transcriber = make_transcriber(sdk)

    await transcriber.listen(Audio(b"call", AudioFormat(Encoding.MULAW, 8000)))

    assert sdk.requests[0]["encoding"] == "mulaw"
    assert sdk.requests[0]["sample_rate"] == 8000
    with pytest.raises(ValueError, match="needs a sample_rate"):
        transcriber.listen(Audio(b"call", AudioFormat(Encoding.ALAW)))


async def test_headerless_pcm_is_uploaded_as_wav() -> None:
    sdk = FakeSdk(result=response())
    pcm = Audio(b"\x00\x01", AudioFormat(Encoding.PCM_S16LE, 24000))

    await make_transcriber(sdk).listen(pcm)

    assert sdk.requests == [{"request": pcm.to_wav().data, "model": "nova-3"}]


async def test_audio_in_a_container_is_uploaded_unchanged() -> None:
    sdk = FakeSdk(result=response())
    format = AudioFormat(Encoding.MULAW, 8000, container=Container.WAV)

    await make_transcriber(sdk).listen(Audio(b"RIFF", format))

    assert sdk.requests == [{"request": b"RIFF", "model": "nova-3"}]


async def test_empty_and_missing_recordings_are_rejected(tmp_path: Path) -> None:
    transcriber = make_transcriber(FakeSdk(result=response()))

    with pytest.raises(ValueError, match="audio must not be empty"):
        transcriber.listen(Audio(b"", MP3.format))
    with pytest.raises(ValueError, match="does not exist"):
        await transcriber.listen(tmp_path / "missing.wav")


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            response(
                channels=[SimpleNamespace(alternatives=[], detected_language=None)]
            ),
            id="no-alternatives",
        ),
        pytest.param(response(channels=[]), id="no-channels"),
        pytest.param(response(None), id="no-transcript"),
    ],
)
async def test_a_recording_without_speech_has_an_empty_text(result: Any) -> None:
    assert (await make_transcriber(FakeSdk(result=result)).listen(MP3)).text == ""


async def test_callback_responses_are_rejected() -> None:
    accepted = SimpleNamespace(model_dump=lambda mode: {"request_id": "id"})

    with pytest.raises(ValueError, match="asynchronous callback response"):
        await make_transcriber(FakeSdk(result=accepted)).listen(MP3)


async def test_recording_failures_are_provider_errors(deepgram_api_error: Any) -> None:
    async def fail(**params: Any) -> Any:
        raise deepgram_api_error(
            status_code=402,
            body={"err_code": "ASR_PAYMENT_REQUIRED", "err_msg": "Out of credits"},
        )

    sdk = FakeSdk()
    sdk.media.transcribe_file = fail

    with pytest.raises(ProviderError, match="Out of credits") as error:
        await make_transcriber(sdk).listen(MP3)

    assert error.value.status_code == 402
    assert error.value.error_code == "ASR_PAYMENT_REQUIRED"


async def test_errors_without_a_body_keep_the_request_id(
    deepgram_api_error: Any,
) -> None:
    async def fail(**params: Any) -> Any:
        raise deepgram_api_error(
            status_code=502, headers={"DG-Request-Id": "header-id"}
        )

    sdk = FakeSdk()
    sdk.media.transcribe_file = fail

    with pytest.raises(ProviderError, match="status 502") as error:
        await make_transcriber(sdk).listen(MP3)

    assert error.value.request_id == "header-id"
    assert error.value.error_code is None


async def test_files_are_read_in_chunks_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "audio.wav"
    path.touch()
    event_loop_thread = threading.get_ident()
    read_sizes: list[int] = []
    data = b"a" * (64 * 1024 * 3 + 17)

    class TrackingFile(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            assert threading.get_ident() != event_loop_thread
            read_sizes.append(size or 0)
            return super().read(size)

    file = TrackingFile(data)
    monkeypatch.setattr(Path, "open", lambda self, mode: file)
    sdk = FakeSdk(result=response())

    await make_transcriber(sdk).listen(path)

    assert sdk.requests[0]["request"] == data
    assert read_sizes == [64 * 1024] * 5
    assert file.closed


@pytest.mark.parametrize("cancel", [False, True])
async def test_files_are_closed_when_the_upload_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel: bool
) -> None:
    path = tmp_path / "audio.wav"
    path.touch()
    file = io.BytesIO(b"audio")
    monkeypatch.setattr(Path, "open", lambda self, mode: file)
    started = asyncio.Event()

    async def interrupted(*, request: Any, **params: Any) -> Any:
        assert await anext(aiter(request)) == b"audio"
        started.set()
        if cancel:
            await asyncio.Event().wait()
        raise RuntimeError("upload failed")

    sdk = FakeSdk()
    sdk.media.transcribe_file = interrupted

    async def transcribe() -> Transcript:
        return await make_transcriber(sdk).listen(path)

    async with asyncio.timeout(5):
        task = asyncio.create_task(transcribe())
        await started.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
    assert file.closed


class SlowFileOpen:
    def __init__(self) -> None:
        self.file = io.BytesIO(b"audio")
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, path: Path, mode: str) -> io.BytesIO:
        self.entered.set()
        assert self.release.wait(5)
        return self.file


@pytest.fixture
def slow_open() -> Iterator[SlowFileOpen]:
    opening = SlowFileOpen()
    yield opening
    opening.release.set()


async def test_a_file_opened_after_cancellation_is_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slow_open: SlowFileOpen
) -> None:
    path = tmp_path / "audio.wav"
    path.touch()
    monkeypatch.setattr(Path, "open", lambda path, mode: slow_open(path, mode))

    async def transcribe() -> Transcript:
        return await make_transcriber(FakeSdk(result=response())).listen(path)

    async with asyncio.timeout(5):
        task = asyncio.create_task(transcribe())
        assert await asyncio.to_thread(slow_open.entered.wait, 5)
        task.cancel()
        slow_open.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert slow_open.file.closed


async def test_the_sdk_retries_with_the_whole_file(tmp_path: Path) -> None:
    deepgram_sdk = pytest.importorskip("deepgram")
    httpx = pytest.importorskip("httpx")

    data = b"audio" * 30000
    path = tmp_path / "audio.wav"
    path.write_bytes(data)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503, headers={"retry-after-ms": "10"})
        metadata = {
            "request_id": "id",
            "sha256": "sha",
            "created": "2026-01-01T00:00:00Z",
            "duration": 1.0,
            "channels": 0,
            "models": [],
            "model_info": {},
        }
        return httpx.Response(
            200, json={"metadata": metadata, "results": {"channels": []}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        sdk = deepgram_sdk.AsyncDeepgramClient(api_key="test", httpx_client=http)
        transcript = await Transcriber(sdk=sdk).listen(path)

    assert [request.content for request in requests] == [data, data]
    assert {request.headers["transfer-encoding"] for request in requests} == {"chunked"}
    assert transcript.request_id == "id"


async def test_live_audio_yields_turn_events_with_deepgram_details() -> None:
    transcriber, socket = listening_to(
        {"type": "Connected", "request_id": "id"},
        turn("StartOfTurn", "Hi"),
        turn("Update", "Hi there"),
        turn("EagerEndOfTurn"),
        turn("TurnResumed"),
        turn(
            "EndOfTurn",
            "Moin",
            turn_index=2,
            words=[{"word": "Moin", "confidence": 0.9, "start": 0.2, "end": 0.5}],
            languages=["de"],
            languages_hinted=["de", "en"],
        ),
    )

    received = await collect(transcriber.listen(live(b"", b"one", b"two")))

    assert [type(event) for event in received] == [
        events.Connected,
        deepgram.events.TurnStart,
        deepgram.events.TurnUpdate,
        deepgram.events.TurnEagerEnd,
        deepgram.events.TurnResume,
        deepgram.events.TurnEnd,
    ]
    final = received[-1]
    assert isinstance(final, events.TurnEnd)
    assert (final.type, final.request_id, final.transcript, final.turn_index) == (
        "turn.end",
        "id",
        "Moin",
        2,
    )
    assert final.words == (
        deepgram.events.Word(word="Moin", confidence=0.9, start=0.2, end=0.5),
    )
    assert (final.languages, final.languages_hinted) == (("de",), ("de", "en"))
    assert socket.audio == [b"one", b"two"]
    assert socket.is_finished and socket.closed


async def test_awaiting_live_audio_returns_the_first_finished_turn() -> None:
    transcriber, socket = listening_to(
        turn("Update", "li"), turn("EndOfTurn", "light on"), turn("EndOfTurn", "more")
    )

    assert (await transcriber.listen(live())).text == "light on"
    assert socket.closed


async def test_audio_that_ends_mid_turn_keeps_its_last_transcript() -> None:
    transcriber, _ = listening_to(
        turn("StartOfTurn", "Lights"), turn("Update", "Lights on", turn_index=3)
    )

    *_, final = await collect(transcriber.listen(live()))

    assert isinstance(final, deepgram.events.TurnEnd)
    assert (final.transcript, final.turn_index) == ("Lights on", 3)


async def test_audio_that_ends_in_silence_adds_no_turn() -> None:
    transcriber, _ = listening_to(turn("EndOfTurn", "Hi"), turn("Update"))

    received = await collect(transcriber.listen(live()))

    assert [type(event) for event in received] == [
        deepgram.events.TurnEnd,
        deepgram.events.TurnUpdate,
    ]


@pytest.mark.parametrize(
    ("options", "audio", "query"),
    [
        pytest.param(
            {},
            live(),
            {
                "model": "flux-general-en",
                "encoding": "linear16",
                "sample_rate": "16000",
            },
            id="defaults",
        ),
        pytest.param(
            {"language": "en-US"},
            live(sample_rate=8000, encoding=Encoding.MULAW),
            {"model": "flux-general-en", "encoding": "mulaw", "sample_rate": "8000"},
            id="english",
        ),
        pytest.param(
            {"language": "de"},
            live(encoding=Encoding.ALAW),
            {
                "model": "flux-general-multi",
                "encoding": "alaw",
                "sample_rate": "16000",
                "language_hint": ["de"],
            },
            id="german",
        ),
        pytest.param(
            {"language": ["de", "en"], "model": "flux-general-multi"},
            live(sample_rate=48000),
            {
                "model": "flux-general-multi",
                "encoding": "linear16",
                "sample_rate": "48000",
                "language_hint": ["de", "en"],
            },
            id="several-languages",
        ),
        pytest.param(
            {
                "keyterms": ["vocalbin"],
                "turn_detection": TurnDetection(
                    eot_threshold=0.8, eager_eot_threshold=0.6, eot_timeout_ms=7000
                ),
            },
            live(),
            {
                "model": "flux-general-en",
                "encoding": "linear16",
                "sample_rate": "16000",
                "keyterm": ["vocalbin"],
                "eot_threshold": "0.8",
                "eager_eot_threshold": "0.6",
                "eot_timeout_ms": "7000",
            },
            id="turn-detection",
        ),
    ],
)
async def test_live_options_become_a_query_of_strings(
    options: dict[str, Any], audio: LiveAudio, query: dict[str, Any]
) -> None:
    sdk = FakeSdk()
    await collect(make_transcriber(sdk, **options).listen(audio))
    assert sdk.queries == [query]


def test_live_audio_must_be_in_an_encoding_deepgram_hears() -> None:
    transcriber = make_transcriber(FakeSdk())
    with pytest.raises(ValueError, match="pcm_s16le, mulaw, alaw"):
        transcriber.listen(live(encoding=Encoding.PCM_F32LE))


async def test_live_failures_are_provider_errors() -> None:
    failure = {"type": "Error", "code": "INVALID", "description": "Unknown model"}
    transcriber, socket = listening_to(failure)

    with pytest.raises(ProviderError, match="Unknown model") as error:
        await collect(transcriber.listen(live()))

    assert error.value.provider == "deepgram"
    assert error.value.error_code == "INVALID"
    assert socket.closed


@pytest.mark.parametrize(
    "message",
    [
        pytest.param({"type": "Metadata"}, id="unknown-type"),
        pytest.param(turn("Shrug"), id="unknown-turn-event"),
        pytest.param(SimpleNamespace(model_dump=lambda: {}), id="no-type"),
        pytest.param(b"binary", id="binary"),
    ],
)
async def test_unknown_messages_do_not_end_the_conversation(message: Any) -> None:
    transcriber, _ = listening_to(message, turn("EndOfTurn", "Hi"))

    (received,) = await collect(transcriber.listen(live()))

    assert received.transcript == "Hi"


async def test_warnings_do_not_end_the_conversation() -> None:
    details = {"request_id": "id", "code": "SLOW", "description": "Audio is late"}
    transcriber, _ = listening_to(
        {"type": "Warning", **details}, turn("EndOfTurn", "Hi")
    )

    warning, final = await collect(transcriber.listen(live()))

    assert warning == deepgram.events.StreamWarning(**details)
    assert isinstance(final, events.TurnEnd)


async def test_live_audio_without_sound_is_rejected() -> None:
    transcriber, socket = listening_to()

    with pytest.raises(ValueError, match="at least one chunk"):
        await collect(transcriber.listen(live(b"")))

    assert not socket.is_finished
    assert socket.closed


async def test_sending_failures_end_the_conversation() -> None:
    socket = FakeSocket([], send_error=RuntimeError("socket failed"))

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(make_transcriber(FakeSdk(socket=socket)).listen(live()))

    assert socket.closed


async def test_events_arrive_while_audio_is_still_recorded() -> None:
    release = asyncio.Event()

    async def microphone() -> AsyncIterator[bytes]:
        yield b"audio"
        await release.wait()

    transcriber, socket = listening_to(turn("StartOfTurn"), turn("Update"))
    async with asyncio.timeout(5):
        audio = LiveAudio(microphone(), sample_rate=16000)
        async with transcriber.listen(audio) as turns:
            assert isinstance(await anext(turns), events.TurnStart)

    assert socket.closed


async def test_with_options_changes_only_what_is_named() -> None:
    sdk = FakeSdk(result=response())
    keyterms = ["vocalbin"]
    transcriber = make_transcriber(sdk, language="de", keyterms=keyterms)
    keyterms.append("changed by the caller")
    derived = transcriber.with_options(smart_format=True, keyterms=None)

    await derived.listen(MP3)
    await derived.aclose()

    assert derived.sdk is transcriber.sdk
    assert transcriber.options == {"language": "de", "keyterms": ["vocalbin"]}
    assert sdk.requests == [
        {
            "request": b"audio",
            "model": "nova-3",
            "language": "de",
            "smart_format": True,
        }
    ]


def test_options_must_fit_the_audio() -> None:
    recordings = make_transcriber(FakeSdk(), smart_format=True)
    conversations = make_transcriber(FakeSdk(), turn_detection=TurnDetection())

    with pytest.raises(ValueError, match="cannot use smart_format with live audio"):
        recordings.listen(live())
    with pytest.raises(ValueError, match="cannot use turn_detection with a recording"):
        conversations.listen(MP3)
    with pytest.raises(ValueError, match="nova-3 transcribes recordings only"):
        make_transcriber(FakeSdk(), model="nova-3").listen(live())
    with pytest.raises(ValueError, match="listens to live audio only"):
        make_transcriber(FakeSdk(), model="flux-general-en").listen(MP3)
    with pytest.raises(ValueError, match="one language per recording"):
        make_transcriber(FakeSdk(), language=["de", "en"]).listen(MP3)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param(
            {"keyterms": [" "]}, "keyterms must not be blank", id="blank-keyterm"
        ),
        pytest.param(
            {"language": " "}, "languages and keyterms must", id="blank-language"
        ),
        pytest.param(
            {"model": "nova-2", "keyterms": ["vocalbin"]},
            "only by nova-3",
            id="keyterms-without-nova-3",
        ),
        pytest.param(
            {"model": "flux-general-en", "language": "de"},
            "live audio only",
            id="german-with-the-english-model",
        ),
        pytest.param({"unknown": True}, "cannot use unknown", id="unknown-option"),
        pytest.param(
            {"smart_format": True, "turn_detection": TurnDetection()},
            "cannot use turn_detection",
            id="options-for-different-audio",
        ),
    ],
)
def test_options_that_fit_no_audio_are_rejected_up_front(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_transcriber(FakeSdk(), **options)


def test_the_english_model_explains_its_limit() -> None:
    options = {
        "model": "flux-general-en",
        "language": "de",
        "turn_detection": TurnDetection(),
    }
    with pytest.raises(ValueError, match="understands English only"):
        make_transcriber(FakeSdk(), **options)


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param(
            {"eager_eot_threshold": 0.9, "eot_threshold": 0.5}, id="above-the-end"
        ),
        pytest.param({"eager_eot_threshold": 0.8}, id="above-the-default-end"),
        pytest.param({"eot_threshold": 0.95}, id="threshold-too-high"),
        pytest.param({"eot_timeout_ms": 100}, id="timeout-too-short"),
    ],
)
def test_turn_detection_rejects_settings_deepgram_would_refuse(
    settings: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        TurnDetection(**settings)
    assert TurnDetection(eager_eot_threshold=0.7).eot_threshold is None
