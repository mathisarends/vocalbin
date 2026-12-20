import asyncio
import io
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from vocalbin import SpeechToTextError, deepgram, events
from vocalbin.deepgram import (
    Client,
    SpeechToText,
    SpeechToTextEncoding,
    SpeechToTextModel,
    StreamingSpeechToText,
    StreamingSpeechToTextEncoding,
    Transcript,
)


class Word(BaseModel):
    word: str
    confidence: float
    start: float | None = None
    end: float | None = None


class ConnectedMessage(BaseModel):
    type: str = "Connected"
    request_id: str
    sequence_id: int = 0


class TurnInfoMessage(BaseModel):
    type: str = "TurnInfo"
    request_id: str
    sequence_id: int = 0
    event: str
    turn_index: int = 0
    audio_window_start: float = 0.0
    audio_window_end: float = 1.0
    transcript: str = ""
    words: list[Word] = []
    end_of_turn_confidence: float = 0.5
    languages: list[str] | None = None
    languages_hinted: list[str] | None = None


class FatalErrorMessage(BaseModel):
    type: str = "Error"
    sequence_id: int = 0
    code: str
    description: str


class WarningMessage(BaseModel):
    type: str = "Warning"
    request_id: str
    sequence_id: int = 0
    code: str
    description: str


class FakeConnection:
    def __init__(
        self, messages: list[Any], send_error: Exception | None = None
    ) -> None:
        self.messages = messages
        self.send_error = send_error
        self.audio: list[bytes] = []
        self.controls: list[str] = []
        self.closed = False

    async def send_media(self, chunk: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.audio.append(chunk)

    async def send_close_stream(self) -> None:
        self.controls.append("CloseStream")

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


class FakeListenV2:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.calls: list[dict[str, Any]] = []

    def connect(self, **kwargs: Any) -> FakeManager:
        self.calls.append(kwargs)
        return FakeManager(self.connection)


class FakeMedia:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def transcribe_file(self, **kwargs: Any) -> Any:
        request = kwargs["request"]
        if not isinstance(request, bytes):
            kwargs["request"] = b"".join([chunk async for chunk in request])
        self.calls.append(kwargs)
        return self.result


class FakeStreamingClient:
    def __init__(self, connection: FakeConnection) -> None:
        self.v2 = FakeListenV2(connection)
        self.listen = SimpleNamespace(v2=self.v2)


class FakeRestClient:
    def __init__(self, result: Any) -> None:
        self.media = FakeMedia(result)
        self.listen = SimpleNamespace(v1=SimpleNamespace(media=self.media))


def make_stt(sdk: Any, **options: Any) -> SpeechToText:
    return Client(sdk_client=cast(Any, sdk)).stt(**options)


def make_streaming_stt(sdk: Any, **options: Any) -> StreamingSpeechToText:
    return Client(sdk_client=cast(Any, sdk)).streaming_stt(**options)


def transcription(
    transcript: str | None = "hello world",
    *,
    channels: list[Any] | None = None,
) -> Any:
    alternatives = [SimpleNamespace(transcript=transcript, confidence=0.98)]
    resolved_channels = (
        channels
        if channels is not None
        else [SimpleNamespace(alternatives=alternatives, detected_language="en")]
    )
    return SimpleNamespace(
        results=SimpleNamespace(channels=resolved_channels),
        metadata=SimpleNamespace(request_id="request-id"),
        model_dump=lambda mode: {"results": {"channels": "..."}},
    )


async def audio_stream(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in stream]


async def test_deepgram_stt_transcribes_bytes_with_defaults() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(client)

    response = await service.transcribe(b"audio")

    assert isinstance(response, Transcript)
    assert response.text == "hello world"
    assert response.request_id == "request-id"
    assert response.confidence == 0.98
    assert response.detected_language == "en"
    assert response.raw == {"results": {"channels": "..."}}
    assert client.media.calls == [{"request": b"audio", "model": "nova-3"}]


async def test_deepgram_stt_transcribes_a_file(tmp_path: Path) -> None:
    audio_path = tmp_path / "utterance.wav"
    audio_path.write_bytes(b"file-audio")
    client = FakeRestClient(transcription())
    service = make_stt(client)

    await service.transcribe(str(audio_path))

    assert client.media.calls[0]["request"] == b"file-audio"


async def test_deepgram_stt_rejects_missing_files(tmp_path: Path) -> None:
    service = make_stt(FakeRestClient(transcription()))

    with pytest.raises(ValueError, match="does not exist"):
        await service.transcribe(tmp_path / "missing.wav")


async def test_deepgram_stt_rejects_empty_audio() -> None:
    service = make_stt(FakeRestClient(transcription()))

    with pytest.raises(ValueError, match="audio must not be empty"):
        await service.transcribe(b"")


async def test_deepgram_stt_accepts_flat_parameters() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(client)

    await service.transcribe(
        b"audio",
        model=SpeechToTextModel.NOVA_3_MEDICAL,
        language="de",
        encoding=SpeechToTextEncoding.LINEAR16,
        sample_rate=16000,
        keyterms=["vocalbin"],
        smart_format=True,
        diarize=False,
    )

    assert client.media.calls[0] == {
        "request": b"audio",
        "model": "nova-3-medical",
        "language": "de",
        "encoding": "linear16",
        "sample_rate": 16000,
        "keyterm": ["vocalbin"],
        "smart_format": True,
        "diarize": False,
    }


async def test_deepgram_stt_handles_responses_without_alternatives() -> None:
    empty_channel = SimpleNamespace(alternatives=[], detected_language=None)
    service = make_stt(FakeRestClient(transcription(channels=[empty_channel])))

    assert (await service.transcribe(b"audio")).text == ""


async def test_deepgram_stt_handles_responses_without_channels() -> None:
    service = make_stt(FakeRestClient(transcription(channels=[])))
    response = await service.transcribe(b"audio")

    assert response.text == ""
    assert response.detected_language is None


async def test_deepgram_stt_handles_alternatives_without_transcript() -> None:
    service = make_stt(FakeRestClient(transcription(None)))

    assert (await service.transcribe(b"audio")).text == ""


async def test_deepgram_stt_rejects_callback_responses() -> None:
    accepted = SimpleNamespace(
        request_id="request-id", model_dump=lambda mode: {"request_id": "request-id"}
    )
    service = make_stt(FakeRestClient(accepted))

    with pytest.raises(ValueError, match="asynchronous callback response"):
        await service.transcribe(b"audio")


async def test_deepgram_streaming_stt_yields_normalized_turn_events() -> None:
    connection = FakeConnection(
        [
            ConnectedMessage(request_id="id"),
            TurnInfoMessage(request_id="id", event="StartOfTurn", transcript="Hi"),
            TurnInfoMessage(request_id="id", event="Update", transcript="Hi there"),
            TurnInfoMessage(request_id="id", event="EagerEndOfTurn"),
            TurnInfoMessage(request_id="id", event="TurnResumed"),
            TurnInfoMessage(
                request_id="id",
                event="EndOfTurn",
                transcript="Hi there",
                words=[Word(word="Hi", confidence=0.9)],
            ),
        ]
    )
    client = FakeStreamingClient(connection)
    service = make_streaming_stt(client)

    received = await collect(service.listen(audio_stream(b"", b"one", b"two")))

    assert [type(event) for event in received] == [
        events.Connected,
        deepgram.events.TurnStart,
        deepgram.events.TurnUpdate,
        deepgram.events.TurnEagerEnd,
        deepgram.events.TurnResume,
        deepgram.events.TurnEnd,
    ]
    assert received[-1].words == [deepgram.events.Word(word="Hi", confidence=0.9)]
    assert connection.audio == [b"one", b"two"]
    assert connection.controls == ["CloseStream"]
    assert connection.closed
    assert client.v2.calls == [
        {"model": "flux-general-en", "encoding": "linear16", "sample_rate": "16000"}
    ]


async def test_deepgram_streaming_stt_sends_query_parameters_as_strings() -> None:
    connection = FakeConnection([])
    client = FakeStreamingClient(connection)
    service = make_streaming_stt(client)

    await collect(
        service.listen(
            audio_stream(b"audio"),
            sample_rate=48000,
            keyterms=["vocalbin"],
            eot_threshold=0.8,
            eager_eot_threshold=0.6,
            eot_timeout_ms=7000,
        )
    )

    assert client.v2.calls[0] == {
        "model": "flux-general-en",
        "encoding": "linear16",
        "sample_rate": "48000",
        "keyterm": ["vocalbin"],
        "eot_threshold": "0.8",
        "eager_eot_threshold": "0.6",
        "eot_timeout_ms": "7000",
    }


async def test_deepgram_streaming_stt_uses_constructor_defaults() -> None:
    client = FakeStreamingClient(FakeConnection([]))
    service = make_streaming_stt(
        client,
        model="flux-general-multi",
        encoding=StreamingSpeechToTextEncoding.MULAW,
        sample_rate=8000,
    )

    await collect(service.listen(audio_stream(b"audio")))

    assert client.v2.calls[0]["model"] == "flux-general-multi"
    assert client.v2.calls[0]["encoding"] == "mulaw"
    assert client.v2.calls[0]["sample_rate"] == "8000"


async def test_deepgram_streaming_stt_connects_once_per_stream() -> None:
    connection = FakeConnection([])
    client = FakeStreamingClient(connection)
    service = make_streaming_stt(client)

    await collect(service.listen(audio_stream(b"audio")))
    await collect(service.listen(audio_stream(b"audio"), sample_rate=48000))

    assert [call["sample_rate"] for call in client.v2.calls] == ["16000", "48000"]
    assert connection.closed


async def test_deepgram_streaming_stt_raises_typed_provider_error() -> None:
    connection = FakeConnection(
        [FatalErrorMessage(code="INVALID_MODEL", description="Unknown model")]
    )
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(SpeechToTextError, match="Unknown model") as error:
        await collect(service.listen(audio_stream(b"audio")))

    assert error.value.provider == "deepgram"
    assert error.value.error_code == "INVALID_MODEL"
    assert connection.closed


async def test_deepgram_streaming_stt_rejects_unknown_messages() -> None:
    connection = FakeConnection([ConnectedMessage(type="Metadata", request_id="id")])
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(ValueError, match="Unsupported Deepgram STT message type"):
        await collect(service.listen(audio_stream(b"audio")))


@pytest.mark.parametrize(
    "message",
    [
        pytest.param({"type": "NewMessage"}, id="unknown-type"),
        pytest.param({}, id="no-type"),
        pytest.param(b"binary", id="binary"),
    ],
)
async def test_deepgram_streaming_stt_rejects_untyped_messages(message: Any) -> None:
    connection = FakeConnection([message])
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(ValueError, match="Unsupported Deepgram STT"):
        await collect(service.listen(audio_stream(b"audio")))

    assert connection.closed


async def test_deepgram_streaming_stt_continues_after_warnings() -> None:
    connection = FakeConnection(
        [
            WarningMessage(request_id="id", code="SLOW", description="Audio is late"),
            TurnInfoMessage(request_id="id", event="EndOfTurn", transcript="Hi"),
        ]
    )
    service = make_streaming_stt(FakeStreamingClient(connection))

    warning, turn = await collect(service.listen(audio_stream(b"audio")))

    assert warning == deepgram.events.StreamWarning(
        request_id="id", code="SLOW", description="Audio is late"
    )
    assert isinstance(turn, events.TurnEnd)


async def test_deepgram_streaming_stt_sends_language_hints() -> None:
    client = FakeStreamingClient(FakeConnection([]))
    service = make_streaming_stt(
        client, model="flux-general-multi", language_hints=["de", "en"]
    )

    await collect(service.listen(audio_stream(b"audio")))
    await collect(service.listen(audio_stream(b"audio"), language_hints=None))

    assert client.v2.calls[0]["language_hint"] == ["de", "en"]
    assert "language_hint" not in client.v2.calls[1]


async def test_deepgram_streaming_stt_reports_languages_and_word_timings() -> None:
    connection = FakeConnection(
        [
            TurnInfoMessage(
                request_id="id",
                event="EndOfTurn",
                words=[Word(word="Moin", confidence=0.9, start=0.2, end=0.5)],
                languages=["de"],
                languages_hinted=["de", "en"],
            )
        ]
    )
    service = make_streaming_stt(FakeStreamingClient(connection))

    (turn,) = await collect(service.listen(audio_stream(b"audio")))

    assert turn.words == [
        deepgram.events.Word(word="Moin", confidence=0.9, start=0.2, end=0.5)
    ]
    assert turn.languages == ["de"]
    assert turn.languages_hinted == ["de", "en"]


async def test_deepgram_streaming_stt_rejects_unknown_turn_events() -> None:
    connection = FakeConnection([TurnInfoMessage(request_id="id", event="Shrug")])
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(ValueError, match="Unsupported Deepgram STT turn event"):
        await collect(service.listen(audio_stream(b"audio")))


async def test_deepgram_streaming_stt_rejects_empty_audio() -> None:
    connection = FakeConnection([])
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(ValueError, match="at least one non-empty chunk"):
        await collect(service.listen(audio_stream(b"")))

    assert connection.controls == []
    assert connection.closed


async def test_deepgram_streaming_stt_propagates_sender_errors() -> None:
    connection = FakeConnection([], send_error=RuntimeError("socket failed"))
    service = make_streaming_stt(FakeStreamingClient(connection))

    with pytest.raises(RuntimeError, match="socket failed"):
        await collect(service.listen(audio_stream(b"audio")))

    assert connection.closed


async def test_deepgram_streaming_stt_waits_for_events_after_sending_audio() -> None:
    class SlowConnection(FakeConnection):
        async def __aiter__(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.01)
            if False:
                yield

    connection = SlowConnection([])
    service = make_streaming_stt(FakeStreamingClient(connection))

    assert await collect(service.listen(audio_stream(b"audio"))) == []


async def test_deepgram_streaming_stt_receives_while_audio_is_still_sending() -> None:
    async def slow_audio() -> AsyncIterator[bytes]:
        await asyncio.sleep(0.01)
        yield b"audio"

    connection = FakeConnection([ConnectedMessage(request_id="id")])
    service = make_streaming_stt(FakeStreamingClient(connection))

    received = await collect(service.listen(slow_audio()))

    assert isinstance(received[0], events.Connected)


async def test_deepgram_streaming_stt_consumer_can_stop_early() -> None:
    connection = FakeConnection(
        [
            ConnectedMessage(request_id="id"),
            TurnInfoMessage(request_id="id", event="Update"),
        ]
    )
    service = make_streaming_stt(FakeStreamingClient(connection))
    stream = service.listen(audio_stream(b"audio"))

    assert isinstance(await anext(stream), events.Connected)
    await stream.aclose()

    assert connection.closed


async def test_deepgram_stt_flat_parameters_keep_the_default_model() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(client)

    await service.transcribe(b"audio", smart_format=True)

    assert client.media.calls[0]["model"] == "nova-3"


async def test_deepgram_streaming_stt_accepts_flat_model_and_encoding() -> None:
    client = FakeStreamingClient(FakeConnection([]))
    service = make_streaming_stt(client)

    await collect(
        service.listen(
            audio_stream(b"audio"),
            model="flux-general-multi",
            encoding=StreamingSpeechToTextEncoding.ALAW,
        )
    )

    assert client.v2.calls[0]["model"] == "flux-general-multi"
    assert client.v2.calls[0]["encoding"] == "alaw"
    assert client.v2.calls[0]["sample_rate"] == "16000"


async def test_deepgram_stt_overrides_preserve_constructor_defaults() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(client, smart_format=True, language="de")
    await service.transcribe(b"audio", keyterms=["vocalbin"])
    assert client.media.calls[0]["smart_format"] is True
    assert client.media.calls[0]["language"] == "de"
    await service.transcribe(b"audio", smart_format=False)
    assert client.media.calls[1]["smart_format"] is False
    assert client.media.calls[1]["language"] == "de"


async def test_deepgram_streaming_overrides_preserve_audio_format() -> None:
    client = FakeStreamingClient(FakeConnection([]))
    service = make_streaming_stt(
        client,
        model="flux-general-multi",
        sample_rate=48000,
    )
    await collect(service.listen(audio_stream(b"audio"), keyterms=["vocalbin"]))
    assert client.v2.calls[0]["sample_rate"] == "48000"
    assert client.v2.calls[0]["model"] == "flux-general-multi"


async def test_deepgram_raw_stt_preserves_sample_rate_with_call_overrides() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(
        client,
        encoding=SpeechToTextEncoding.LINEAR16,
        sample_rate=48000,
    )
    await service.transcribe(b"raw pcm", keyterms=["vocalbin"])
    assert client.media.calls[0]["sample_rate"] == 48000
    assert client.media.calls[0]["encoding"] == "linear16"
    await service.transcribe(b"raw pcm", sample_rate=16000)
    assert client.media.calls[1]["sample_rate"] == 16000


async def test_deepgram_none_clears_handle_options_for_one_call() -> None:
    client = FakeRestClient(transcription())
    service = make_stt(
        client,
        encoding=SpeechToTextEncoding.LINEAR16,
        sample_rate=48000,
        smart_format=True,
        language="de",
        keyterms=["vocalbin"],
    )
    await service.transcribe(
        b"wav",
        encoding=None,
        sample_rate=None,
        smart_format=None,
        language=None,
        keyterms=None,
    )
    assert client.media.calls[-1] == {"request": b"wav", "model": "nova-3"}
    assert service.options.sample_rate == 48000


async def test_deepgram_file_upload_reads_bounded_chunks_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading

    audio_path = tmp_path / "audio.wav"
    audio_path.touch()
    main_thread = threading.get_ident()
    read_sizes: list[int] = []
    data = b"a" * (64 * 1024 * 3 + 17)

    class TrackingFile(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            assert threading.get_ident() != main_thread
            read_sizes.append(size)
            return super().read(size)

    audio_file = TrackingFile(data)
    monkeypatch.setattr(Path, "open", lambda self, mode: audio_file)
    client = FakeRestClient(transcription())
    await make_stt(client).transcribe(audio_path)
    assert client.media.calls[-1]["request"] == data
    assert read_sizes == [64 * 1024] * 5
    assert audio_file.closed


@pytest.mark.parametrize("cancel", [False, True])
async def test_deepgram_file_upload_closes_files_on_early_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel: bool
) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.touch()
    audio_file = io.BytesIO(b"audio")
    monkeypatch.setattr(Path, "open", lambda self, mode: audio_file)
    started = asyncio.Event()

    class InterruptedMedia(FakeMedia):
        async def transcribe_file(self, **kwargs: Any) -> Any:
            assert await anext(aiter(kwargs["request"])) == b"audio"
            started.set()
            if cancel:
                await asyncio.Event().wait()
            raise RuntimeError("upload failed")

    client = FakeRestClient(transcription())
    client.listen.v1.media = InterruptedMedia(None)
    service = make_stt(client)
    task = asyncio.create_task(service.transcribe(audio_path))
    await asyncio.wait_for(started.wait(), timeout=5)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        await asyncio.wait_for(task, timeout=5)
    assert audio_file.closed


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


async def test_cancelled_deepgram_file_open_closes_the_late_handle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slow_open: SlowFileOpen
) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.touch()
    monkeypatch.setattr(Path, "open", lambda path, mode: slow_open(path, mode))
    service = make_stt(FakeRestClient(transcription()))
    task = asyncio.create_task(service.transcribe(audio_path))

    assert await asyncio.to_thread(slow_open.entered.wait, 5)
    task.cancel()
    slow_open.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert slow_open.file.closed


async def test_deepgram_sdk_retries_with_the_full_streamed_file_body(
    tmp_path: Path,
) -> None:
    deepgram_sdk = pytest.importorskip("deepgram")
    import httpx

    data = b"audio" * 30000
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(data)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503, headers={"retry-after-ms": "10"})
        return httpx.Response(
            200,
            json={
                "metadata": {
                    "request_id": "id",
                    "sha256": "sha",
                    "created": "2026-01-01T00:00:00Z",
                    "duration": 1.0,
                    "channels": 0,
                    "models": [],
                    "model_info": {},
                },
                "results": {"channels": []},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = deepgram_sdk.AsyncDeepgramClient(api_key="test", httpx_client=http)
        response = await Client(sdk_client=client).stt().transcribe(audio_path)
    assert [request.content for request in requests] == [data, data]
    assert [request.headers["transfer-encoding"] for request in requests] == [
        "chunked",
        "chunked",
    ]
    assert response.request_id == "id"


async def test_deepgram_stt_with_options_derives_an_independent_handle() -> None:
    client = FakeRestClient(transcription())
    stt = make_stt(client, language="de")

    await stt.with_options(smart_format=True).transcribe(b"audio")

    assert client.media.calls[0] == {
        "request": b"audio",
        "model": "nova-3",
        "language": "de",
        "smart_format": True,
    }
    assert stt.options.smart_format is None


def test_streaming_options_are_isolated_from_caller_lists() -> None:
    hints = ["en"]
    stt = make_streaming_stt(
        FakeStreamingClient(FakeConnection([])),
        model="flux-general-multi",
        language_hints=hints,
    )
    snapshot = stt.options.language_hints
    assert snapshot is not None
    snapshot.append("de")
    hints.append("es")
    replacement = ["it"]
    derived = stt.with_options(language_hints=replacement)
    replacement.append("fr")

    assert stt.options.language_hints == ["en"]
    assert stt.with_options(sample_rate=48000).options.language_hints == ["en"]
    assert derived.with_options(sample_rate=48000).options.language_hints == ["it"]


async def test_deepgram_streaming_stt_releases_the_socket_with_the_stream() -> None:
    connection = FakeConnection(
        [
            ConnectedMessage(request_id="id"),
            TurnInfoMessage(request_id="id", event="Update"),
        ]
    )
    client = FakeStreamingClient(connection)
    stt = make_streaming_stt(client).with_options(sample_rate=8000)

    async with stt.listen(audio_stream(b"audio")) as turns:
        assert isinstance(await anext(turns), events.Connected)

    assert connection.closed
    assert client.v2.calls[0]["sample_rate"] == "8000"


async def test_deepgram_turn_events_extend_the_shared_events() -> None:
    connection = FakeConnection(
        [
            TurnInfoMessage(
                request_id="id", event="EndOfTurn", transcript="Hi", turn_index=2
            )
        ]
    )
    stt = make_streaming_stt(FakeStreamingClient(connection))

    (turn,) = await collect(stt.listen(audio_stream(b"audio")))

    assert isinstance(turn, events.TurnEnd)
    assert isinstance(turn, deepgram.events.TurnEnd)
    assert turn.type == "turn.end"
    assert turn.request_id == "id"
    assert turn.transcript == "Hi"
    assert turn.turn_index == 2


async def test_deepgram_stt_failures_are_raised_as_vocalbin_errors(
    deepgram_api_error: Any,
) -> None:
    class FailingMedia(FakeMedia):
        async def transcribe_file(self, **kwargs: Any) -> Any:
            raise deepgram_api_error(
                status_code=402,
                body={"err_code": "ASR_PAYMENT_REQUIRED", "err_msg": "Out of credits"},
            )

    client = FakeRestClient(transcription())
    client.listen.v1.media = FailingMedia(None)

    with pytest.raises(SpeechToTextError, match="Out of credits") as error:
        await make_stt(client).transcribe(b"audio")

    assert error.value.status_code == 402
    assert error.value.error_code == "ASR_PAYMENT_REQUIRED"
