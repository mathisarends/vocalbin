import asyncio
import io
import threading
from collections.abc import Iterator
from email import policy
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from openai import AsyncOpenAI, omit
from openai.types.audio import Transcription
from pydantic import JsonValue, ValidationError

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    SpeechToTextError,
    TextToSpeechError,
    Transcript,
    openai,
    ports,
)
from vocalbin.openai import (
    Client,
    SpeechToText,
    SpeechToTextConfig,
    SpeechToTextFormat,
    SpeechToTextModel,
    SpeechToTextOptions,
    TextToSpeech,
    TextToSpeechConfig,
    TextToSpeechFormat,
    TextToSpeechModel,
    TextToSpeechOptions,
    TextToSpeechVoice,
    TimestampGranularity,
)


class FakeEndpoint:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


class FakeSdk:
    def __init__(self, transcription: Any = None, speech: Any = None) -> None:
        self.transcriptions = FakeEndpoint(transcription)
        self.speech = FakeEndpoint(speech)
        self.audio = SimpleNamespace(
            transcriptions=self.transcriptions,
            speech=self.speech,
        )
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def client_for(sdk: FakeSdk) -> Client:
    return Client(sdk_client=cast(AsyncOpenAI, sdk))


def test_handles_implement_the_speech_ports() -> None:
    client = client_for(FakeSdk())

    assert isinstance(client, ports.AsyncClosable)
    assert isinstance(client.tts(), ports.TextToSpeech)
    assert isinstance(client.stt(), ports.SpeechToText)
    assert not isinstance(client.tts(), ports.Connectable)
    assert isinstance(client.tts(), TextToSpeech)
    assert isinstance(client.stt(), SpeechToText)


@pytest.mark.parametrize(
    ("options", "config"),
    [
        (TextToSpeechOptions, TextToSpeechConfig),
        (SpeechToTextOptions, SpeechToTextConfig),
    ],
)
def test_option_keywords_mirror_the_validated_config(options: Any, config: Any) -> None:
    assert set(options.__annotations__) == set(config.model_fields)


async def test_transcribe_bytes_returns_a_transcript() -> None:
    sdk = FakeSdk(transcription=Transcription(text="Hallo Welt"))
    stt = client_for(sdk).stt()

    transcript = await stt.transcribe(
        b"wave",
        filename="speech.wav",
        model=SpeechToTextModel.GPT_4O_TRANSCRIBE,
        language="de",
    )

    assert isinstance(transcript, Transcript)
    assert transcript.text == "Hallo Welt"
    assert not isinstance(transcript.raw, str)
    assert transcript.raw["text"] == "Hallo Welt"
    call = sdk.transcriptions.calls[0]
    assert call["file"] == ("speech.wav", b"wave")
    assert call["model"] == "gpt-4o-transcribe"
    assert call["language"] == "de"


async def test_transcribe_text_format_preserves_string_response() -> None:
    sdk = FakeSdk(transcription="plain transcript")
    stt = client_for(sdk).stt(response_format=SpeechToTextFormat.TEXT)

    transcript = await stt.transcribe(b"wave")

    assert transcript.text == "plain transcript"
    assert transcript.raw == "plain transcript"
    assert sdk.transcriptions.calls[0]["response_format"] == "text"


@pytest.mark.parametrize(
    ("audio", "filename", "message"),
    [
        (b"", "speech.wav", "audio must not be empty"),
        (b"wave", "  ", "filename must not be blank"),
    ],
)
async def test_transcribe_rejects_invalid_byte_input(
    audio: bytes,
    filename: str,
    message: str,
) -> None:
    stt = client_for(FakeSdk()).stt()

    with pytest.raises(ValueError, match=message):
        await stt.transcribe(audio, filename=filename)


async def test_transcribe_rejects_invalid_paths(tmp_path: Path) -> None:
    async with Client(api_key="local") as client:
        stt = client.stt()
        with pytest.raises(ValueError, match="does not exist"):
            await stt.transcribe(tmp_path / "missing.wav")
        with pytest.raises(ValueError, match="not a file"):
            await stt.transcribe(str(tmp_path))


async def test_generate_returns_audio_with_its_format() -> None:
    sdk = FakeSdk(speech=SimpleNamespace(content=b"generated-audio"))
    tts = client_for(sdk).tts()

    audio = await tts.generate(
        "Hallo",
        model=TextToSpeechModel.GPT_4O_MINI_TTS,
        voice=TextToSpeechVoice.CEDAR,
        response_format=TextToSpeechFormat.WAV,
        speed=1.25,
    )

    assert isinstance(audio, Audio)
    assert audio.data == b"generated-audio"
    assert audio.content_type == "audio/wav"
    assert audio.format == AudioFormat(
        Encoding.PCM_S16LE, 24000, container=Container.WAV
    )
    call = sdk.speech.calls[0]
    assert call["input"] == "Hallo"
    assert call["voice"] == "cedar"
    assert call["response_format"] == "wav"
    assert call["speed"] == 1.25
    assert call["instructions"] is omit


async def test_generate_uses_builtin_defaults() -> None:
    sdk = FakeSdk(speech=SimpleNamespace(content=b"generated-audio"))

    audio = await client_for(sdk).tts().generate("Hallo", instructions="Calm")

    call = sdk.speech.calls[0]
    assert call["model"] == TextToSpeechModel.GPT_4O_MINI_TTS
    assert call["voice"] == TextToSpeechVoice.MARIN
    assert call["instructions"] == "Calm"
    assert call["speed"] is omit
    assert audio.format == AudioFormat(Encoding.MP3)


async def test_generate_rejects_invalid_text() -> None:
    tts = client_for(FakeSdk()).tts()

    with pytest.raises(ValueError, match="text must not be blank"):
        await tts.generate("   ")
    with pytest.raises(ValueError, match="must not exceed 4096 characters"):
        await tts.generate("x" * 4097)


@pytest.mark.parametrize(
    ("response_format", "content_type", "sample_rate"),
    [
        (TextToSpeechFormat.MP3, "audio/mpeg", None),
        (TextToSpeechFormat.OPUS, "audio/opus", None),
        (TextToSpeechFormat.AAC, "audio/aac", None),
        (TextToSpeechFormat.FLAC, "audio/flac", None),
        (TextToSpeechFormat.WAV, "audio/wav", 24000),
        (TextToSpeechFormat.PCM, "audio/pcm", 24000),
    ],
)
async def test_generate_describes_every_format(
    response_format: TextToSpeechFormat,
    content_type: str,
    sample_rate: int | None,
) -> None:
    sdk = FakeSdk(speech=SimpleNamespace(content=b"audio"))
    tts = client_for(sdk).tts(response_format=response_format)

    audio = await tts.generate("Hallo")

    assert audio.content_type == content_type
    assert audio.format.sample_rate == sample_rate


def test_api_key_and_injected_sdk_client_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'api_key' or 'sdk_client'"):
        Client(api_key="explicit-key", sdk_client=cast(AsyncOpenAI, FakeSdk()))


async def test_owned_sdk_client_is_closed_by_context_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()

    def create_sdk(*, api_key: str, http_client: Any) -> AsyncOpenAI:
        assert api_key == "explicit-key"
        assert http_client.limits.keepalive_expiry == 120
        return cast(AsyncOpenAI, sdk)

    monkeypatch.setattr(openai.client, "AsyncOpenAI", create_sdk)
    monkeypatch.setattr(openai.client, "DefaultAsyncHttpxClient", SimpleNamespace)

    async with Client(api_key="explicit-key") as client:
        assert client.sdk is sdk

    assert sdk.closed


async def test_injected_sdk_client_is_not_closed() -> None:
    sdk = FakeSdk()

    async with client_for(sdk):
        pass

    assert sdk.closed is False


async def test_handle_options_are_inherited_by_per_call_overrides() -> None:
    sdk = FakeSdk(transcription=Transcription(text="Hallo"))
    stt = client_for(sdk).stt(
        model="whisper-1",
        response_format=SpeechToTextFormat.VERBOSE_JSON,
        language="de",
    )

    await stt.transcribe(b"audio", prompt="vocalbin")

    call = sdk.transcriptions.calls[0]
    assert call["model"] == "whisper-1"
    assert call["response_format"] == "verbose_json"
    assert call["language"] == "de"
    assert call["prompt"] == "vocalbin"
    assert stt.options.prompt is None


async def test_none_clears_an_inherited_option_for_one_call() -> None:
    sdk = FakeSdk(
        transcription=Transcription(text="Hallo"),
        speech=SimpleNamespace(content=b"audio"),
    )
    client = client_for(sdk)
    tts = client.tts(instructions="Calm", speed=1.2)
    stt = client.stt(language="de", include=["logprobs"])

    await tts.generate("Hallo", model="tts-1", voice="alloy", instructions=None)
    await stt.transcribe(b"audio", language=None, include=None)

    assert sdk.speech.calls[-1]["instructions"] is omit
    assert sdk.speech.calls[-1]["speed"] == 1.2
    assert tts.options.instructions == "Calm"
    assert "language" not in sdk.transcriptions.calls[-1]
    assert "include" not in sdk.transcriptions.calls[-1]


async def test_json_options_are_isolated_from_callers() -> None:
    sdk = FakeSdk(transcription=Transcription(text="Hallo"))
    extra_body: dict[str, JsonValue] = {"tags": ["a"]}
    stt = client_for(sdk).stt(
        chunking_strategy={"type": "server_vad"}, extra_body=extra_body
    )
    extra_body["tags"] = ["b"]
    snapshot = stt.options
    assert isinstance(snapshot.chunking_strategy, dict)
    assert snapshot.extra_body is not None
    snapshot.chunking_strategy["type"] = "changed"
    snapshot.extra_body["tags"] = ["c"]

    await stt.transcribe(b"audio")

    assert sdk.transcriptions.calls[-1]["chunking_strategy"] == {"type": "server_vad"}
    assert sdk.transcriptions.calls[-1]["extra_body"] == {"tags": ["a"]}


async def test_with_options_derives_a_handle_on_the_same_client() -> None:
    sdk = FakeSdk(speech=SimpleNamespace(content=b"audio"))
    tts = client_for(sdk).tts(voice="alloy", response_format=TextToSpeechFormat.WAV)

    fast = tts.with_options(speed=1.5)
    await fast.generate("Hallo")

    assert fast is not tts
    assert sdk.speech.calls[0]["voice"] == "alloy"
    assert sdk.speech.calls[0]["speed"] == 1.5
    assert tts.options.speed is None
    assert fast.options == TextToSpeechConfig(
        voice="alloy", response_format=TextToSpeechFormat.WAV, speed=1.5
    )
    stt = client_for(sdk).stt(language="de")
    assert stt.with_options(prompt="names").options == SpeechToTextConfig(
        language="de", prompt="names"
    )


def test_invalid_options_fail_when_the_handle_is_created() -> None:
    client = client_for(FakeSdk())

    with pytest.raises(ValidationError, match="does not support instructions"):
        client.tts(model="tts-1", voice="alloy", instructions="Calm")
    with pytest.raises(ValidationError, match="ISO-639-1"):
        client.stt(language="deutsch")
    with pytest.raises(ValidationError, match="speed"):
        client.tts().with_options(speed=9.0)


def api_error(status: int) -> httpx2.Response:
    return httpx2.Response(
        status,
        headers={"x-request-id": "req-7"},
        json={"error": {"message": "quota exceeded", "code": "insufficient_quota"}},
    )


async def test_provider_failures_are_raised_as_vocalbin_errors() -> None:
    transport = httpx2.MockTransport(lambda request: api_error(429))
    sdk = AsyncOpenAI(
        api_key="local",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )

    async with sdk:
        client = Client(sdk_client=sdk)
        with pytest.raises(TextToSpeechError) as generated:
            await client.tts().generate("Hallo")
        with pytest.raises(TextToSpeechError) as streamed:
            await client.tts().stream("Hallo").read()
        with pytest.raises(SpeechToTextError) as transcribed:
            await client.stt().transcribe(b"audio")

    for raised in (generated, streamed, transcribed):
        assert raised.value.provider == "openai"
        assert raised.value.status_code == 429
        assert raised.value.error_code == "insufficient_quota"
        assert raised.value.request_id == "req-7"
        assert "quota exceeded" in str(raised.value)


async def test_connection_failures_are_raised_as_vocalbin_errors() -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("offline")

    sdk = AsyncOpenAI(
        api_key="local",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fail)),
    )

    async with sdk:
        with pytest.raises(TextToSpeechError) as raised:
            await Client(sdk_client=sdk).tts().generate("Hallo")

    assert raised.value.status_code is None
    assert raised.value.request_id is None


async def test_openai_path_upload_streams_and_rewinds_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = bytes(range(256)) * 1025
    path = tmp_path / "recording.wav"
    path.write_bytes(audio)
    loop_thread = threading.get_ident()
    reads: list[int] = []
    files: list[io.BufferedReader] = []
    attempts = 0

    class AudioFile(io.BufferedReader):
        def read(self, size: int = -1) -> bytes:
            assert threading.get_ident() != loop_thread
            assert 0 < size <= 64 * 1024
            data = super().read(size)
            reads.append(len(data))
            return data

    def open_file(path: Path, mode: str) -> AudioFile:
        assert threading.get_ident() != loop_thread
        file = AudioFile(io.FileIO(path, mode))
        files.append(file)
        return file

    class RetryTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx2.Request
        ) -> httpx2.Response:
            nonlocal attempts
            attempts += 1
            assert request.url.path == "/custom/audio/transcriptions"
            assert request.headers["authorization"] == "Bearer local"
            assert request.headers["x-test"] == "preserved"
            assert "transfer-encoding" not in request.headers
            if attempts == 1:
                async for chunk in request.stream:
                    if reads:
                        assert chunk == audio[: 64 * 1024]
                        assert reads == [64 * 1024]
                        break
                return httpx2.Response(500, headers={"retry-after-ms": "1"})

            body = await request.aread()
            assert int(request.headers["content-length"]) == len(body)
            headers = f"Content-Type: {request.headers['content-type']}\r\n\r\n"
            multipart = BytesParser(policy=policy.default).parsebytes(
                headers.encode() + body
            )
            parts = list(multipart.iter_parts())
            uploaded = parts.pop()
            assert uploaded.get_filename() == "recording.wav"
            assert uploaded.get_payload(decode=True) == audio
            fields = [
                (
                    part.get_param("name", header="Content-Disposition"),
                    part.get_payload(),
                )
                for part in parts
            ]
            assert ("model", "whisper-1") in fields
            assert ("response_format", "verbose_json") in fields
            assert ("language", "fr") in fields
            assert ("timestamp_granularities[]", "word") in fields
            assert ("timestamp_granularities[]", "segment") in fields
            assert ("chunking_strategy[type]", "server_vad") in fields
            return httpx2.Response(200, json={"text": "hello", "duration": 1.0})

    async with httpx2.AsyncClient(transport=RetryTransport()) as http:
        client = AsyncOpenAI(
            api_key="local",
            base_url="https://example.invalid/custom/",
            default_headers={"x-test": "preserved"},
            http_client=http,
        )
        monkeypatch.setattr(Path, "open", open_file)
        stt = Client(sdk_client=client).stt(
            model="whisper-1",
            response_format=SpeechToTextFormat.VERBOSE_JSON,
            timestamp_granularities=[
                TimestampGranularity.WORD,
                TimestampGranularity.SEGMENT,
            ],
            language="de",
            chunking_strategy={"type": "server_vad"},
            extra_body={"language": "fr"},
        )
        response = await stt.transcribe(str(path))

    assert response.text == "hello"
    assert not isinstance(response.raw, str)
    assert response.raw["duration"] == 1.0
    assert attempts == 2
    assert sum(reads) == len(audio) + 64 * 1024
    assert len(files) == 1 and files[0].closed


async def test_openai_path_upload_keeps_plain_text_response(tmp_path: Path) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert b'name="response_format"\r\n\r\ntext\r\n' in request.content
        assert b'name="file"; filename="memo.wav"' in request.content
        return httpx2.Response(200, text="plain transcript")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        stt = Client(sdk_client=AsyncOpenAI(api_key="local", http_client=http)).stt()
        result = await stt.transcribe(
            path, filename="memo.wav", response_format=SpeechToTextFormat.TEXT
        )

    assert result.text == result.raw == "plain transcript"


class SlowFileOpen:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.files: list[io.FileIO] = []
        self.error: OSError | None = None

    def __call__(self, path: Path, mode: str) -> io.FileIO:
        self.entered.set()
        assert self.release.wait(timeout=5)
        if self.error is not None:
            raise self.error
        file = io.FileIO(path, mode)
        self.files.append(file)
        return file


@pytest.fixture
def slow_open(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowFileOpen]:
    opening = SlowFileOpen()
    monkeypatch.setattr(Path, "open", lambda path, mode: opening(path, mode))
    yield opening
    opening.release.set()


async def cancel_upload_while_opening(path: Path, opening: SlowFileOpen) -> None:
    async with Client(api_key="local") as client:
        task = asyncio.create_task(client.stt().transcribe(path))
        assert await asyncio.to_thread(opening.entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        opening.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)


@pytest.fixture
def speech_file(tmp_path: Path) -> Path:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")
    return path


async def test_openai_path_upload_closes_file_when_open_is_cancelled(
    speech_file: Path, slow_open: SlowFileOpen
) -> None:
    await cancel_upload_while_opening(speech_file, slow_open)

    assert len(slow_open.files) == 1 and slow_open.files[0].closed


async def test_openai_path_upload_stays_cancelled_when_the_late_open_fails(
    speech_file: Path, slow_open: SlowFileOpen
) -> None:
    slow_open.error = OSError("open failed")

    await cancel_upload_while_opening(speech_file, slow_open)

    assert slow_open.files == []


async def test_openai_path_upload_closes_file_when_send_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")
    files: list[io.FileIO] = []
    sending = asyncio.Event()

    def open_file(path: Path, mode: str) -> io.FileIO:
        file = io.FileIO(path, mode)
        files.append(file)
        return file

    async def respond(request: httpx2.Request) -> httpx2.Response:
        assert b"audio" in request.content
        sending.set()
        await asyncio.Event().wait()
        raise AssertionError("Expected cancellation")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        stt = Client(sdk_client=AsyncOpenAI(api_key="local", http_client=http)).stt()
        monkeypatch.setattr(Path, "open", open_file)
        task = asyncio.create_task(stt.transcribe(path))
        async with asyncio.timeout(5):
            await sending.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert len(files) == 1 and files[0].closed
