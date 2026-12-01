import asyncio
import io
import threading
from email import policy
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from openai import AsyncOpenAI, omit
from openai.types.audio import Transcription

from vocalbin.openai import (
    SpeechToText,
    SpeechToTextConfig,
    SpeechToTextFormat,
    SpeechToTextModel,
    TextToSpeech,
    TextToSpeechConfig,
    TextToSpeechFormat,
    TextToSpeechModel,
    TextToSpeechVoice,
)


class FakeEndpoint:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


class FakeClient:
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


async def test_transcribe_bytes_returns_normalized_response() -> None:
    fake_client = FakeClient(transcription=Transcription(text="Hallo Welt"))
    service = SpeechToText(client=cast(AsyncOpenAI, fake_client))

    response = await service.transcribe(
        b"wave",
        filename="speech.wav",
        model=SpeechToTextModel.GPT_4O_TRANSCRIBE,
        language="de",
    )

    assert response.text == "Hallo Welt"
    assert not isinstance(response.raw, str)
    assert response.raw["text"] == "Hallo Welt"
    call = fake_client.transcriptions.calls[0]
    assert call["file"] == ("speech.wav", b"wave")
    assert call["model"] == "gpt-4o-transcribe"
    assert call["language"] == "de"


async def test_transcribe_text_format_preserves_string_response() -> None:
    fake_client = FakeClient(transcription="plain transcript")
    service = SpeechToText(client=cast(AsyncOpenAI, fake_client))

    response = await service.transcribe(
        b"wave",
        response_format=SpeechToTextFormat.TEXT,
    )

    assert response.text == "plain transcript"
    assert response.raw == "plain transcript"


async def test_transcribe_accepts_config_and_constructor_defaults() -> None:
    fake_client = FakeClient(transcription="plain transcript")
    config = SpeechToTextConfig(response_format=SpeechToTextFormat.TEXT)
    service = SpeechToText(
        client=cast(AsyncOpenAI, fake_client),
        response_format=SpeechToTextFormat.TEXT,
    )

    default_response = await service.transcribe(b"first")
    config_response = await service.transcribe(b"second", config=config)

    assert default_response.response_format == SpeechToTextFormat.TEXT
    assert config_response.response_format == SpeechToTextFormat.TEXT


async def test_transcribe_rejects_config_with_flat_parameters() -> None:
    service = SpeechToText(client=cast(AsyncOpenAI, FakeClient()))

    with pytest.raises(ValueError, match="either 'config' or flat parameters"):
        await cast(Any, service).transcribe(
            b"wave",
            language="de",
            config=SpeechToTextConfig(),
        )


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
    service = SpeechToText(client=cast(AsyncOpenAI, FakeClient()))

    with pytest.raises(ValueError, match=message):
        await service.transcribe(audio, filename=filename)


async def test_transcribe_rejects_invalid_paths(tmp_path: Path) -> None:
    async with SpeechToText(api_key="local") as service:
        with pytest.raises(ValueError, match="does not exist"):
            await service.transcribe(tmp_path / "missing.wav")
        with pytest.raises(ValueError, match="not a file"):
            await service.transcribe(str(tmp_path))


async def test_generate_returns_audio_and_content_type() -> None:
    fake_client = FakeClient(speech=SimpleNamespace(content=b"generated-audio"))
    service = TextToSpeech(client=cast(AsyncOpenAI, fake_client))

    response = await service.generate(
        "Hallo",
        model=TextToSpeechModel.GPT_4O_MINI_TTS,
        voice=TextToSpeechVoice.CEDAR,
        response_format=TextToSpeechFormat.WAV,
        speed=1.25,
    )

    assert response.audio == b"generated-audio"
    assert response.content_type == "audio/wav"
    call = fake_client.speech.calls[0]
    assert call["input"] == "Hallo"
    assert call["response_format"] == "wav"
    assert call["speed"] == 1.25
    assert call["instructions"] is omit


async def test_generate_passes_instructions_and_omits_default_speed() -> None:
    fake_client = FakeClient(speech=SimpleNamespace(content=b"generated-audio"))
    service = TextToSpeech(client=cast(AsyncOpenAI, fake_client))

    await service.generate("Hallo", instructions="Calm")

    call = fake_client.speech.calls[0]
    assert call["instructions"] == "Calm"
    assert call["speed"] is omit


async def test_generate_uses_constructor_defaults() -> None:
    fake_client = FakeClient(speech=SimpleNamespace(content=b"generated-audio"))
    service = TextToSpeech(
        client=cast(AsyncOpenAI, fake_client),
        response_format=TextToSpeechFormat.WAV,
    )

    response = await service.generate("Hallo")

    assert response.content_type == "audio/wav"


async def test_generate_uses_builtin_defaults() -> None:
    fake_client = FakeClient(speech=SimpleNamespace(content=b"generated-audio"))
    service = TextToSpeech(client=cast(AsyncOpenAI, fake_client))

    response = await service.generate("Hallo")

    assert response.model == TextToSpeechModel.GPT_4O_MINI_TTS
    assert response.voice == TextToSpeechVoice.MARIN
    assert response.response_format == TextToSpeechFormat.MP3


async def test_generate_rejects_config_with_flat_parameters() -> None:
    service = TextToSpeech(client=cast(AsyncOpenAI, FakeClient()))

    with pytest.raises(ValueError, match="either 'config' or flat parameters"):
        await cast(Any, service).generate(
            "Hallo",
            voice=TextToSpeechVoice.CEDAR,
            config=TextToSpeechConfig(),
        )


async def test_generate_rejects_blank_text() -> None:
    service = TextToSpeech(client=cast(AsyncOpenAI, FakeClient()))

    with pytest.raises(ValueError, match="text must not be blank"):
        await service.generate("   ", config=TextToSpeechConfig())


async def test_generate_rejects_text_over_max_length() -> None:
    service = TextToSpeech(client=cast(AsyncOpenAI, FakeClient()))

    with pytest.raises(ValueError, match="must not exceed 4096 characters"):
        await service.generate("x" * 4097, config=TextToSpeechConfig())


@pytest.mark.parametrize(
    ("response_format", "content_type"),
    [
        (TextToSpeechFormat.MP3, "audio/mpeg"),
        (TextToSpeechFormat.OPUS, "audio/opus"),
        (TextToSpeechFormat.AAC, "audio/aac"),
        (TextToSpeechFormat.FLAC, "audio/flac"),
        (TextToSpeechFormat.WAV, "audio/wav"),
        (TextToSpeechFormat.PCM, "audio/pcm"),
    ],
)
async def test_generate_maps_every_format_to_content_type(
    response_format: TextToSpeechFormat,
    content_type: str,
) -> None:
    fake_client = FakeClient(speech=SimpleNamespace(content=b"audio"))
    service = TextToSpeech(client=cast(AsyncOpenAI, fake_client))

    response = await service.generate(
        "Hallo", config=TextToSpeechConfig(response_format=response_format)
    )

    assert response.content_type == content_type


def test_api_key_and_injected_client_are_mutually_exclusive() -> None:
    fake_client = FakeClient()

    with pytest.raises(ValueError, match="either 'api_key' or 'client'"):
        SpeechToText(
            api_key="explicit-key",
            client=cast(AsyncOpenAI, fake_client),
        )


async def test_owned_client_is_closed_by_context_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeClient()

    def create_client(*, api_key: str) -> AsyncOpenAI:
        assert api_key == "explicit-key"
        return cast(AsyncOpenAI, fake_client)

    monkeypatch.setattr("vocalbin.openai._shared.AsyncOpenAI", create_client)

    async with SpeechToText(api_key="explicit-key") as service:
        assert service.client is fake_client

    assert fake_client.closed


async def test_injected_client_is_not_closed() -> None:
    fake_client = FakeClient()
    service = SpeechToText(client=cast(AsyncOpenAI, fake_client))

    await service.aclose()

    assert fake_client.closed is False


async def test_transcribe_preserves_constructor_defaults_with_overrides() -> None:
    client = FakeClient(transcription=Transcription(text="Hallo"))
    service = SpeechToText(
        client=cast(Any, client),
        model="whisper-1",
        response_format=SpeechToTextFormat.VERBOSE_JSON,
        language="de",
    )
    await service.transcribe(b"audio", prompt="vocalbin")
    call = client.transcriptions.calls[0]
    assert call["model"] == "whisper-1"
    assert call["response_format"] == "verbose_json"
    assert call["language"] == "de"
    assert call["prompt"] == "vocalbin"
    assert service.default_config.prompt is None


async def test_generate_preserves_constructor_defaults_with_overrides() -> None:
    client = FakeClient(speech=SimpleNamespace(content=b"audio"))
    service = TextToSpeech(
        client=cast(Any, client),
        model="tts-1",
        voice="alloy",
        response_format=TextToSpeechFormat.WAV,
    )
    response = await service.generate("Hallo", speed=1.2)
    assert response.model == "tts-1"
    assert response.voice == "alloy"
    assert response.content_type == "audio/wav"
    assert client.speech.calls[0]["speed"] == 1.2
    assert service.default_config.speed is None
    replacement = await service.generate("Hallo", config=TextToSpeechConfig())
    assert replacement.voice == "marin"


async def test_generate_can_reset_instructions_without_changing_defaults() -> None:
    from vocalbin import RESET

    client = FakeClient(speech=SimpleNamespace(content=b"audio"))
    service = TextToSpeech(client=cast(Any, client), instructions="Calm", speed=1.2)
    await service.generate("Hallo", instructions=None)
    assert client.speech.calls[-1]["instructions"] == "Calm"
    await service.generate("Hallo", model="tts-1", voice="alloy", instructions=RESET)
    assert client.speech.calls[-1]["instructions"] is omit
    assert client.speech.calls[-1]["speed"] == 1.2
    assert service.default_config.instructions == "Calm"


async def test_transcribe_can_reset_language_and_list_options() -> None:
    from vocalbin import RESET

    client = FakeClient(transcription=Transcription(text="Hallo"))
    service = SpeechToText(
        client=cast(Any, client), language="de", include=["logprobs"]
    )
    await service.transcribe(b"audio", language=RESET, include=RESET)
    assert "language" not in client.transcriptions.calls[-1]
    assert "include" not in client.transcriptions.calls[-1]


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
        response = await SpeechToText(client=client).transcribe(
            str(path),
            config=SpeechToTextConfig(
                model="whisper-1",
                response_format=SpeechToTextFormat.VERBOSE_JSON,
                timestamp_granularities=["word", "segment"],
                language="de",
                chunking_strategy={"type": "server_vad"},
                extra_body={"language": "fr"},
            ),
        )

    assert response.text == "hello"
    assert response.raw["duration"] == 1.0
    assert attempts == 2
    assert sum(reads) == len(audio) + 64 * 1024
    assert len(files) == 1 and files[0].closed


async def test_openai_path_upload_keeps_plain_text_response(tmp_path: Path) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert b'name="response_format"\r\n\r\ntext\r\n' in request.content
        return httpx2.Response(200, text="plain transcript")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        service = SpeechToText(client=AsyncOpenAI(api_key="local", http_client=http))
        result = await service.transcribe(path, response_format=SpeechToTextFormat.TEXT)

    assert result.text == result.raw == "plain transcript"


@pytest.mark.parametrize("fail_open", [False, True])
async def test_openai_path_upload_closes_file_when_open_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_open: bool
) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")
    opening = threading.Event()
    release = threading.Event()
    files: list[io.FileIO] = []

    def open_file(path: Path, mode: str) -> io.FileIO:
        opening.set()
        assert release.wait(timeout=5)
        if fail_open:
            raise OSError("open failed")
        file = io.FileIO(path, mode)
        files.append(file)
        return file

    async with SpeechToText(api_key="local") as service:
        monkeypatch.setattr(Path, "open", open_file)
        task = asyncio.create_task(service.transcribe(path))
        try:
            assert await asyncio.to_thread(opening.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    if not fail_open:
        assert len(files) == 1 and files[0].closed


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
        service = SpeechToText(client=AsyncOpenAI(api_key="local", http_client=http))
        monkeypatch.setattr(Path, "open", open_file)
        task = asyncio.create_task(service.transcribe(path))
        async with asyncio.timeout(5):
            await sending.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert len(files) == 1 and files[0].closed
