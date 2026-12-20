import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError

from vocalbin import (
    AudioFormat,
    Container,
    Encoding,
    SpeechToTextError,
    TextToSpeechError,
    ports,
)
from vocalbin.elevenlabs import (
    Client,
    OutputFormat,
    SpeechToTextConfig,
    SpeechToTextOptions,
    TextToSpeech,
    TextToSpeechConfig,
    TextToSpeechOptions,
)


def http_client(
    handle: Callable[[httpx2.Request], httpx2.Response],
) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


async def test_credentials_and_client_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "from-env")
    async with Client() as env, Client("explicit") as explicit:
        assert env.http.headers["xi-api-key"] == "from-env"
        assert explicit.http.headers["xi-api-key"] == "explicit"
    assert env.http.is_closed and explicit.http.is_closed
    async with httpx2.AsyncClient() as http:
        with pytest.raises(ValueError, match="either"):
            Client("explicit", http_client=http)
        async with Client(http_client=http):
            pass
        assert not http.is_closed


def test_handles_implement_the_speech_ports() -> None:
    client = Client("key")

    assert isinstance(client.tts(voice_id="voice"), ports.TextToSpeech)
    assert isinstance(client.stt(), ports.SpeechToText)


@pytest.mark.parametrize(
    ("options", "config"),
    [
        (TextToSpeechOptions, TextToSpeechConfig),
        (SpeechToTextOptions, SpeechToTextConfig),
    ],
)
def test_option_keywords_mirror_the_validated_config(options: Any, config: Any) -> None:
    assert set(options.__annotations__) == set(config.model_fields)


def test_text_to_speech_requires_a_valid_voice() -> None:
    client = Client("key")

    with pytest.raises(ValidationError, match="voice_id"):
        client.tts()
    with pytest.raises(ValidationError, match="voice_id"):
        client.tts(voice_id="../bad")
    with pytest.raises(ValidationError, match="output_format"):
        client.tts(voice_id="voice", output_format="not a format")


@pytest.mark.parametrize(
    ("output_format", "audio_format"),
    [
        (OutputFormat.MP3_44100_128, AudioFormat(Encoding.MP3, 44100)),
        (OutputFormat.PCM_16000, AudioFormat(Encoding.PCM_S16LE, 16000)),
        (OutputFormat.ULAW_8000, AudioFormat(Encoding.MULAW, 8000)),
        ("alaw_8000", AudioFormat(Encoding.ALAW, 8000)),
        ("opus_48000_64", AudioFormat(Encoding.OPUS, 48000)),
        ("wav_44100", AudioFormat(Encoding.PCM_S16LE, 44100, container=Container.WAV)),
        ("future", AudioFormat("future")),
    ],
)
def test_output_formats_describe_their_audio(
    output_format: str, audio_format: AudioFormat
) -> None:
    config = TextToSpeechConfig(voice_id="voice", output_format=output_format)

    assert config.audio_format == audio_format


async def test_wav_is_described_for_generate_and_rejected_for_streaming() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.params["output_format"] == "wav_24000"
        assert request.url.path == "/v1/text-to-speech/voice"
        return httpx2.Response(200, content=b"RIFF")

    async with http_client(handle) as http:
        tts = Client(http_client=http).tts(voice_id="voice", output_format="wav_24000")
        audio = await tts.generate("Hi")
        with pytest.raises(ValueError, match="streaming does not support WAV"):
            tts.stream("Hi")

    assert audio.data == b"RIFF"
    assert audio.content_type == "audio/wav"
    assert audio.format.container is Container.WAV


async def test_generate() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert str(request.url) == (
            "https://api.elevenlabs.io/v1/text-to-speech/custom?output_format=pcm_16000"
        )
        assert json.loads(request.content) == {
            "model_id": "eleven_flash_v2_5",
            "text": "Hi",
        }
        return httpx2.Response(200, content=b"pcm")

    async with http_client(handle) as http:
        tts = Client(http_client=http).tts(voice_id="default")
        audio = await tts.generate(
            "Hi",
            voice_id="custom",
            model="eleven_flash_v2_5",
            output_format=OutputFormat.PCM_16000,
        )
        assert audio.data == b"pcm" and audio.content_type == "audio/pcm"
        assert audio.format == AudioFormat(Encoding.PCM_S16LE, 16000)
        assert tts.options == TextToSpeechConfig(voice_id="default")
        assert tts.with_options(model="eleven_v3").options.model == "eleven_v3"
        with pytest.raises(ValueError, match="blank"):
            await tts.generate(" ")


class AudioChunks(httpx2.AsyncByteStream):
    closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        yield b"last"

    async def aclose(self) -> None:
        self.closed = True


@asynccontextmanager
async def streaming_tts(audio: AudioChunks) -> AsyncIterator[TextToSpeech]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/text-to-speech/voice/stream"
        assert request.url.params["output_format"] == "mp3_44100_128"
        return httpx2.Response(200, stream=audio)

    async with http_client(handle) as http:
        yield Client(http_client=http).tts(voice_id="voice")


async def test_stream() -> None:
    audio = AudioChunks()

    async with streaming_tts(audio) as tts:
        async with tts.stream("hello") as speech:
            assert speech.format == AudioFormat(Encoding.MP3, 44100)
            assert await anext(speech) == b"first" and not audio.closed
            assert [chunk async for chunk in speech] == [b"last"]
        assert audio.closed
        with pytest.raises(ValueError, match="blank"):
            tts.stream(" ")


async def test_stream_closes_the_response_on_early_exit() -> None:
    audio = AudioChunks()

    async with streaming_tts(audio) as tts:
        async with tts.stream("hello") as speech:
            assert await anext(speech) == b"first" and not audio.closed
        assert audio.closed


@pytest.mark.parametrize("language_code", [None, "de"])
async def test_transcribe(language_code: str | None, tmp_path: Path) -> None:
    raw = {"text": "Hallo", "words": [{"text": "Hallo"}], "language_code": "deu"}
    filenames: list[str | None] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.elevenlabs.io/v1/speech-to-text"
        header = f"Content-Type: {request.headers['content-type']}\r\n\r\n"
        form = BytesParser(policy=policy.default).parsebytes(
            header.encode() + request.content
        )
        parts = {
            p.get_param("name", header="content-disposition"): p
            for p in form.iter_parts()
        }
        filenames.append(parts["file"].get_filename())
        assert parts["file"].get_payload(decode=True) == b"audio"
        assert parts["model_id"].get_content() == "scribe_v2"
        if language_code:
            assert parts["language_code"].get_content() == "de"
        else:
            assert "language_code" not in parts
        return httpx2.Response(200, json=raw)

    recording = tmp_path / "recording.mp3"
    recording.write_bytes(b"audio")
    async with http_client(handle) as http:
        stt = Client(http_client=http).stt(language_code=language_code)
        result = await stt.transcribe(b"audio", filename="hello.mp3")
        assert result.text == "Hallo" and result.raw == raw
        await stt.transcribe(b"audio")
        await stt.transcribe(recording)
        await stt.transcribe(str(recording), filename="named.mp3")
        with pytest.raises(ValueError, match="empty"):
            await stt.transcribe(b"")
        assert stt.with_options(model="scribe_v1").options.model == "scribe_v1"

    assert filenames == ["hello.mp3", "audio", "recording.mp3", "named.mp3"]


@pytest.mark.parametrize(
    ("body", "message", "error_code"),
    [
        (
            {"detail": {"status": "quota_exceeded", "message": "No credits"}},
            "No credits",
            "quota_exceeded",
        ),
        ({"detail": "quota"}, "quota", None),
        ({"detail": ["unexpected"]}, "HTTP 429", None),
        (["unexpected"], "HTTP 429", None),
    ],
)
async def test_provider_errors(body: Any, message: str, error_code: str | None) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, json=body, headers={"request-id": "req-3"})

    async with http_client(handle) as http:
        client = Client(http_client=http)
        tts = client.tts(voice_id="voice")
        with pytest.raises(TextToSpeechError, match=message) as streamed:
            await anext(tts.stream("hello"))
        with pytest.raises(TextToSpeechError, match=message) as generated:
            await tts.generate("hello")
        with pytest.raises(SpeechToTextError, match=message) as transcribed:
            await client.stt().transcribe(b"audio")

    for raised in (streamed, generated, transcribed):
        assert raised.value.provider == "elevenlabs"
        assert raised.value.status_code == 429
        assert raised.value.error_code == error_code
        assert raised.value.request_id == "req-3"
        assert isinstance(raised.value.__cause__, httpx2.HTTPStatusError)


async def test_non_json_and_transport_errors() -> None:
    def unreadable(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, content=b"bad gateway")

    def offline(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("")

    async with http_client(unreadable) as http:
        with pytest.raises(TextToSpeechError, match="HTTP 502"):
            await Client(http_client=http).tts(voice_id="voice").generate("hello")
    async with http_client(offline) as http:
        with pytest.raises(SpeechToTextError, match="ConnectError") as raised:
            await Client(http_client=http).stt().transcribe(b"audio")
    assert raised.value.status_code is None
