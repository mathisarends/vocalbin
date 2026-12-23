import json
from collections.abc import AsyncIterator, Callable
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from pydantic import ValidationError

from vocalbin import Audio, AudioFormat, Container, Encoding, ProviderError
from vocalbin.elevenlabs import (
    Transcriber,
    TranscriberConfig,
    TranscriberOptions,
    Voice,
    VoiceConfig,
    VoiceOptions,
)

PCM = AudioFormat(Encoding.PCM_S16LE, 24000)
MP3 = Audio(b"audio", AudioFormat(Encoding.MP3))


def http_client(
    respond: Callable[[httpx2.Request], httpx2.Response],
) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(respond))


async def phrases(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


class AudioChunks(httpx2.AsyncByteStream):
    closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        yield b"last"

    async def aclose(self) -> None:
        self.closed = True


async def test_an_owned_connection_is_closed_and_an_injected_one_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "from-env")
    async with Voice("voice") as voice, Transcriber(api_key="explicit") as transcriber:
        assert voice.http.headers["xi-api-key"] == "from-env"
        assert transcriber.http.headers["xi-api-key"] == "explicit"
        await voice.with_options("other").aclose()
        assert not voice.http.is_closed
    assert voice.http.is_closed and transcriber.http.is_closed

    async with httpx2.AsyncClient() as http:
        with pytest.raises(ValueError, match="either"):
            Voice("voice", api_key="explicit", http=http)
        async with Voice("voice", http=http), Transcriber(http=http):
            pass
        assert not http.is_closed


@pytest.mark.parametrize(
    ("names", "options", "config"),
    [
        pytest.param({"voice"}, VoiceOptions, VoiceConfig, id="voice"),
        pytest.param(set(), TranscriberOptions, TranscriberConfig, id="transcriber"),
    ],
)
def test_option_keywords_mirror_the_validated_config(
    names: set[str], options: Any, config: Any
) -> None:
    assert names | set(options.__annotations__) == set(config.model_fields)


@pytest.mark.parametrize(
    ("requested", "resolved", "output_format"),
    [
        pytest.param(PCM, PCM, "pcm_24000", id="pcm"),
        pytest.param(
            AudioFormat(Encoding.MP3),
            AudioFormat(Encoding.MP3, 44100, bit_rate=128000),
            "mp3_44100_128",
            id="mp3",
        ),
        pytest.param(
            AudioFormat(Encoding.OPUS, 48000, bit_rate=64000),
            AudioFormat(Encoding.OPUS, 48000, bit_rate=64000),
            "opus_48000_64",
            id="opus",
        ),
        pytest.param(
            AudioFormat(Encoding.MULAW),
            AudioFormat(Encoding.MULAW, 8000),
            "ulaw_8000",
            id="mulaw",
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, 44100, container=Container.WAV),
            AudioFormat(Encoding.PCM_S16LE, 44100, container=Container.WAV),
            "wav_44100",
            id="wav",
        ),
    ],
)
def test_formats_become_elevenlabs_output_formats(
    requested: AudioFormat, resolved: AudioFormat, output_format: str
) -> None:
    config = VoiceConfig(voice="voice", format=requested)
    assert config.format == resolved
    assert config.output_format == output_format


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"voice": "../bad"}, id="voice-with-a-path"),
        pytest.param({"model": ""}, id="blank-model"),
        pytest.param({"format": AudioFormat(Encoding.FLAC)}, id="flac"),
        pytest.param(
            {"format": AudioFormat(Encoding.MP3, container=Container.WAV)}, id="mp3-wav"
        ),
        pytest.param(
            {"format": AudioFormat(Encoding.PCM_S16LE, bit_rate=1000)}, id="pcm-bits"
        ),
        pytest.param({"format": AudioFormat(Encoding.MP3, channels=2)}, id="stereo"),
    ],
)
def test_options_elevenlabs_would_refuse_are_rejected_up_front(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        VoiceConfig(**{"voice": "voice", **options})


async def test_speech_is_streamed_as_it_is_synthesized() -> None:
    body = AudioChunks()

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == (
            "https://api.elevenlabs.io/v1/text-to-speech/custom/stream"
            "?output_format=pcm_24000"
        )
        assert json.loads(request.content) == {
            "model_id": "eleven_flash_v2_5",
            "text": "Hello",
        }
        return httpx2.Response(200, stream=body)

    async with http_client(respond) as http:
        voice = Voice("default", http=http, model="eleven_flash_v2_5")
        custom = voice.with_options("custom")
        await custom.warm_up()
        async with custom.speak("Hello") as speech:
            assert speech.format == PCM
            assert await anext(speech) == b"first" and not body.closed
        assert body.closed
        assert await custom.speak(phrases("Hel", "lo")) == Audio(b"firstlast", PCM)

        assert voice.options.voice == "default"
        assert voice.with_options(format=MP3.format).options.voice == "default"
        with pytest.raises(ValueError, match="blank"):
            voice.speak(" ")


async def test_wav_files_come_from_the_endpoint_that_offers_them() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/text-to-speech/voice"
        assert request.url.params["output_format"] == "wav_24000"
        return httpx2.Response(200, content=b"RIFF")

    wav = AudioFormat(Encoding.PCM_S16LE, container=Container.WAV)
    async with http_client(respond) as http:
        audio = await Voice("voice", http=http, format=wav).speak("Hi")

    assert audio.data == b"RIFF"
    assert audio.content_type == "audio/wav"


def form_fields(request: httpx2.Request) -> dict[str, EmailMessage]:
    header = f"Content-Type: {request.headers['content-type']}\r\n\r\n"
    form = BytesParser(policy=policy.default).parsebytes(
        header.encode() + request.content
    )
    parts = cast(list[EmailMessage], list(form.iter_parts()))
    return {
        str(part.get_param("name", header="content-disposition")): part
        for part in parts
    }


async def test_recordings_are_uploaded_with_their_options(tmp_path: Path) -> None:
    raw = {"text": "Hallo", "words": [{"text": "Hallo"}], "language_code": "deu"}
    uploads: list[dict[str, EmailMessage]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "https://api.elevenlabs.io/v1/speech-to-text"
        uploads.append(form_fields(request))
        return httpx2.Response(200, json=raw)

    recording = tmp_path / "call.mp3"
    recording.write_bytes(b"audio")
    pcm = Audio(b"\x00\x01", PCM)
    async with http_client(respond) as http:
        transcriber = Transcriber(http=http)
        transcript = await transcriber.listen(MP3)
        await transcriber.with_options(language="de").listen(recording)
        await transcriber.listen(pcm)
        assert transcriber.options == TranscriberConfig()

    assert transcript.text == "Hallo" and transcript.raw == raw
    from_memory, from_file, from_pcm = uploads
    assert from_memory["model_id"].get_content() == "scribe_v2"
    assert "language_code" not in from_memory
    assert from_file["language_code"].get_content() == "de"
    assert from_file["file"].get_filename() == "call.mp3"
    assert from_file["file"].get_payload(decode=True) == b"audio"
    assert from_pcm["file"].get_payload(decode=True) == pcm.to_wav().data


async def test_empty_and_missing_recordings_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mp3"
    empty.touch()
    async with Transcriber(api_key="key") as transcriber:
        with pytest.raises(ValueError, match="must not be empty"):
            transcriber.listen(Audio(b"", MP3.format))
        with pytest.raises(ValueError, match="is empty"):
            await transcriber.listen(empty)
        with pytest.raises(ValueError, match="does not exist"):
            await transcriber.listen(tmp_path / "missing.mp3")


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
async def test_refused_requests_are_provider_errors(
    body: Any, message: str, error_code: str | None
) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, json=body, headers={"request-id": "req-3"})

    async with http_client(refuse) as http:
        with pytest.raises(ProviderError, match=message) as speaking:
            await Voice("voice", http=http).speak("hello")
        with pytest.raises(ProviderError, match=message) as listening:
            await Transcriber(http=http).listen(MP3)

    for raised in (speaking, listening):
        assert raised.value.provider == "elevenlabs"
        assert raised.value.status_code == 429
        assert raised.value.error_code == error_code
        assert raised.value.request_id == "req-3"
        assert isinstance(raised.value.__cause__, httpx2.HTTPStatusError)


async def test_unreadable_answers_and_lost_connections_are_provider_errors() -> None:
    def unreadable(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, content=b"bad gateway")

    def offline(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("")

    async with http_client(unreadable) as http:
        with pytest.raises(ProviderError, match="HTTP 502"):
            await Voice("voice", http=http).speak("hello")
    async with http_client(offline) as http:
        with pytest.raises(ProviderError, match="ConnectError") as raised:
            await Transcriber(http=http).listen(MP3)
    assert raised.value.status_code is None
