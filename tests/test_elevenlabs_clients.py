import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from email import policy
from email.parser import BytesParser

import httpx2
import pytest
from pydantic import ValidationError

from vocalbin.elevenlabs import (
    OutputFormat,
    SpeechToText,
    SpeechToTextConfig,
    TextToSpeech,
    TextToSpeechConfig,
)


async def test_credentials_and_client_ownership(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "from-env")
    async with SpeechToText() as env, SpeechToText("explicit") as explicit:
        assert env.client.headers["xi-api-key"] == "from-env"
        assert explicit.client.headers["xi-api-key"] == "explicit"
    assert env.client.is_closed and explicit.client.is_closed
    async with httpx2.AsyncClient() as client:
        with pytest.raises(ValueError, match="either"):
            TextToSpeech("explicit", client=client)
        async with TextToSpeech(client=client) as tts:
            with pytest.raises(ValueError, match="configuration"):
                await tts.generate("hello")
        assert not client.is_closed


async def test_generate():
    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == (
            "https://api.elevenlabs.io/v1/text-to-speech/custom?output_format=pcm_16000"
        )
        assert json.loads(request.content) == {
            "model_id": "eleven_flash_v2_5",
            "text": "Hi",
        }
        return httpx2.Response(
            200, content=b"pcm", headers={"content-type": "audio/pcm"}
        )

    default = TextToSpeechConfig(voice_id="default")
    override = TextToSpeechConfig(
        voice_id="custom",
        model="eleven_flash_v2_5",
        output_format=OutputFormat.PCM_16000,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        tts = TextToSpeech(client=client, config=default)
        result = await tts.generate("Hi", config=override)
        assert result.audio == b"pcm" and result.content_type == "audio/pcm"
        assert result.model == override.model and result.voice_id == "custom"
        assert result.output_format == OutputFormat.PCM_16000
        assert tts.default_config == default
        with pytest.raises(ValueError, match="blank"):
            await tts.generate(" ")
        with pytest.raises(ValidationError):
            TextToSpeechConfig(voice_id="../bad")


class AudioChunks(httpx2.AsyncByteStream):
    closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        yield b"last"

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("early_exit", [False, True])
async def test_stream(early_exit):
    audio = AudioChunks()

    def handle(request):
        assert request.url.path == "/v1/text-to-speech/voice/stream"
        assert request.url.params["output_format"] == "mp3_44100_128"
        return httpx2.Response(200, stream=audio)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        tts = TextToSpeech(client=client, config=TextToSpeechConfig(voice_id="voice"))
        async with aclosing(tts.stream("hello")) as chunks:
            assert await anext(chunks) == b"first" and not audio.closed
            if not early_exit:
                assert [chunk async for chunk in chunks] == [b"last"]
        assert audio.closed


@pytest.mark.parametrize("config", [None, SpeechToTextConfig(language_code="de")])
async def test_transcribe(config):
    raw = {"text": "Hallo", "words": [{"text": "Hallo"}], "language_code": "deu"}

    def handle(request):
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
        assert parts["file"].get_filename() == "hello.mp3"
        assert parts["file"].get_payload(decode=True) == b"audio"
        assert parts["model_id"].get_content() == "scribe_v2"
        if config:
            assert parts["language_code"].get_content() == "de"
        else:
            assert "language_code" not in parts
        return httpx2.Response(200, json=raw)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        stt = SpeechToText(client=client)
        result = await stt.transcribe(b"audio", config=config, filename="hello.mp3")
        assert result.text == "Hallo" and result.raw == raw
        with pytest.raises(ValueError, match="empty"):
            await stt.transcribe(b"")


async def test_provider_errors():
    def handle(request):
        return httpx2.Response(429, json={"detail": "quota"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        tts = TextToSpeech(client=client, config=TextToSpeechConfig(voice_id="voice"))
        with pytest.raises(httpx2.HTTPStatusError) as error:
            await anext(tts.stream("hello"))
        assert error.value.response.json() == {"detail": "quota"}
        with pytest.raises(httpx2.HTTPStatusError):
            await tts.generate("hello")
        with pytest.raises(httpx2.HTTPStatusError):
            await SpeechToText(client=client).transcribe(b"audio")
