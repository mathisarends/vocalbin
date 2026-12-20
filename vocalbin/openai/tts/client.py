from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Self, Unpack

from openai import AsyncOpenAI, omit

from vocalbin import ports
from vocalbin.audio import Audio, AudioFormat, Container, Encoding
from vocalbin.errors import TextToSpeechError
from vocalbin.handles import OptionsHandle
from vocalbin.openai.errors import translate_errors
from vocalbin.openai.tts.models import (
    TextToSpeechConfig,
    TextToSpeechFormat,
    TextToSpeechOptions,
)
from vocalbin.streams import SpeechStream
from vocalbin.text import validate_text

if TYPE_CHECKING:
    from vocalbin.openai.client import Client

_MAX_TEXT_LENGTH = 4096
_PCM_SAMPLE_RATE = 24000

_AUDIO_FORMATS = {
    TextToSpeechFormat.MP3: AudioFormat(Encoding.MP3),
    TextToSpeechFormat.OPUS: AudioFormat(Encoding.OPUS),
    TextToSpeechFormat.AAC: AudioFormat(Encoding.AAC),
    TextToSpeechFormat.FLAC: AudioFormat(Encoding.FLAC),
    TextToSpeechFormat.WAV: AudioFormat(
        Encoding.PCM_S16LE, _PCM_SAMPLE_RATE, container=Container.WAV
    ),
    TextToSpeechFormat.PCM: AudioFormat(Encoding.PCM_S16LE, _PCM_SAMPLE_RATE),
}


class TextToSpeech(OptionsHandle["Client", TextToSpeechConfig], ports.TextToSpeech):
    def __init__(self, client: Client, **options: Unpack[TextToSpeechOptions]) -> None:
        super().__init__(client, TextToSpeechConfig, options)

    def with_options(self, **overrides: Unpack[TextToSpeechOptions]) -> Self:
        return self._derive(overrides)

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        validate_text(text, max_length=_MAX_TEXT_LENGTH)
        with translate_errors(TextToSpeechError):
            result = await _request_speech(self._sdk.audio.speech.create, text, config)
        return Audio(result.content, _AUDIO_FORMATS[config.response_format])

    def stream(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> SpeechStream:
        config = self._resolve(overrides)
        validate_text(text, max_length=_MAX_TEXT_LENGTH)
        return SpeechStream(
            self._stream(text, config), _AUDIO_FORMATS[config.response_format]
        )

    @property
    def _sdk(self) -> AsyncOpenAI:
        return self._client.sdk

    async def _stream(
        self, text: str, config: TextToSpeechConfig
    ) -> AsyncGenerator[bytes]:
        create = self._sdk.audio.speech.with_streaming_response.create
        with translate_errors(TextToSpeechError):
            async with _request_speech(create, text, config) as response:
                async for chunk in response.iter_bytes():
                    yield chunk


def _request_speech[ResponseT](
    create: Callable[..., ResponseT], text: str, config: TextToSpeechConfig
) -> ResponseT:
    return create(
        input=text,
        model=config.model,
        voice=config.voice,
        instructions=config.instructions if config.instructions is not None else omit,
        response_format=config.response_format,
        speed=config.speed if config.speed is not None else omit,
    )
