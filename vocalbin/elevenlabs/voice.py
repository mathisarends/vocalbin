from collections.abc import AsyncGenerator, AsyncIterable
from typing import Self, TypedDict, Unpack

import httpx2
from pydantic import BaseModel, ConfigDict, Field, field_validator

from vocalbin import ports
from vocalbin.audio import AudioFormat, Container, Encoding
from vocalbin.elevenlabs.connection import Connection
from vocalbin.elevenlabs.errors import translate_errors
from vocalbin.options import change_voice, derive
from vocalbin.streams import Speech
from vocalbin.text import collect_text, reject_unspeakable

_URL = "https://api.elevenlabs.io/v1/text-to-speech"
_BITS_PER_KILOBIT = 1000
_CODECS: dict[str, str] = {
    Encoding.PCM_S16LE: "pcm",
    Encoding.MULAW: "ulaw",
    Encoding.ALAW: "alaw",
    Encoding.MP3: "mp3",
    Encoding.OPUS: "opus",
}
_DEFAULT_RATES: dict[str, tuple[int, int | None]] = {
    Encoding.PCM_S16LE: (24000, None),
    Encoding.MULAW: (8000, None),
    Encoding.ALAW: (8000, None),
    Encoding.MP3: (44100, 128000),
    Encoding.OPUS: (48000, 128000),
}


class VoiceOptions(TypedDict, total=False):
    model: str
    format: AudioFormat


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    model: str = Field(default="eleven_multilingual_v2", min_length=1)
    format: AudioFormat = AudioFormat(Encoding.PCM_S16LE, 24000)

    @field_validator("format")
    @classmethod
    def format_must_be_supported(cls, value: AudioFormat) -> AudioFormat:
        if value.encoding not in _CODECS:
            raise ValueError(f"ElevenLabs speaks {', '.join(_CODECS)}")
        can_be_wav = value.encoding == Encoding.PCM_S16LE
        if value.container not in ((None, Container.WAV) if can_be_wav else (None,)):
            raise ValueError(
                f"ElevenLabs does not wrap {value.encoding} in '{value.container}'"
            )
        sample_rate, bit_rate = _DEFAULT_RATES[value.encoding]
        if value.bit_rate is not None and bit_rate is None:
            raise ValueError(f"ElevenLabs takes no bit_rate for {value.encoding}")
        if value.channels != 1:
            raise ValueError("ElevenLabs speaks in mono only")
        return AudioFormat(
            value.encoding,
            value.sample_rate or sample_rate,
            container=value.container,
            bit_rate=value.bit_rate or bit_rate,
        )

    @property
    def can_be_streamed(self) -> bool:
        return self.format.container is None

    @property
    def output_format(self) -> str:
        codec = _CODECS[self.format.encoding] if self.can_be_streamed else "wav"
        name = f"{codec}_{self.format.sample_rate}"
        if self.format.bit_rate is None:
            return name
        return f"{name}_{self.format.bit_rate // _BITS_PER_KILOBIT}"


class Voice(ports.Voice):
    def __init__(
        self,
        voice: str,
        *,
        api_key: str | None = None,
        http: httpx2.AsyncClient | None = None,
        **options: Unpack[VoiceOptions],
    ) -> None:
        self._config = VoiceConfig(voice=voice, **options)
        self._connection = Connection.open(api_key, http)

    @property
    def options(self) -> VoiceConfig:
        return self._config

    @property
    def http(self) -> httpx2.AsyncClient:
        return self._connection.http

    def with_options(
        self, voice: str | None = None, **options: Unpack[VoiceOptions]
    ) -> Self:
        return derive(
            self,
            {
                "_config": change_voice(self._config, voice, options),
                "_connection": self._connection.borrow(),
            },
        )

    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        reject_unspeakable(text)
        return Speech(self._synthesize(text), self._config.format)

    async def warm_up(self) -> None:
        return None

    async def aclose(self) -> None:
        await self._connection.aclose()

    async def _synthesize(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        complete_text = await collect_text(text)
        url = f"{_URL}/{self._config.voice}"
        request = self.http.build_request(
            "POST",
            f"{url}/stream" if self._config.can_be_streamed else url,
            params={"output_format": self._config.output_format},
            json={"model_id": self._config.model, "text": complete_text},
        )
        with translate_errors():
            response = await self.http.send(request, stream=True)
            try:
                if response.is_error:
                    await response.aread()
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    yield chunk
            finally:
                await response.aclose()
