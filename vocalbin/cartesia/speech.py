from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, Required, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vocalbin.audio import AudioFormat, Container, Encoding
from vocalbin.text import normalize_iso_639_1

if TYPE_CHECKING:
    from cartesia.types import GenerationConfigParam, VoiceSpecifierParam
    from cartesia.types.tts_generate_params import OutputFormat

type VoiceModel = Literal[
    "sonic-3.5",
    "sonic-3",
    "sonic-3.5-2026-05-04",
    "sonic-3-2026-01-12",
    "sonic-3-2025-10-27",
    "sonic-latest",
]

_SAMPLE_RATE = 24000
_MP3_SAMPLE_RATE = 44100
_MP3_BIT_RATE = 128000
_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)
_MP3_BIT_RATES = (32000, 64000, 96000, 128000, 192000)
_PCM_ENCODINGS: dict[str, str] = {
    Encoding.PCM_S16LE: "pcm_s16le",
    Encoding.PCM_F32LE: "pcm_f32le",
    Encoding.MULAW: "pcm_mulaw",
    Encoding.ALAW: "pcm_alaw",
}


class VoiceOptions(TypedDict, total=False):
    model: VoiceModel | str
    format: AudioFormat
    language: str | None
    speed: float | None
    volume: float | None
    emotion: str | None
    pronunciation_dict_id: str | None
    max_buffer_delay_ms: int | None
    timeout_seconds: float | None


class RequestParams(TypedDict, total=False):
    model_id: Required[str]
    voice: Required[VoiceSpecifierParam]
    output_format: Required[OutputFormat]
    language: str
    pronunciation_dict_id: str
    generation_config: GenerationConfigParam


class _OutputFormat(TypedDict, total=False):
    container: str
    encoding: str
    sample_rate: int | None
    bit_rate: int | None


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice: str = Field(min_length=1)
    model: VoiceModel | str = "sonic-3.5"
    format: AudioFormat = AudioFormat(Encoding.PCM_S16LE, _SAMPLE_RATE)
    language: str | None = None
    speed: float | None = Field(default=None, ge=0.6, le=1.5)
    volume: float | None = Field(default=None, ge=0.5, le=2.0)
    emotion: str | None = None
    pronunciation_dict_id: str | None = None
    max_buffer_delay_ms: int | None = Field(default=None, ge=0)
    timeout_seconds: float | None = Field(default=None, gt=0)

    @field_validator("voice", "pronunciation_dict_id", "emotion")
    @classmethod
    def names_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("voice, pronunciation_dict_id and emotion need a value")
        return value

    @field_validator("language")
    @classmethod
    def language_must_be_iso_639_1(cls, value: str | None) -> str | None:
        return None if value is None else normalize_iso_639_1(value)

    @field_validator("format")
    @classmethod
    def format_must_be_supported(cls, value: AudioFormat) -> AudioFormat:
        is_mp3 = value.encoding == Encoding.MP3
        if not is_mp3 and value.encoding not in _PCM_ENCODINGS:
            raise ValueError(f"Cartesia speaks mp3, {', '.join(_PCM_ENCODINGS)}")
        if value.container not in ((None,) if is_mp3 else (None, Container.WAV)):
            raise ValueError(
                f"Cartesia does not wrap {value.encoding} in '{value.container}'"
            )
        default_sample_rate = _MP3_SAMPLE_RATE if is_mp3 else _SAMPLE_RATE
        resolved = replace(value, sample_rate=value.sample_rate or default_sample_rate)
        if resolved.sample_rate not in _SAMPLE_RATES:
            raise ValueError(f"Cartesia speaks at {_SAMPLE_RATES} Hz")
        if is_mp3:
            resolved = replace(resolved, bit_rate=value.bit_rate or _MP3_BIT_RATE)
        if resolved.bit_rate not in (_MP3_BIT_RATES if is_mp3 else (None,)):
            raise ValueError(f"bit_rate requires mp3 and one of {_MP3_BIT_RATES}")
        if value.channels != 1:
            raise ValueError("Cartesia speaks in mono only")
        return resolved

    @property
    def fits_the_socket(self) -> bool:
        return self.format.encoding != Encoding.MP3 and self.format.container is None

    def request_params(self) -> RequestParams:
        params: dict[str, Any] = {
            "model_id": self.model,
            "voice": {"mode": "id", "id": str(self.voice)},
            "output_format": self._output_format(),
            **self.model_dump(
                include={"language", "pronunciation_dict_id"}, exclude_none=True
            ),
        }
        generation = self.model_dump(
            include={"emotion", "speed", "volume"}, exclude_none=True
        )
        if generation:
            params["generation_config"] = generation
        return cast(RequestParams, params)

    def _output_format(self) -> _OutputFormat:
        if self.format.encoding == Encoding.MP3:
            return _OutputFormat(
                container="mp3",
                sample_rate=self.format.sample_rate,
                bit_rate=self.format.bit_rate,
            )
        return _OutputFormat(
            container="raw" if self.format.container is None else "wav",
            encoding=_PCM_ENCODINGS[self.format.encoding],
            sample_rate=self.format.sample_rate,
        )
