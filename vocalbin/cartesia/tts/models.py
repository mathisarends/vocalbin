from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal, Required, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vocalbin.audio import AudioFormat, Container, Encoding
from vocalbin.cartesia.generated import Voice
from vocalbin.text import normalize_iso_639_1

if TYPE_CHECKING:
    from cartesia.types import GenerationConfigParam, VoiceSpecifierParam
    from cartesia.types.tts_generate_params import OutputFormat as CartesiaOutputFormat


class TextToSpeechModel(StrEnum):
    SONIC_3_5 = "sonic-3.5"
    SONIC_3 = "sonic-3"
    SONIC_3_5_2026_05_04 = "sonic-3.5-2026-05-04"
    SONIC_3_2026_01_12 = "sonic-3-2026-01-12"
    SONIC_3_2025_10_27 = "sonic-3-2025-10-27"
    SONIC_LATEST = "sonic-latest"


class AudioEncoding(StrEnum):
    PCM_F32LE = "pcm_f32le"
    PCM_S16LE = "pcm_s16le"
    PCM_MULAW = "pcm_mulaw"
    PCM_ALAW = "pcm_alaw"


_ENCODINGS = {
    AudioEncoding.PCM_F32LE: Encoding.PCM_F32LE,
    AudioEncoding.PCM_S16LE: Encoding.PCM_S16LE,
    AudioEncoding.PCM_MULAW: Encoding.MULAW,
    AudioEncoding.PCM_ALAW: Encoding.ALAW,
}

type SampleRate = Literal[8000, 16000, 22050, 24000, 44100, 48000]
type BitRate = Literal[32000, 64000, 96000, 128000, 192000]


class RawOutputFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    container: Literal["raw"] = "raw"
    encoding: AudioEncoding = AudioEncoding.PCM_S16LE
    sample_rate: SampleRate = 24000

    @property
    def audio_format(self) -> AudioFormat:
        return AudioFormat(_ENCODINGS[self.encoding], self.sample_rate)


class WavOutputFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    container: Literal["wav"] = "wav"
    encoding: AudioEncoding = AudioEncoding.PCM_S16LE
    sample_rate: SampleRate = 44100

    @property
    def audio_format(self) -> AudioFormat:
        return AudioFormat(
            _ENCODINGS[self.encoding], self.sample_rate, container=Container.WAV
        )


class Mp3OutputFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    container: Literal["mp3"] = "mp3"
    sample_rate: SampleRate = 44100
    bit_rate: BitRate = 128000

    @property
    def audio_format(self) -> AudioFormat:
        return AudioFormat(Encoding.MP3, self.sample_rate)


type OutputFormat = Annotated[
    RawOutputFormat | WavOutputFormat | Mp3OutputFormat,
    Field(discriminator="container"),
]


class TextToSpeechOptions(TypedDict, total=False):
    voice_id: Voice | str
    model: TextToSpeechModel | str
    output_format: RawOutputFormat | WavOutputFormat | Mp3OutputFormat
    language: str | None
    emotion: str | None
    speed: float | None
    volume: float | None
    pronunciation_dict_id: str | None
    max_buffer_delay_ms: int | None
    timeout_seconds: float | None


class RequestParams(TypedDict, total=False):
    model_id: Required[str]
    voice: Required[VoiceSpecifierParam]
    output_format: Required[CartesiaOutputFormat]
    language: str
    pronunciation_dict_id: str
    generation_config: GenerationConfigParam


class TextToSpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice_id: Voice | str = Field(min_length=1)
    model: TextToSpeechModel | str = TextToSpeechModel.SONIC_3_5
    output_format: OutputFormat = Field(
        default_factory=RawOutputFormat,
        discriminator="container",
    )
    language: str | None = None
    emotion: str | None = None
    speed: float | None = Field(default=None, ge=0.6, le=1.5)
    volume: float | None = Field(default=None, ge=0.5, le=2.0)
    pronunciation_dict_id: str | None = None
    max_buffer_delay_ms: int | None = Field(default=None, ge=0)
    timeout_seconds: float | None = Field(default=None, gt=0)

    @field_validator("voice_id", "pronunciation_dict_id")
    @classmethod
    def identifiers_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("identifier must not be blank")
        return value

    @field_validator("emotion")
    @classmethod
    def emotion_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("emotion must not be blank")
        return value

    @field_validator("language")
    @classmethod
    def language_must_be_iso_639_1(cls, value: str | None) -> str | None:
        return None if value is None else normalize_iso_639_1(value)

    @property
    def audio_format(self) -> AudioFormat:
        return self.output_format.audio_format

    def request_params(self) -> RequestParams:
        params = self.model_dump(
            include={"output_format", "language", "pronunciation_dict_id"},
            exclude_none=True,
            mode="json",
        )
        params["model_id"] = str(self.model)
        params["voice"] = {"mode": "id", "id": str(self.voice_id)}
        generation = self.model_dump(
            include={"emotion", "speed", "volume"}, exclude_none=True
        )
        if generation:
            params["generation_config"] = generation
        return cast(RequestParams, params)
