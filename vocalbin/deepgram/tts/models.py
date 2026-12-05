from enum import StrEnum
from typing import Any, Literal, Self, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from vocalbin.audio import AudioFormat, Container, Encoding

type FlushMode = Literal["end", "first_chunk", "chunk"]


class TextToSpeechModel(StrEnum):
    AURA_2_AMALTHEA_EN = "aura-2-amalthea-en"
    AURA_2_ANDROMEDA_EN = "aura-2-andromeda-en"
    AURA_2_APOLLO_EN = "aura-2-apollo-en"
    AURA_2_ARCAS_EN = "aura-2-arcas-en"
    AURA_2_ARIES_EN = "aura-2-aries-en"
    AURA_2_ASTERIA_EN = "aura-2-asteria-en"
    AURA_2_ATHENA_EN = "aura-2-athena-en"
    AURA_2_ATLAS_EN = "aura-2-atlas-en"
    AURA_2_AURORA_EN = "aura-2-aurora-en"
    AURA_2_CALLISTA_EN = "aura-2-callista-en"
    AURA_2_CORA_EN = "aura-2-cora-en"
    AURA_2_CORDELIA_EN = "aura-2-cordelia-en"
    AURA_2_DELIA_EN = "aura-2-delia-en"
    AURA_2_DRACO_EN = "aura-2-draco-en"
    AURA_2_ELECTRA_EN = "aura-2-electra-en"
    AURA_2_HARMONIA_EN = "aura-2-harmonia-en"
    AURA_2_HELENA_EN = "aura-2-helena-en"
    AURA_2_HERA_EN = "aura-2-hera-en"
    AURA_2_HERMES_EN = "aura-2-hermes-en"
    AURA_2_HYPERION_EN = "aura-2-hyperion-en"
    AURA_2_IRIS_EN = "aura-2-iris-en"
    AURA_2_JANUS_EN = "aura-2-janus-en"
    AURA_2_JUNO_EN = "aura-2-juno-en"
    AURA_2_JUPITER_EN = "aura-2-jupiter-en"
    AURA_2_LUNA_EN = "aura-2-luna-en"
    AURA_2_MARS_EN = "aura-2-mars-en"
    AURA_2_MINERVA_EN = "aura-2-minerva-en"
    AURA_2_NEPTUNE_EN = "aura-2-neptune-en"
    AURA_2_ODYSSEUS_EN = "aura-2-odysseus-en"
    AURA_2_OPHELIA_EN = "aura-2-ophelia-en"
    AURA_2_ORION_EN = "aura-2-orion-en"
    AURA_2_ORPHEUS_EN = "aura-2-orpheus-en"
    AURA_2_PANDORA_EN = "aura-2-pandora-en"
    AURA_2_PHOEBE_EN = "aura-2-phoebe-en"
    AURA_2_PLUTO_EN = "aura-2-pluto-en"
    AURA_2_SATURN_EN = "aura-2-saturn-en"
    AURA_2_SELENE_EN = "aura-2-selene-en"
    AURA_2_THALIA_EN = "aura-2-thalia-en"
    AURA_2_THEIA_EN = "aura-2-theia-en"
    AURA_2_VESTA_EN = "aura-2-vesta-en"
    AURA_2_ZEUS_EN = "aura-2-zeus-en"
    AURA_2_ALVARO_ES = "aura-2-alvaro-es"
    AURA_2_AQUILA_ES = "aura-2-aquila-es"
    AURA_2_CARINA_ES = "aura-2-carina-es"
    AURA_2_CELESTE_ES = "aura-2-celeste-es"
    AURA_2_DIANA_ES = "aura-2-diana-es"
    AURA_2_ESTRELLA_ES = "aura-2-estrella-es"
    AURA_2_JAVIER_ES = "aura-2-javier-es"
    AURA_2_NESTOR_ES = "aura-2-nestor-es"
    AURA_2_SELENA_ES = "aura-2-selena-es"
    AURA_2_SIRIO_ES = "aura-2-sirio-es"


class AudioEncoding(StrEnum):
    LINEAR16 = "linear16"
    MULAW = "mulaw"
    ALAW = "alaw"
    MP3 = "mp3"
    OPUS = "opus"
    FLAC = "flac"
    AAC = "aac"


class AudioContainer(StrEnum):
    NONE = "none"
    WAV = "wav"
    OGG = "ogg"


_BIT_RATE_ENCODINGS = {AudioEncoding.MP3, AudioEncoding.AAC, AudioEncoding.OPUS}
_WAV_ENCODINGS = {AudioEncoding.LINEAR16, AudioEncoding.MULAW, AudioEncoding.ALAW}

_SAMPLE_RATES = {
    AudioEncoding.LINEAR16: {8000, 16000, 24000, 32000, 48000},
    AudioEncoding.MULAW: {8000, 16000},
    AudioEncoding.ALAW: {8000, 16000},
    AudioEncoding.FLAC: {8000, 16000, 22050, 32000, 48000},
}
_DEFAULT_SAMPLE_RATES = {
    AudioEncoding.LINEAR16: 24000,
    AudioEncoding.MULAW: 8000,
    AudioEncoding.ALAW: 8000,
    AudioEncoding.FLAC: 48000,
}

# Deepgram does not accept a sample rate for these codecs and documents these.
_FIXED_SAMPLE_RATES = {
    AudioEncoding.MP3: 22050,
    AudioEncoding.AAC: 22050,
    AudioEncoding.OPUS: 48000,
}

_ENCODINGS = {
    AudioEncoding.LINEAR16: Encoding.PCM_S16LE,
    AudioEncoding.MULAW: Encoding.MULAW,
    AudioEncoding.ALAW: Encoding.ALAW,
    AudioEncoding.MP3: Encoding.MP3,
    AudioEncoding.OPUS: Encoding.OPUS,
    AudioEncoding.FLAC: Encoding.FLAC,
    AudioEncoding.AAC: Encoding.AAC,
}


class TextToSpeechOptions(TypedDict, total=False):
    model: TextToSpeechModel | str
    encoding: AudioEncoding
    container: AudioContainer | None
    sample_rate: int | None
    bit_rate: int | None
    flush_on: FlushMode
    speed: float | None
    expressivity: int | None
    normalize_volume: bool | None


class TextToSpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: TextToSpeechModel | str = TextToSpeechModel.AURA_2_THALIA_EN
    encoding: AudioEncoding = AudioEncoding.LINEAR16
    container: AudioContainer | None = None
    sample_rate: int | None = Field(default=None, gt=0, validate_default=True)
    bit_rate: int | None = Field(default=None, gt=0)
    flush_on: FlushMode = "end"
    speed: float | None = Field(default=None, ge=0.5, le=1.5, multiple_of=0.05)
    expressivity: int | None = Field(default=None, ge=-2, le=2)
    normalize_volume: bool | None = None

    @field_validator("sample_rate")
    @classmethod
    def default_sample_rate(cls, value: int | None, info: ValidationInfo) -> int | None:
        if value is not None:
            return value
        encoding = info.data.get("encoding")
        return _DEFAULT_SAMPLE_RATES.get(encoding) if encoding is not None else None

    @model_validator(mode="after")
    def encoding_must_support_options(self) -> Self:
        if self.bit_rate is not None and self.encoding not in _BIT_RATE_ENCODINGS:
            raise ValueError(f"bit_rate is not supported by encoding {self.encoding}")
        if self.container == AudioContainer.WAV and self.encoding not in _WAV_ENCODINGS:
            raise ValueError(
                f"container 'wav' is not supported by encoding {self.encoding}"
            )
        if self.container == AudioContainer.OGG and self.encoding != AudioEncoding.OPUS:
            raise ValueError("container 'ogg' requires encoding 'opus'")
        if self.container is not None and self.encoding in {
            AudioEncoding.MP3,
            AudioEncoding.FLAC,
            AudioEncoding.AAC,
        }:
            raise ValueError(f"container is not supported by encoding {self.encoding}")
        if (
            self.container == AudioContainer.NONE
            and self.encoding == AudioEncoding.OPUS
        ):
            raise ValueError("encoding opus requires container ogg")
        if self.sample_rate is not None:
            rates = _SAMPLE_RATES.get(self.encoding, set())
            if self.is_flux and self.encoding == AudioEncoding.LINEAR16:
                rates = rates | {44100}
            if self.sample_rate not in rates:
                raise ValueError(
                    f"sample_rate is not supported by encoding {self.encoding}"
                )
        if self.bit_rate is not None:
            if self.encoding == AudioEncoding.MP3 and self.bit_rate not in {
                32000,
                48000,
            }:
                raise ValueError("mp3 bit_rate must be 32000 or 48000")
            if (
                self.encoding == AudioEncoding.OPUS
                and not 4000 <= self.bit_rate <= 650000
            ):
                raise ValueError("opus bit_rate must be between 4000 and 650000")
            if (
                self.encoding == AudioEncoding.AAC
                and not 4000 <= self.bit_rate <= 192000
            ):
                raise ValueError("aac bit_rate must be between 4000 and 192000")
        return self

    @model_validator(mode="after")
    def flux_options_require_flux_model(self) -> Self:
        if not self.is_flux and any(
            value is not None
            for value in (self.speed, self.expressivity, self.normalize_volume)
        ):
            raise ValueError(
                "speed, expressivity and normalize_volume require Flux TTS"
            )
        return self

    @property
    def is_flux(self) -> bool:
        return self.model.startswith("flux-")

    @property
    def audio_format(self) -> AudioFormat:
        """The audio generate() returns, including the container Deepgram adds."""
        container: Container | None = None
        if self.container is None:
            if self.encoding in _WAV_ENCODINGS:
                container = Container.WAV
            elif self.encoding == AudioEncoding.OPUS:
                container = Container.OGG
        elif self.container != AudioContainer.NONE:
            container = Container(self.container)
        return AudioFormat(
            _ENCODINGS[self.encoding],
            self.sample_rate or _FIXED_SAMPLE_RATES.get(self.encoding),
            container=container,
        )

    @property
    def stream_format(self) -> AudioFormat:
        """The headerless audio stream() and session() yield."""
        return AudioFormat(_ENCODINGS[self.encoding], self.sample_rate)

    def request_params(self) -> dict[str, Any]:
        return self.model_dump(exclude={"flush_on"}, exclude_none=True, mode="json")

    def socket_params(self) -> dict[str, Any]:
        params = self.model_dump(
            include={
                "model",
                "encoding",
                "sample_rate",
                "speed",
                "expressivity",
                "normalize_volume",
            },
            exclude_none=True,
            mode="json",
        )
        if self.sample_rate is not None:
            params["sample_rate"] = str(self.sample_rate)
        if self.normalize_volume is not None:
            params["normalize_volume"] = "true" if self.normalize_volume else "false"
        return params
