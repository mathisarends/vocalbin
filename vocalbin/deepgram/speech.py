from dataclasses import dataclass, replace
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

type VoiceName = Literal[
    "aura-2-agathe-fr",
    "aura-2-agustina-es",
    "aura-2-alvaro-es",
    "aura-2-ama-ja",
    "aura-2-amalthea-en",
    "aura-2-andromeda-en",
    "aura-2-antonia-es",
    "aura-2-apollo-en",
    "aura-2-aquila-es",
    "aura-2-arcas-en",
    "aura-2-aries-en",
    "aura-2-asteria-en",
    "aura-2-athena-en",
    "aura-2-atlas-en",
    "aura-2-aurelia-de",
    "aura-2-aurora-en",
    "aura-2-beatrix-nl",
    "aura-2-callista-en",
    "aura-2-carina-es",
    "aura-2-celeste-es",
    "aura-2-cesare-it",
    "aura-2-cinzia-it",
    "aura-2-cora-en",
    "aura-2-cordelia-en",
    "aura-2-cornelia-nl",
    "aura-2-daphne-nl",
    "aura-2-delia-en",
    "aura-2-demetra-it",
    "aura-2-diana-es",
    "aura-2-dionisio-it",
    "aura-2-draco-en",
    "aura-2-ebisu-ja",
    "aura-2-elara-de",
    "aura-2-electra-en",
    "aura-2-elio-it",
    "aura-2-estrella-es",
    "aura-2-fabian-de",
    "aura-2-flavio-it",
    "aura-2-fujin-ja",
    "aura-2-gloria-es",
    "aura-2-harmonia-en",
    "aura-2-hector-fr",
    "aura-2-helena-en",
    "aura-2-hera-en",
    "aura-2-hermes-en",
    "aura-2-hestia-nl",
    "aura-2-hyperion-en",
    "aura-2-iris-en",
    "aura-2-izanami-ja",
    "aura-2-janus-en",
    "aura-2-javier-es",
    "aura-2-julius-de",
    "aura-2-juno-en",
    "aura-2-jupiter-en",
    "aura-2-kara-de",
    "aura-2-lara-de",
    "aura-2-lars-nl",
    "aura-2-leda-nl",
    "aura-2-livia-it",
    "aura-2-luciano-es",
    "aura-2-luna-en",
    "aura-2-maia-it",
    "aura-2-mars-en",
    "aura-2-melia-it",
    "aura-2-minerva-en",
    "aura-2-neptune-en",
    "aura-2-nestor-es",
    "aura-2-odysseus-en",
    "aura-2-olivia-es",
    "aura-2-ophelia-en",
    "aura-2-orion-en",
    "aura-2-orpheus-en",
    "aura-2-pandora-en",
    "aura-2-phoebe-en",
    "aura-2-pluto-en",
    "aura-2-rhea-nl",
    "aura-2-roman-nl",
    "aura-2-sander-nl",
    "aura-2-saturn-en",
    "aura-2-selena-es",
    "aura-2-selene-en",
    "aura-2-silvia-es",
    "aura-2-sirio-es",
    "aura-2-thalia-en",
    "aura-2-theia-en",
    "aura-2-uzume-ja",
    "aura-2-valerio-es",
    "aura-2-vesta-en",
    "aura-2-viktoria-de",
    "aura-2-zeus-en",
]

# smelt: open-mapping -- speak.v1 and speak.v2 accept different keywords.
type _SdkArguments = dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Codec:
    name: str
    sample_rates: tuple[int, ...]
    containers: tuple[Container | None, ...] = (None,)
    bit_rates: range | tuple[int, ...] = ()

    @property
    def has_fixed_sample_rate(self) -> bool:
        return len(self.sample_rates) == 1

    @property
    def can_be_headerless(self) -> bool:
        return Container.WAV in self.containers


_WITH_OR_WITHOUT_WAV_HEADER = (None, Container.WAV)
_CODECS: dict[str, _Codec] = {
    Encoding.PCM_S16LE: _Codec(
        "linear16", (24000, 8000, 16000, 32000, 48000), _WITH_OR_WITHOUT_WAV_HEADER
    ),
    Encoding.MULAW: _Codec("mulaw", (8000, 16000), _WITH_OR_WITHOUT_WAV_HEADER),
    Encoding.ALAW: _Codec("alaw", (8000, 16000), _WITH_OR_WITHOUT_WAV_HEADER),
    Encoding.FLAC: _Codec("flac", (48000, 8000, 16000, 22050, 32000)),
    Encoding.MP3: _Codec("mp3", (22050,), bit_rates=(32000, 48000)),
    Encoding.AAC: _Codec("aac", (22050,), bit_rates=range(4000, 192001)),
    Encoding.OPUS: _Codec(
        "opus", (48000,), (Container.OGG,), bit_rates=range(4000, 650001)
    ),
}
_FLUX_PCM_SAMPLE_RATE = 44100


class VoiceOptions(TypedDict, total=False):
    format: AudioFormat
    speed: float | None
    expressivity: int | None
    normalize_volume: bool | None


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice: VoiceName | str = Field(default="aura-2-thalia-en", min_length=1)
    format: AudioFormat = AudioFormat(Encoding.PCM_S16LE, 24000)
    speed: float | None = Field(default=None, ge=0.5, le=1.5, multiple_of=0.05)
    expressivity: int | None = Field(default=None, ge=-2, le=2)
    normalize_volume: bool | None = None

    @field_validator("format")
    @classmethod
    def format_must_be_supported(
        cls, value: AudioFormat, info: ValidationInfo
    ) -> AudioFormat:
        codec = _CODECS.get(value.encoding)
        if codec is None:
            raise ValueError(f"Deepgram speaks {', '.join(_CODECS)}")
        sample_rates = codec.sample_rates
        if value.encoding == Encoding.PCM_S16LE and _is_flux(info.data.get("voice")):
            sample_rates += (_FLUX_PCM_SAMPLE_RATE,)
        resolved = replace(
            value,
            sample_rate=value.sample_rate or sample_rates[0],
            container=value.container or codec.containers[0],
        )
        if resolved.sample_rate not in sample_rates:
            raise ValueError(f"Deepgram speaks {codec.name} at {sample_rates} Hz")
        if resolved.container not in codec.containers:
            raise ValueError(
                f"Deepgram does not wrap {codec.name} in '{resolved.container}'"
            )
        if value.bit_rate is not None and value.bit_rate not in codec.bit_rates:
            raise ValueError(f"Deepgram does not speak {codec.name} at that bit_rate")
        if value.channels != 1:
            raise ValueError("Deepgram speaks in mono only")
        return resolved

    @model_validator(mode="after")
    def flux_options_require_a_flux_voice(self) -> Self:
        if not self.is_flux and any(
            value is not None
            for value in (self.speed, self.expressivity, self.normalize_volume)
        ):
            raise ValueError(
                "speed, expressivity and normalize_volume require a Flux voice"
            )
        return self

    @property
    def is_flux(self) -> bool:
        return _is_flux(self.voice)

    @property
    def fits_a_socket(self) -> bool:
        return self._codec.can_be_headerless and self.format.container is None

    def request_params(self) -> _SdkArguments:
        params = self._shared_params()
        if not self._codec.has_fixed_sample_rate:
            params["sample_rate"] = self.format.sample_rate
        if self.format.container is not None:
            params["container"] = str(self.format.container)
        elif self._codec.can_be_headerless:
            params["container"] = "none"
        if self.format.bit_rate is not None:
            params["bit_rate"] = self.format.bit_rate
        return params

    def socket_params(self) -> _SdkArguments:
        params = self._shared_params()
        params["sample_rate"] = str(self.format.sample_rate)
        if self.normalize_volume is not None:
            params["normalize_volume"] = "true" if self.normalize_volume else "false"
        return params

    @property
    def _codec(self) -> _Codec:
        return _CODECS[self.format.encoding]

    def _shared_params(self) -> _SdkArguments:
        tuning = self.model_dump(
            include={"speed", "expressivity", "normalize_volume"}, exclude_none=True
        )
        return {"model": self.voice, "encoding": self._codec.name, **tuning}


def _is_flux(voice: str | None) -> bool:
    return voice is not None and voice.startswith("flux-")
