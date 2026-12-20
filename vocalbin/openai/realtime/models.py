from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Literal, Required, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PCM_SAMPLE_RATE: Final = 24000
MANUAL_COMMIT_MODELS: Final = frozenset({"gpt-realtime-whisper", "gpt-live-transcribe"})
TRANSCRIPTION_HINT_MODELS: Final = frozenset({"gpt-transcribe", "gpt-live-transcribe"})

type TranscriptionModel = Literal[
    "whisper-1",
    "gpt-transcribe",
    "gpt-live-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
    "gpt-4o-transcribe",
    "gpt-4o-transcribe-diarize",
    "gpt-realtime-whisper",
]
type TranslationModel = Literal["gpt-realtime-translate"]

type SessionType = Literal["transcription", "translation"]

type TranscriptionDelay = Literal["minimal", "low", "medium", "high", "xhigh"]

type NoiseReduction = Literal["near_field", "far_field"]

type TranslationLanguage = Literal[
    "zh", "en", "fr", "de", "hi", "id", "it", "ja", "ko", "pt", "ru", "es", "vi"
]

type VadEagerness = Literal["low", "medium", "high", "auto"]


class TurnDetectionType(StrEnum):
    SEMANTIC_VAD = "semantic_vad"
    SERVER_VAD = "server_vad"


class SemanticVadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal[TurnDetectionType.SEMANTIC_VAD] = TurnDetectionType.SEMANTIC_VAD
    eagerness: VadEagerness = "medium"


class ServerVadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal[TurnDetectionType.SERVER_VAD] = TurnDetectionType.SERVER_VAD
    threshold: float = Field(default=0.5, ge=0, le=1)
    prefix_padding_ms: int = Field(default=300, ge=0)
    silence_duration_ms: int = Field(default=500, ge=0)


type TurnDetectionConfig = SemanticVadConfig | ServerVadConfig


class TranscriptionOptions(TypedDict, total=False):
    model: TranscriptionModel
    language: str | None
    languages: Sequence[str] | None
    prompt: str | None
    keywords: Sequence[str] | None
    delay: TranscriptionDelay
    noise_reduction: NoiseReduction | None
    turn_detection: TurnDetectionConfig | None
    include_logprobs: bool


class TranscriptionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: TranscriptionModel = "gpt-realtime-whisper"
    language: str | None = None
    languages: tuple[str, ...] | None = Field(default=None, min_length=1)
    prompt: str | None = None
    keywords: tuple[str, ...] | None = None
    delay: TranscriptionDelay = "medium"
    noise_reduction: NoiseReduction | None = "far_field"
    turn_detection: TurnDetectionConfig | None = None
    include_logprobs: bool = False

    @model_validator(mode="after")
    def validate_model_capabilities(self) -> Self:
        if self.model in MANUAL_COMMIT_MODELS and self.turn_detection is not None:
            raise ValueError(
                f"{self.model} does not support turn detection; "
                "use gpt-transcribe or set turn_detection=None"
            )
        if self.model == "gpt-live-transcribe" and self.language is not None:
            raise ValueError("gpt-live-transcribe uses languages instead of language")
        if self.languages is not None and self.language is not None:
            raise ValueError("Pass either language or languages")
        if self.model not in TRANSCRIPTION_HINT_MODELS and (
            self.languages is not None or self.keywords is not None
        ):
            raise ValueError(f"{self.model} does not support languages or keywords")
        if self.prompt is not None and self.model in {
            "gpt-realtime-whisper",
            "gpt-4o-transcribe-diarize",
        }:
            raise ValueError(f"{self.model} does not support prompt")
        return self

    @field_validator("language")
    @classmethod
    def language_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("language must not be blank")
        return normalized


class TranslationOptions(TypedDict, total=False):
    target_language: Required[TranslationLanguage]
    model: TranslationModel
    noise_reduction: NoiseReduction | None
    include_source_transcript: bool


class TranslationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: TranslationModel = "gpt-realtime-translate"
    target_language: TranslationLanguage
    noise_reduction: NoiseReduction | None = "far_field"
    include_source_transcript: bool = True
