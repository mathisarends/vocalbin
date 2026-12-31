from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

from vocalbin.openai.language import Language, Languages, language_fields

type RecordingModel = Literal[
    "gpt-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
    "gpt-4o-transcribe-diarize",
    "whisper-1",
]
type ResponseFormat = Literal[
    "json", "text", "srt", "verbose_json", "vtt", "diarized_json"
]
type TimestampGranularity = Literal["word", "segment"]

_DIARIZATION_MODEL = "gpt-4o-transcribe-diarize"
_MODELS_WITH_LOGPROBS = {
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
}
_MODELS_WITHOUT_HINTS = {
    *_MODELS_WITH_LOGPROBS,
    _DIARIZATION_MODEL,
    "whisper-1",
}
_RESPONSE_FORMATS: dict[str, tuple[ResponseFormat, ...]] = {
    **dict.fromkeys(_MODELS_WITH_LOGPROBS, ("json", "text")),
    _DIARIZATION_MODEL: ("json", "text", "diarized_json"),
    "whisper-1": ("json", "text", "srt", "verbose_json", "vtt"),
}


class RecordingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: RecordingModel | str = "gpt-transcribe"
    response_format: ResponseFormat = "json"
    language: Language | Languages | None = None
    keyterms: tuple[str, ...] | None = None
    prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=1)
    timestamp_granularities: tuple[TimestampGranularity, ...] | None = None
    include: tuple[Literal["logprobs"], ...] | None = None
    chunking_strategy: Literal["auto"] | Mapping[str, JsonValue] | None = None
    extra_body: Mapping[str, JsonValue] | None = None

    @model_validator(mode="after")
    def validate_model_capabilities(self) -> Self:
        self._reject_unsupported_hints()
        self._reject_unsupported_response_format()
        if self.model == _DIARIZATION_MODEL:
            self._reject_unsupported_diarization_options()
        if self.timestamp_granularities is not None:
            self._reject_unsupported_timestamps()
        if self.include is not None:
            self._reject_unsupported_logprobs()
        return self

    # smelt: ignore[typing/untyped-dict-return] -- The SDK takes it as keyword arguments.
    def request_params(self) -> dict[str, Any]:
        params = self.model_dump(
            exclude={"language", "keyterms", "extra_body"},
            exclude_none=True,
            mode="json",
        )
        extra_body = language_fields(
            self.language, model_takes_several=self.model == "gpt-transcribe"
        )
        if self.keyterms is not None:
            extra_body["keywords"] = list(self.keyterms)
        extra_body |= self.extra_body or {}
        return {**params, "extra_body": extra_body} if extra_body else params

    def _reject_unsupported_hints(self) -> None:
        if self.model in _MODELS_WITHOUT_HINTS and (
            isinstance(self.language, tuple) or self.keyterms is not None
        ):
            raise ValueError(
                f"{self.model} does not support several languages or keyterms"
            )

    def _reject_unsupported_response_format(self) -> None:
        supported = _RESPONSE_FORMATS.get(self.model)
        if supported is not None and self.response_format not in supported:
            raise ValueError(
                f"{self.model} supports only response_format {_alternatives(supported)}"
            )

    def _reject_unsupported_diarization_options(self) -> None:
        if self.prompt is not None:
            raise ValueError(f"{self.model} does not support prompt")
        if self.include is not None:
            raise ValueError(f"{self.model} does not support include/logprobs")
        if self.timestamp_granularities is not None:
            raise ValueError(f"{self.model} does not support timestamp_granularities")

    def _reject_unsupported_timestamps(self) -> None:
        if self.model != "whisper-1":
            raise ValueError("timestamp_granularities is supported only by whisper-1")
        if self.response_format != "verbose_json":
            raise ValueError(
                "timestamp_granularities requires response_format='verbose_json'"
            )

    def _reject_unsupported_logprobs(self) -> None:
        if self.model not in _MODELS_WITH_LOGPROBS:
            raise ValueError(
                "include/logprobs is supported only by gpt-4o-transcribe and "
                "gpt-4o-mini-transcribe"
            )
        if self.response_format != "json":
            raise ValueError("include/logprobs requires response_format='json'")


def _alternatives(names: tuple[str, ...]) -> str:
    *others, last = names
    separator = ", or " if len(others) > 1 else " or "
    return ", ".join(others) + separator + last
