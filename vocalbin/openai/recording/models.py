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

_MODELS_WITH_LOGPROBS = {
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
}
_MODELS_WITHOUT_HINTS = {
    *_MODELS_WITH_LOGPROBS,
    "gpt-4o-transcribe-diarize",
    "whisper-1",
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
    chunking_strategy: Literal["auto"] | dict[str, JsonValue] | None = None
    extra_body: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def validate_model_capabilities(self) -> Self:
        if self.model in _MODELS_WITHOUT_HINTS and (
            isinstance(self.language, tuple) or self.keyterms is not None
        ):
            raise ValueError(
                f"{self.model} does not support several languages or keyterms"
            )

        if self.model in _MODELS_WITH_LOGPROBS:
            supported = {"json", "text"}
            if self.response_format not in supported:
                raise ValueError(
                    f"{self.model} supports only response_format json or text"
                )

        if self.model == "gpt-4o-transcribe-diarize":
            supported = {
                "json",
                "text",
                "diarized_json",
            }
            if self.response_format not in supported:
                raise ValueError(
                    f"{self.model} supports only response_format json, text, "
                    "or diarized_json"
                )
            if self.prompt is not None:
                raise ValueError(f"{self.model} does not support prompt")
            if self.include is not None:
                raise ValueError(f"{self.model} does not support include/logprobs")
            if self.timestamp_granularities is not None:
                raise ValueError(
                    f"{self.model} does not support timestamp_granularities"
                )

        if self.model == "whisper-1":
            supported = {
                "json",
                "text",
                "srt",
                "verbose_json",
                "vtt",
            }
            if self.response_format not in supported:
                raise ValueError(
                    f"{self.model} supports only response_format json, text, srt, "
                    "verbose_json, or vtt"
                )

        if self.timestamp_granularities is not None:
            if self.model != "whisper-1":
                raise ValueError(
                    "timestamp_granularities is supported only by whisper-1"
                )
            if self.response_format != "verbose_json":
                raise ValueError(
                    "timestamp_granularities requires response_format='verbose_json'"
                )

        if self.include is not None:
            if self.model not in _MODELS_WITH_LOGPROBS:
                raise ValueError(
                    "include/logprobs is supported only by gpt-4o-transcribe and "
                    "gpt-4o-mini-transcribe"
                )
            if self.response_format != "json":
                raise ValueError("include/logprobs requires response_format='json'")

        return self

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
