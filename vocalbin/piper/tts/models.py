from typing import TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field


class TextToSpeechOptions(TypedDict, total=False):
    speaker_id: int | None
    length_scale: float | None
    noise_scale: float | None
    noise_w_scale: float | None
    max_buffer_chunks: int


class SynthesisParams(TypedDict, total=False):
    speaker_id: int
    length_scale: float
    noise_scale: float
    noise_w_scale: float


class TextToSpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    speaker_id: int | None = Field(default=None, ge=0)
    length_scale: float | None = Field(default=None, gt=0)
    noise_scale: float | None = Field(default=None, ge=0)
    noise_w_scale: float | None = Field(default=None, ge=0)
    max_buffer_chunks: int = Field(default=2, ge=1)

    def synthesis_params(self) -> SynthesisParams:
        params = self.model_dump(exclude={"max_buffer_chunks"}, exclude_none=True)
        return cast(SynthesisParams, params)
