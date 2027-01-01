from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vocalbin import transcript
from vocalbin.audio import Encoding, Recording
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.hints import Keyterms, Language

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient, ListenV1Response
    from deepgram.core.request_options import RequestOptions
    from deepgram.listen.v1.media import MediaTranscribeResponse

type RecordingModel = Literal["nova-3", "nova-3-general", "nova-3-medical", "nova-2"]

_FILE_CHUNK_SIZE = 64 * 1024
_HEADERLESS_ENCODINGS: dict[str, str] = {
    Encoding.MULAW: "mulaw",
    Encoding.ALAW: "alaw",
}


class Transcript(transcript.Transcript):
    request_id: str | None = None
    confidence: float | None = None
    detected_language: str | None = None


class RecordingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: RecordingModel | str | None = None
    language: Language | tuple[Language, ...] | None = None
    keyterms: Keyterms | None = Field(default=None, serialization_alias="keyterm")
    smart_format: bool | None = None
    punctuate: bool | None = None
    paragraphs: bool | None = None
    utterances: bool | None = None
    diarize: bool | None = None
    filler_words: bool | None = None
    numerals: bool | None = None
    profanity_filter: bool | None = None
    detect_language: bool | None = None

    @field_validator("language")
    @classmethod
    def recordings_take_one_language(
        cls, value: str | tuple[str, ...] | None
    ) -> str | None:
        if not isinstance(value, tuple):
            return value
        if len(value) != 1:
            raise ValueError(
                "Deepgram takes one language per recording, or 'multi' for a mix"
            )
        return value[0]

    @model_validator(mode="after")
    def model_must_support_recordings(self) -> Self:
        if self.effective_model.startswith("flux-"):
            raise ValueError(f"{self.model} listens to live audio only")
        if self.keyterms and not self.effective_model.startswith("nova-3"):
            raise ValueError("keyterms are supported only by nova-3 models")
        return self

    @property
    def effective_model(self) -> str:
        return self.model or "nova-3"

    # smelt: ignore[typing/untyped-dict-return] -- The SDK takes it as keyword arguments.
    def request_params(self) -> dict[str, Any]:
        params = self.model_dump(exclude_none=True, mode="json", by_alias=True)
        return {**params, "model": self.effective_model}


@dataclass(frozen=True, slots=True)
class Upload:
    source: bytes | Path
    headerless_encoding: str | None = None
    headerless_sample_rate: int | None = None

    @property
    def request_options(self) -> RequestOptions | None:
        if self.headerless_sample_rate is None:
            return None
        query = {"sample_rate": self.headerless_sample_rate}
        return {"additional_query_parameters": query}


def to_upload(recording: Recording) -> Upload:
    if isinstance(recording, Path):
        return Upload(recording)
    if not recording.data:
        raise ValueError("audio must not be empty")
    format = recording.format
    if format.container is not None:
        return Upload(recording.data)
    if format.encoding.startswith("pcm"):
        return Upload(recording.to_wav().data)
    encoding = _HEADERLESS_ENCODINGS.get(format.encoding)
    if encoding is None:
        return Upload(recording.data)
    if format.sample_rate is None:
        raise ValueError(f"Headerless {encoding} audio needs a sample_rate")
    return Upload(recording.data, encoding, format.sample_rate)


async def transcribe(
    sdk: AsyncDeepgramClient, upload: Upload, config: RecordingConfig
) -> Transcript:
    async with _request_body(upload.source) as body:
        with translate_errors():
            result = await sdk.listen.v1.media.transcribe_file(
                request=cast("bytes | AsyncIterator[bytes]", body),
                encoding=upload.headerless_encoding,
                request_options=upload.request_options,
                **config.request_params(),
            )
    return _to_transcript(result)


@asynccontextmanager
async def _request_body(
    source: bytes | Path,
) -> AsyncGenerator[bytes | AsyncIterable[bytes]]:
    if isinstance(source, bytes):
        yield source
        return
    if not await asyncio.to_thread(source.is_file):
        raise ValueError(f"Audio file does not exist: {source}")
    opening = asyncio.create_task(asyncio.to_thread(source.open, "rb"))
    try:
        file = await asyncio.shield(opening)
    except asyncio.CancelledError:
        await _close_when_opened(opening)
        raise
    try:
        yield _FileUpload(file)
    finally:
        await asyncio.to_thread(file.close)


async def _close_when_opened(opening: asyncio.Task[BufferedReader]) -> None:
    file = await opening
    await asyncio.to_thread(file.close)


class _FileUpload(AsyncIterable[bytes]):
    def __init__(self, file: BinaryIO) -> None:
        self._file = file

    async def __aiter__(self) -> AsyncIterator[bytes]:
        await self._rewind_for_retry()
        while chunk := await asyncio.to_thread(self._file.read, _FILE_CHUNK_SIZE):
            yield chunk

    async def _rewind_for_retry(self) -> None:
        await asyncio.to_thread(self._file.seek, 0)


def _to_transcript(result: MediaTranscribeResponse) -> Transcript:
    raw = result.model_dump(mode="json")
    results = getattr(result, "results", None)
    if results is None:
        raise ValueError(
            "Deepgram returned an asynchronous callback response without a transcript."
        )
    result = cast("ListenV1Response", result)
    channels = results.channels
    alternatives = channels[0].alternatives if channels else None
    alternative = alternatives[0] if alternatives else None
    return Transcript(
        text=(alternative.transcript or "") if alternative is not None else "",
        raw=raw,
        request_id=result.metadata.request_id,
        confidence=alternative.confidence if alternative is not None else None,
        detected_language=channels[0].detected_language if channels else None,
    )
