import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, BinaryIO, cast

import httpx2
from openai import AsyncOpenAI
from openai.types.audio import (
    Transcription,
    TranscriptionCreateResponse,
    TranscriptionDiarized,
    TranscriptionVerbose,
)

from vocalbin.openai.stt.models import SpeechToTextFormat

_TRANSCRIPTIONS_PATH = "/audio/transcriptions"
type _TranscriptionResult = TranscriptionCreateResponse | str

_RESPONSE_TYPES: dict[SpeechToTextFormat, type[_TranscriptionResult]] = {
    SpeechToTextFormat.JSON: Transcription,
    SpeechToTextFormat.VERBOSE_JSON: TranscriptionVerbose,
    SpeechToTextFormat.DIARIZED_JSON: TranscriptionDiarized,
    SpeechToTextFormat.SRT: str,
    SpeechToTextFormat.TEXT: str,
    SpeechToTextFormat.VTT: str,
}


class _AsyncMultipart:
    def __init__(self, stream: httpx2.SyncByteStream) -> None:
        self._stream = stream
        self.seek(0)

    # The SDK requires file-like rewind methods to retry streamed request bodies.
    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._offset

    def seek(self, offset: int) -> int:
        assert offset == 0, "The multipart body can only rewind to its start"
        self._chunks = filter(None, self._stream)
        self._offset = 0
        return self._offset

    async def read(self) -> bytes:
        chunk = await asyncio.to_thread(next, self._chunks, b"")
        self._offset += len(chunk)
        return chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        # Older SDK versions retry by iterating the body again without seeking.
        self.seek(0)
        while chunk := await self.read():
            yield chunk


async def transcribe_file(
    client: AsyncOpenAI,
    path: Path,
    params: dict[str, Any],
    *,
    response_format: SpeechToTextFormat,
    filename: str | None,
) -> _TranscriptionResult:
    fields = {key: value for key, value in params.items() if key != "extra_body"}
    fields.update(params.get("extra_body", {}))
    form = defaultdict[str, list[str]](list)
    for key, value in client.qs.stringify_items(fields, array_format="brackets"):
        form[key].append(value)

    opening = asyncio.create_task(asyncio.to_thread(_open_audio, path))
    try:
        audio = await asyncio.shield(opening)
    except asyncio.CancelledError:
        # Opening can finish in the worker even after cancellation.
        await asyncio.shield(_close_after_open(opening))
        raise
    try:
        multipart = await asyncio.to_thread(
            httpx2.Request,
            "POST",
            _TRANSCRIPTIONS_PATH,
            data=form,
            files={"file": (filename if filename is not None else path.name, audio)},
        )
        # The SDK recognizes lowercase multipart/form-data as a request to
        # encode the form itself. This case-insensitive media type carries
        # the already encoded, replayable body through its raw content path.
        return await client.post(
            _TRANSCRIPTIONS_PATH,
            cast_to=_RESPONSE_TYPES[response_format],
            content=_AsyncMultipart(cast(httpx2.SyncByteStream, multipart.stream)),
            options={
                "headers": {
                    "Content-Type": multipart.headers["Content-Type"].replace(
                        "multipart/", "Multipart/", 1
                    ),
                    "Content-Length": multipart.headers["Content-Length"],
                },
                "security": {"bearer_auth": True},
            },
        )
    finally:
        await asyncio.shield(asyncio.to_thread(audio.close))


async def _close_after_open(opening: asyncio.Task[BinaryIO]) -> None:
    try:
        audio = await opening
    except (OSError, ValueError):
        return
    await asyncio.to_thread(audio.close)


def _open_audio(path: Path) -> BinaryIO:
    if not path.exists():
        raise ValueError(f"Audio file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a file: {path}")
    return path.open("rb")
