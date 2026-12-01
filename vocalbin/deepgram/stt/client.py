from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Self, Unpack, cast

from vocalbin import ports
from vocalbin._handles import OptionsHandle
from vocalbin.deepgram._errors import translate_errors
from vocalbin.deepgram.stt.models import (
    SpeechToTextConfig,
    SpeechToTextOptions,
    Transcript,
)
from vocalbin.errors import SpeechToTextError

if TYPE_CHECKING:
    from deepgram import ListenV1Response
    from deepgram.listen.v1.media import MediaTranscribeResponse

    from vocalbin.deepgram.client import Client


class SpeechToText(OptionsHandle["Client", SpeechToTextConfig], ports.SpeechToText):
    def __init__(self, client: Client, **options: Unpack[SpeechToTextOptions]) -> None:
        super().__init__(client, SpeechToTextConfig, options)

    def with_options(self, **overrides: Unpack[SpeechToTextOptions]) -> Self:
        return self._derive(overrides)

    async def transcribe(
        self,
        audio: bytes | str | Path,
        **overrides: Unpack[SpeechToTextOptions],
    ) -> Transcript:
        config = self._resolve(overrides)
        params = config.model_dump(exclude_none=True, mode="json", by_alias=True)
        async with _audio_request(audio) as request:
            with translate_errors(SpeechToTextError):
                result = await self._client.sdk.listen.v1.media.transcribe_file(
                    request=request, **params
                )
        return _to_transcript(result)


_FILE_CHUNK_SIZE = 64 * 1024


@asynccontextmanager
async def _audio_request(
    audio: bytes | str | Path,
) -> AsyncGenerator[bytes | AsyncIterator[bytes]]:
    if isinstance(audio, bytes):
        if not audio:
            raise ValueError("audio must not be empty")
        yield audio
        return
    audio_path = Path(audio)
    if not await asyncio.to_thread(audio_path.is_file):
        raise ValueError(f"Audio file does not exist: {audio_path}")
    opening = asyncio.create_task(asyncio.to_thread(audio_path.open, "rb"))
    try:
        audio_file = await asyncio.shield(opening)
    except asyncio.CancelledError:
        # A cancelled thread await can still finish opening a file afterwards.
        audio_file = await opening
        await asyncio.to_thread(audio_file.close)
        raise
    chunks = _file_chunks(audio_file)
    try:
        yield chunks
    finally:
        try:
            await chunks.aclose()
        finally:
            await asyncio.to_thread(audio_file.close)


async def _file_chunks(audio_file: BinaryIO) -> AsyncGenerator[bytes]:
    while chunk := await asyncio.to_thread(audio_file.read, _FILE_CHUNK_SIZE):
        yield chunk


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
