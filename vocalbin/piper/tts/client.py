from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import closing
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import ports
from vocalbin._handles import OptionsHandle
from vocalbin.audio import Audio
from vocalbin.piper.tts.models import TextToSpeechConfig, TextToSpeechOptions
from vocalbin.streams import SpeechStream

if TYPE_CHECKING:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    from piper.voice import AudioChunk

    from vocalbin.piper.client import Client


class TextToSpeech(
    OptionsHandle["Client", TextToSpeechConfig],
    ports.TextToSpeech,
    ports.Connectable,
):
    def __init__(self, client: Client, **options: Unpack[TextToSpeechOptions]) -> None:
        super().__init__(client, TextToSpeechConfig, options)

    def with_options(self, **overrides: Unpack[TextToSpeechOptions]) -> Self:
        return self._derive(overrides)

    async def connect(self) -> None:
        await self._client.connect()

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        _require_non_blank_text(text)
        voice = await self._client._load_voice()
        data = await asyncio.to_thread(
            lambda: b"".join(
                chunk.audio_int16_bytes for chunk in _synthesize(voice, text, config)
            )
        )
        return Audio(data, self._client.audio_format)

    def stream(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> SpeechStream:
        config = self._resolve(overrides)
        _require_non_blank_text(text)
        return SpeechStream(self._stream(config, text), self._client.audio_format)

    async def _stream(
        self, config: TextToSpeechConfig, text: str
    ) -> AsyncGenerator[bytes]:
        voice = await self._client._load_voice()
        chunks = (chunk.audio_int16_bytes for chunk in _synthesize(voice, text, config))
        stream = _stream_sync_generator(
            chunks, max_buffer_chunks=config.max_buffer_chunks
        )
        try:
            async for chunk in stream:
                yield chunk
        finally:
            await stream.aclose()


def _synthesize(
    voice: PiperVoice, text: str, config: TextToSpeechConfig
) -> Iterator[AudioChunk]:
    return iter(
        voice.synthesize(text, syn_config=_build_syn_config(config.synthesis_params()))
    )


def _require_non_blank_text(text: str) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    return text


def _build_syn_config(params: dict[str, Any]) -> SynthesisConfig:
    try:
        from piper.config import SynthesisConfig
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return SynthesisConfig(**params)


async def _stream_sync_generator(
    generator: Generator[bytes], *, max_buffer_chunks: int = 2
) -> AsyncGenerator[bytes]:
    loop = asyncio.get_running_loop()
    buffer: queue.Queue[bytes | BaseException | None] = queue.Queue(max_buffer_chunks)
    ready = asyncio.Event()
    stopped = threading.Event()

    def publish(item: bytes | BaseException | None) -> None:
        buffer.put(item)
        loop.call_soon_threadsafe(ready.set)

    def worker() -> None:
        try:
            try:
                with closing(generator):
                    for chunk in generator:
                        if stopped.is_set():
                            break
                        publish(chunk)
            except BaseException as exc:
                publish(exc)
            publish(None)
        except queue.ShutDown:
            pass

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = buffer.get_nowait()
            except queue.Empty:
                await ready.wait()
                ready.clear()
                continue
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stopped.set()
        # Wake a producer blocked on a full buffer before joining its thread.
        buffer.shutdown(immediate=True)
        await asyncio.to_thread(thread.join)
