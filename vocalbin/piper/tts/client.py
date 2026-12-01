from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from vocalbin import _legacy as ports
from vocalbin._legacy import Reset, merge_config
from vocalbin.piper.config import Config
from vocalbin.piper.tts.models import TextToSpeechConfig, TextToSpeechResponse

if TYPE_CHECKING:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    from piper.voice import AudioChunk


class TextToSpeech(
    ports.AsyncClosable,
    ports.TextToSpeech[TextToSpeechConfig, TextToSpeechResponse],
    ports.StreamingTextToSpeech[TextToSpeechConfig, bytes],
):
    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        *,
        voice: PiperVoice | None = None,
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w_scale: float | None = None,
        max_buffer_chunks: int = 2,
    ) -> None:
        if not isinstance(max_buffer_chunks, int) or max_buffer_chunks < 1:
            raise ValueError("max_buffer_chunks must be positive")
        self._max_buffer_chunks = max_buffer_chunks
        if model_path is not None and voice is not None:
            raise ValueError("Pass either 'model_path' or 'voice', not both.")
        if voice is None:
            if model_path is not None:
                resolved_model_path = Path(model_path)
                resolved_config_path = (
                    Path(config_path) if config_path is not None else None
                )
            else:
                config = Config()
                resolved_model_path = config.model_path
                resolved_config_path = (
                    Path(config_path) if config_path is not None else config.config_path
                )
            voice = _create_voice(resolved_model_path, resolved_config_path)
        self.voice = voice
        self.default_config = TextToSpeechConfig(
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
        )

    @overload
    async def generate(
        self,
        text: str,
        *,
        speaker_id: int | Reset | None = None,
        length_scale: float | Reset | None = None,
        noise_scale: float | Reset | None = None,
        noise_w_scale: float | Reset | None = None,
    ) -> TextToSpeechResponse: ...

    @overload
    async def generate(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> TextToSpeechResponse: ...

    async def generate(
        self,
        text: str,
        *,
        speaker_id: int | Reset | None = None,
        length_scale: float | Reset | None = None,
        noise_scale: float | Reset | None = None,
        noise_w_scale: float | Reset | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> TextToSpeechResponse:
        text = _require_non_blank_text(text)
        resolved_config = _resolve_call_config(
            config=config,
            default_config=self.default_config,
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
        )
        audio = await asyncio.to_thread(
            lambda: b"".join(
                chunk.audio_int16_bytes
                for chunk in self._synthesize(text, resolved_config)
            )
        )
        return TextToSpeechResponse(
            audio=audio,
            sample_rate=self.voice.config.sample_rate,
            content_type="audio/pcm",
        )

    @overload
    def stream(
        self,
        text: str,
        *,
        speaker_id: int | Reset | None = None,
        length_scale: float | Reset | None = None,
        noise_scale: float | Reset | None = None,
        noise_w_scale: float | Reset | None = None,
    ) -> AsyncGenerator[bytes]: ...

    @overload
    def stream(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> AsyncGenerator[bytes]: ...

    async def stream(
        self,
        text: str,
        *,
        speaker_id: int | Reset | None = None,
        length_scale: float | Reset | None = None,
        noise_scale: float | Reset | None = None,
        noise_w_scale: float | Reset | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> AsyncGenerator[bytes]:
        text = _require_non_blank_text(text)
        resolved_config = _resolve_call_config(
            config=config,
            default_config=self.default_config,
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
        )
        chunks = (
            chunk.audio_int16_bytes for chunk in self._synthesize(text, resolved_config)
        )
        stream = _stream_sync_generator(
            chunks, max_buffer_chunks=self._max_buffer_chunks
        )
        try:
            async for chunk in stream:
                yield chunk
        finally:
            await stream.aclose()

    def _synthesize(
        self, text: str, config: TextToSpeechConfig
    ) -> Iterator[AudioChunk]:
        return iter(
            self.voice.synthesize(
                text,
                syn_config=_build_syn_config(config.model_dump(exclude_none=True)),
            )
        )

    async def aclose(self) -> None:
        return None


def _create_voice(model_path: Path, config_path: Path | None) -> PiperVoice:
    try:
        from piper import PiperVoice
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return PiperVoice.load(
        str(model_path),
        config_path=str(config_path) if config_path is not None else None,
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


def _resolve_call_config(
    *,
    config: TextToSpeechConfig | None,
    default_config: TextToSpeechConfig | None,
    speaker_id: int | Reset | None,
    length_scale: float | Reset | None,
    noise_scale: float | Reset | None,
    noise_w_scale: float | Reset | None,
) -> TextToSpeechConfig:
    flat_values = (speaker_id, length_scale, noise_scale, noise_w_scale)
    has_flat_values = any(value is not None for value in flat_values)
    if config is not None:
        if has_flat_values:
            raise ValueError("Pass either 'config' or flat parameters, not both.")
        return config
    if not has_flat_values and default_config is not None:
        return default_config
    return merge_config(
        default_config,
        TextToSpeechConfig,
        {
            "speaker_id": speaker_id,
            "length_scale": length_scale,
            "noise_scale": noise_scale,
            "noise_w_scale": noise_w_scale,
        },
    )
