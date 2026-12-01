from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import suppress
from typing import TYPE_CHECKING, Any, overload

from vocalbin import _legacy as ports
from vocalbin._legacy import Reset, merge_config, resolve_config
from vocalbin.cartesia.credentials import Credentials
from vocalbin.cartesia.generated import Voice
from vocalbin.cartesia.tts.models import (
    GenerationConfig,
    OutputFormat,
    TextToSpeechConfig,
    TextToSpeechModel,
    TextToSpeechResponse,
)

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.tts import (
        AsyncTTSResourceConnection,
        AsyncTTSResourceConnectionManager,
        AsyncWebSocketContext,
    )


class TextToSpeechError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


class TextToSpeech(
    ports.AsyncClosable,
    ports.Connectable,
    ports.TextToSpeech[TextToSpeechConfig, TextToSpeechResponse],
    ports.IncrementalTextToSpeech[TextToSpeechConfig, bytes],
):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: AsyncCartesia | None = None,
        voice_id: Voice | str | None = None,
        model: TextToSpeechModel | str | None = None,
        output_format: OutputFormat | None = None,
        language: str | None = None,
        emotion: str | None = None,
        speed: float | None = None,
        volume: float | None = None,
        pronunciation_dict_id: str | None = None,
        max_buffer_delay_ms: int | None = None,
        timeout: float | None = None,
    ) -> None:
        if api_key is not None and client is not None:
            raise ValueError("Pass either 'api_key' or 'client', not both.")
        owns_client = client is None
        if client is None:
            resolved_api_key = (
                api_key
                if api_key is not None
                else Credentials().api_key.get_secret_value()
            )
            client = _create_client(resolved_api_key)
        self.client = client
        constructor_values = (
            voice_id,
            model,
            output_format,
            language,
            emotion,
            speed,
            volume,
            pronunciation_dict_id,
            max_buffer_delay_ms,
            timeout,
        )
        self.default_config = (
            _resolve_call_config(
                config=None,
                default_config=None,
                voice_id=voice_id,
                model=model,
                output_format=output_format,
                language=language,
                emotion=emotion,
                speed=speed,
                volume=volume,
                pronunciation_dict_id=pronunciation_dict_id,
                max_buffer_delay_ms=max_buffer_delay_ms,
                timeout=timeout,
            )
            if any(value is not None for value in constructor_values)
            else None
        )
        self._owns_client = owns_client
        self._connection: AsyncTTSResourceConnection | None = None
        self._connection_manager: AsyncTTSResourceConnectionManager | None = None
        self._connection_lock = asyncio.Lock()
        self._closed = False

    @overload
    async def generate(
        self,
        text: str,
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset = TextToSpeechModel.SONIC_3_5,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
    ) -> TextToSpeechResponse: ...

    @overload
    async def generate(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> TextToSpeechResponse: ...

    async def generate(
        self,
        text: str,
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset | None = None,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> TextToSpeechResponse:
        text = _require_non_blank_text(text)
        resolved_config = _resolve_call_config(
            config=config,
            default_config=self.default_config,
            voice_id=voice_id,
            model=model,
            output_format=output_format,
            language=language,
            emotion=emotion,
            speed=speed,
            volume=volume,
            pronunciation_dict_id=pronunciation_dict_id,
        )
        params = resolved_config.model_dump(
            exclude={"voice_id", "max_buffer_delay_ms", "timeout"},
            exclude_none=True,
            mode="json",
            by_alias=True,
        )
        params["voice"] = {"mode": "id", "id": resolved_config.voice_id}
        params["transcript"] = text
        result = await self.client.tts.generate(**params)

        return TextToSpeechResponse(
            audio=await result.read(),
            model=resolved_config.model,
            voice_id=resolved_config.voice_id,
            output_format=resolved_config.output_format,
            content_type=_content_type(resolved_config.output_format.container),
        )

    @overload
    def stream(
        self,
        text: str,
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset = TextToSpeechModel.SONIC_3_5,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
        max_buffer_delay_ms: int | Reset | None = None,
        timeout: float | Reset | None = None,
    ) -> AsyncGenerator[bytes]: ...

    @overload
    def stream(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> AsyncGenerator[bytes]: ...

    async def stream(
        self,
        text: str,
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset | None = None,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
        max_buffer_delay_ms: int | Reset | None = None,
        timeout: float | Reset | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> AsyncGenerator[bytes]:
        resolved_config = _resolve_call_config(
            config=config,
            default_config=self.default_config,
            voice_id=voice_id,
            model=model,
            output_format=output_format,
            language=language,
            emotion=emotion,
            speed=speed,
            volume=volume,
            pronunciation_dict_id=pronunciation_dict_id,
            max_buffer_delay_ms=max_buffer_delay_ms,
            timeout=timeout,
        )

        async def text_chunks() -> AsyncIterator[str]:
            yield text

        stream = self.stream_incremental(text_chunks(), config=resolved_config)
        try:
            async for audio in stream:
                yield audio
        finally:
            await stream.aclose()

    @overload
    def stream_incremental(
        self,
        text: AsyncIterable[str],
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset = TextToSpeechModel.SONIC_3_5,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
        max_buffer_delay_ms: int | Reset | None = None,
        timeout: float | Reset | None = None,
    ) -> AsyncGenerator[bytes]: ...

    @overload
    def stream_incremental(
        self,
        text: AsyncIterable[str],
        *,
        config: TextToSpeechConfig | None = None,
    ) -> AsyncGenerator[bytes]: ...

    async def stream_incremental(
        self,
        text: AsyncIterable[str],
        *,
        voice_id: Voice | str | Reset | None = None,
        model: TextToSpeechModel | str | Reset | None = None,
        output_format: OutputFormat | Reset | None = None,
        language: str | Reset | None = None,
        emotion: str | Reset | None = None,
        speed: float | Reset | None = None,
        volume: float | Reset | None = None,
        pronunciation_dict_id: str | Reset | None = None,
        max_buffer_delay_ms: int | Reset | None = None,
        timeout: float | Reset | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> AsyncGenerator[bytes]:
        resolved_config = _resolve_call_config(
            config=config,
            default_config=self.default_config,
            voice_id=voice_id,
            model=model,
            output_format=output_format,
            language=language,
            emotion=emotion,
            speed=speed,
            volume=volume,
            pronunciation_dict_id=pronunciation_dict_id,
            max_buffer_delay_ms=max_buffer_delay_ms,
            timeout=timeout,
        )
        if resolved_config.output_format.container != "raw":
            raise ValueError("Cartesia WebSocket streaming requires raw output.")

        connection = await self._get_connection()
        params = resolved_config.model_dump(
            exclude={"voice_id", "max_buffer_delay_ms", "timeout"},
            exclude_none=True,
            mode="json",
            by_alias=True,
        )
        params["voice"] = {"mode": "id", "id": resolved_config.voice_id}
        context = connection.context(
            timeout=resolved_config.timeout,
            max_buffer_delay_ms=resolved_config.max_buffer_delay_ms,
            **params,
        )
        # Cartesia 3.x routes messages to per-context queues, but a socket close
        # only stops its listener. The receive iterator has no disconnect signal.
        socket = connection._connection
        disconnected = asyncio.create_task(socket.wait_closed())
        sender = asyncio.create_task(self._send_text(context, text))
        responses = context.receive().__aiter__()
        receiver = asyncio.ensure_future(anext(responses))
        sender_pending = True
        terminal_event = False

        try:
            while True:
                pending: set[asyncio.Future[Any]] = {receiver, disconnected}
                if sender_pending:
                    pending.add(sender)
                done, _ = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )

                if sender in done:
                    sender_pending = False
                    sender.result()

                if receiver not in done:
                    if disconnected in done:
                        raise TextToSpeechError("Cartesia TTS websocket disconnected.")
                    continue
                try:
                    event = receiver.result()
                except StopAsyncIteration:
                    raise TextToSpeechError(
                        "Cartesia TTS stream ended without a terminal response."
                    ) from None

                if event.type == "chunk":
                    if audio := event.audio:
                        yield audio
                elif event.type in ("done", "error"):
                    terminal_event = True
                    # The SDK unregisters this context after its terminal yield.
                    await anext(responses, None)
                    if event.type == "done":
                        break
                    message = event.message or event.title or "Cartesia TTS failed"
                    raise TextToSpeechError(
                        message,
                        error_code=event.error_code,
                        status_code=event.status_code,
                    )

                receiver = asyncio.ensure_future(anext(responses))
        finally:
            await _stop_task(receiver)
            await _stop_task(sender)
            await _stop_task(disconnected)
            if socket.state.name != "OPEN":
                async with self._connection_lock:
                    if self._connection is connection:
                        await self._disconnect()
            elif not terminal_event:
                await context.cancel()

    async def _send_text(
        self, context: AsyncWebSocketContext, text: AsyncIterable[str]
    ) -> None:
        sent_text = False
        async for chunk in text:
            if not chunk:
                continue
            await context.push(chunk)
            sent_text = True
        if not sent_text:
            raise ValueError(
                "The text stream must contain at least one non-empty chunk."
            )
        await context.no_more_inputs()

    async def connect(self) -> None:
        await self._get_connection()

    async def _get_connection(self) -> AsyncTTSResourceConnection:
        async with self._connection_lock:
            if self._closed:
                raise RuntimeError("TextToSpeech has been closed.")
            if (
                self._connection is not None
                and self._connection._connection.state.name != "OPEN"
            ):
                await self._disconnect()
            if self._connection is None:
                manager = self.client.tts.websocket_connect()
                self._connection = await manager.__aenter__()
                self._connection_manager = manager
            return self._connection

    async def _disconnect(self) -> None:
        manager = self._connection_manager
        self._connection = None
        self._connection_manager = None
        if manager is not None:
            await manager.__aexit__(None, None, None)

    async def aclose(self) -> None:
        try:
            async with self._connection_lock:
                self._closed = True
                await self._disconnect()
        finally:
            if self._owns_client:
                await self.client.close()


def _create_client(api_key: str) -> AsyncCartesia:
    try:
        from cartesia import AsyncCartesia
    except ImportError as exc:
        raise ImportError("Cartesia support requires `vocalbin[cartesia]`.") from exc
    client = AsyncCartesia(api_key=api_key)
    return client


async def _stop_task(task: asyncio.Future[Any]) -> None:
    if not task.done():
        task.cancel()
    with suppress(Exception, asyncio.CancelledError):
        await task


def _content_type(container: str) -> str:
    return {
        "raw": "audio/pcm",
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
    }[container]


def _require_non_blank_text(text: str) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    return text


def _resolve_call_config(
    *,
    config: TextToSpeechConfig | None,
    default_config: TextToSpeechConfig | None,
    voice_id: Voice | str | Reset | None,
    model: TextToSpeechModel | str | Reset | None,
    output_format: OutputFormat | Reset | None,
    language: str | Reset | None,
    emotion: str | Reset | None,
    speed: float | Reset | None,
    volume: float | Reset | None,
    pronunciation_dict_id: str | Reset | None,
    max_buffer_delay_ms: int | Reset | None = None,
    timeout: float | Reset | None = None,
) -> TextToSpeechConfig:
    flat_values = (
        voice_id,
        model,
        output_format,
        language,
        emotion,
        speed,
        volume,
        pronunciation_dict_id,
        max_buffer_delay_ms,
        timeout,
    )
    has_flat_values = any(value is not None for value in flat_values)
    if config is not None:
        if has_flat_values:
            raise ValueError("Pass either 'config' or flat parameters, not both.")
        return config
    if not has_flat_values:
        return resolve_config(None, default_config)
    if voice_id is None and default_config is None:
        raise ValueError("'voice_id' is required when using flat parameters.")

    generation_config = None
    if any(value is not None for value in (emotion, speed, volume)):
        generation_config = merge_config(
            default_config.generation_config if default_config is not None else None,
            GenerationConfig,
            {"emotion": emotion, "speed": speed, "volume": volume},
        )

    values: dict[str, Any] = {
        "voice_id": voice_id,
        "language": language,
        "generation_config": generation_config,
        "pronunciation_dict_id": pronunciation_dict_id,
        "max_buffer_delay_ms": max_buffer_delay_ms,
        "timeout": timeout,
    }
    if model is not None:
        values["model"] = model
    if output_format is not None:
        values["output_format"] = output_format
    return merge_config(default_config, TextToSpeechConfig, values)
