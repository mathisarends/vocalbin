from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import ports
from vocalbin.cartesia.connection import Connection, SharedSocket
from vocalbin.cartesia.errors import translate_errors
from vocalbin.cartesia.generated import VoiceId
from vocalbin.cartesia.speech import VoiceConfig, VoiceOptions
from vocalbin.errors import ProviderError
from vocalbin.options import change_voice, derive
from vocalbin.streams import Speech
from vocalbin.tasks import stop_task
from vocalbin.text import collect_text, reject_unspeakable, text_chunks

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.tts import (
        AsyncTTSResourceConnection,
        AsyncWebSocketContext,
    )


class Voice(ports.Voice):
    def __init__(
        self,
        voice: VoiceId | str,
        *,
        api_key: str | None = None,
        sdk: AsyncCartesia | None = None,
        **options: Unpack[VoiceOptions],
    ) -> None:
        self._config = VoiceConfig(voice=voice, **options)
        self._connection = Connection.open(api_key, sdk)

    @property
    def options(self) -> VoiceConfig:
        return self._config

    @property
    def sdk(self) -> AsyncCartesia:
        return self._connection.sdk

    def with_options(
        self, voice: VoiceId | str | None = None, **options: Unpack[VoiceOptions]
    ) -> Self:
        return derive(
            self,
            {
                "_config": change_voice(self._config, voice, options),
                "_connection": self._connection.borrow(),
            },
        )

    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        reject_unspeakable(text)
        synthesize = (
            self._synthesize_over_socket
            if self._config.fits_the_socket
            else self._synthesize_over_http
        )
        return Speech(synthesize(text), self._config.format)

    async def warm_up(self) -> None:
        if self._config.fits_the_socket:
            await self._socket.open()

    async def aclose(self) -> None:
        await self._connection.aclose()

    @property
    def _socket(self) -> SharedSocket:
        return self._connection.socket

    async def _synthesize_over_http(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        complete_text = await collect_text(text)
        generate = self.sdk.tts.with_streaming_response.generate
        with translate_errors():
            async with generate(
                transcript=complete_text, **self._config.request_params()
            ) as response:
                async for chunk in response.iter_bytes():
                    yield chunk

    async def _synthesize_over_socket(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        connection = await self._socket.open()
        context = connection.context(
            timeout=self._config.timeout_seconds,
            max_buffer_delay_ms=self._config.max_buffer_delay_ms,
            **self._config.request_params(),
        )
        socket = connection._connection
        disconnected = asyncio.create_task(socket.wait_closed())
        sender = asyncio.create_task(_send_text(context, text))
        responses = context.receive().__aiter__()
        receiver = asyncio.ensure_future(anext(responses))
        sender_pending = True
        generation_ended = False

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
                        raise ProviderError(
                            "Cartesia closed the connection while speaking.",
                            provider="cartesia",
                        )
                    continue
                event = _received_event(receiver)
                if event.type == "chunk":
                    if audio := event.audio:
                        yield audio
                elif event.type in ("done", "error"):
                    generation_ended = True
                    await _let_sdk_unregister_context(responses)
                    if event.type == "done":
                        break
                    raise ProviderError(
                        event.message or event.title or "Cartesia could not speak.",
                        provider="cartesia",
                        error_code=event.error_code,
                        status_code=event.status_code,
                    )

                receiver = asyncio.ensure_future(anext(responses))
        finally:
            await stop_task(receiver)
            await stop_task(sender)
            await stop_task(disconnected)
            await self._release_context(
                connection, context, generation_ended=generation_ended
            )

    async def _release_context(
        self,
        connection: AsyncTTSResourceConnection,
        context: AsyncWebSocketContext,
        *,
        generation_ended: bool,
    ) -> None:
        if connection._connection.state.name != "OPEN":
            await self._socket.discard(connection)
        elif not generation_ended:
            await context.cancel()


def _received_event(receiver: asyncio.Future[Any]) -> Any:
    try:
        return receiver.result()
    except StopAsyncIteration:
        raise ProviderError(
            "Cartesia stopped speaking without a terminal response.",
            provider="cartesia",
        ) from None


async def _send_text(
    context: AsyncWebSocketContext, text: str | AsyncIterable[str]
) -> None:
    async with aclosing(text_chunks(text)) as chunks:
        async for chunk in chunks:
            with translate_errors():
                await context.push(chunk)
    with translate_errors():
        await context.no_more_inputs()


async def _let_sdk_unregister_context(responses: AsyncIterator[Any]) -> None:
    await anext(responses, None)
