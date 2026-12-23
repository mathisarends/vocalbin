from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import events, ports
from vocalbin.cartesia.errors import translate_errors
from vocalbin.cartesia.stt.models import SpeechToTextConfig, SpeechToTextOptions
from vocalbin.errors import SpeechToTextError, translate_network_errors
from vocalbin.handles import OptionsHandle
from vocalbin.streams import Stream
from vocalbin.tasks import stop_task

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.stt.auto_finalize import (
        AsyncAutoFinalizeResourceConnection,
    )
    from cartesia.types.stt import STTAutoFinalizeWebsocketResponse

    from vocalbin.cartesia.client import Client

logger = logging.getLogger(__name__)

_EVENTS: dict[str, type[events.Event]] = {
    "connected": events.Connected,
    "turn.start": events.TurnStart,
    "turn.update": events.TurnUpdate,
    "turn.eager_end": events.TurnEagerEnd,
    "turn.resume": events.TurnResume,
    "turn.end": events.TurnEnd,
}


class SpeechToText(
    OptionsHandle["Client", SpeechToTextConfig], ports.StreamingSpeechToText
):
    def __init__(self, client: Client, **options: Unpack[SpeechToTextOptions]) -> None:
        super().__init__(client, SpeechToTextConfig, options)

    def with_options(self, **overrides: Unpack[SpeechToTextOptions]) -> Self:
        return self._derive(overrides)

    def listen(
        self,
        audio: AsyncIterable[bytes],
        **overrides: Unpack[SpeechToTextOptions],
    ) -> Stream[events.Event]:
        return Stream(self._listen(self._resolve(overrides), audio))

    @property
    def _sdk(self) -> AsyncCartesia:
        return self._client.sdk

    async def _listen(
        self, config: SpeechToTextConfig, audio: AsyncIterable[bytes]
    ) -> AsyncGenerator[events.Event]:
        manager = self._sdk.stt.auto_finalize.websocket(
            **config.model_dump(exclude_none=True, mode="json", by_alias=True)
        )

        async with AsyncExitStack() as cleanup:
            with (
                translate_errors(SpeechToTextError),
                translate_network_errors(SpeechToTextError, provider="cartesia"),
            ):
                connection = await cleanup.enter_async_context(manager)
            sender = asyncio.create_task(_send_audio(connection, audio))
            responses = connection.__aiter__()
            receiver = asyncio.ensure_future(anext(responses))
            sender_pending = True

            try:
                while True:
                    pending: set[asyncio.Future[Any]] = {receiver}
                    if sender_pending:
                        pending.add(sender)
                    done, _ = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )

                    if sender in done:
                        sender_pending = False
                        sender.result()

                    if receiver not in done:
                        continue
                    try:
                        with translate_errors(SpeechToTextError):
                            message = receiver.result()
                    except StopAsyncIteration:
                        break

                    if (event := _normalize_event(message)) is not None:
                        yield event
                    receiver = asyncio.ensure_future(anext(responses))
            finally:
                await stop_task(receiver)
                await stop_task(sender)


async def _send_audio(
    connection: AsyncAutoFinalizeResourceConnection,
    audio: AsyncIterable[bytes],
) -> None:
    sent_audio = False
    async for chunk in audio:
        if not chunk:
            continue
        with translate_errors(SpeechToTextError):
            await connection.send_raw(chunk)
        sent_audio = True
    if not sent_audio:
        raise ValueError("The audio stream must contain at least one non-empty chunk.")
    with translate_errors(SpeechToTextError):
        await connection.send({"type": "close"})


def _normalize_event(
    message: STTAutoFinalizeWebsocketResponse,
) -> events.Event | None:
    if message.type == "error":
        doc_url = getattr(message, "doc_url", None)
        raise SpeechToTextError(
            f"{message.message} (see {doc_url})" if doc_url else message.message,
            provider="cartesia",
            error_code=message.error_code,
            status_code=message.status_code,
            request_id=message.request_id,
        )
    event_type = _EVENTS.get(message.type)
    if event_type is None:
        logger.debug("Ignoring unknown Cartesia STT event type %s", message.type)
        return None
    return event_type(
        request_id=message.request_id,
        transcript=getattr(message, "transcript", None) or "",
    )
