from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any, Required, Self, TypedDict, Unpack, cast

from vocalbin import events, ports
from vocalbin.deepgram import events as deepgram_events
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.stt.models import (
    StreamingSpeechToTextConfig,
    StreamingSpeechToTextOptions,
)
from vocalbin.errors import SpeechToTextError, translate_network_errors
from vocalbin.handles import OptionsHandle
from vocalbin.streams import Stream
from vocalbin.tasks import stop_task

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient
    from deepgram.listen.v2.socket_client import (
        AsyncV2SocketClient,
        V2SocketClientResponse,
    )

    from vocalbin.deepgram.client import Client

logger = logging.getLogger(__name__)

_TURN_EVENTS: dict[str, type[events.TurnEvent]] = {
    "StartOfTurn": deepgram_events.TurnStart,
    "Update": deepgram_events.TurnUpdate,
    "EagerEndOfTurn": deepgram_events.TurnEagerEnd,
    "TurnResumed": deepgram_events.TurnResume,
    "EndOfTurn": deepgram_events.TurnEnd,
}


class _ListenQuery(TypedDict, total=False):
    model: Required[str]
    encoding: str
    sample_rate: str
    keyterm: list[str]
    language_hint: list[str]
    eot_threshold: str
    eager_eot_threshold: str
    eot_timeout_ms: str


class StreamingSpeechToText(
    OptionsHandle["Client", StreamingSpeechToTextConfig],
    ports.StreamingSpeechToText,
):
    def __init__(
        self, client: Client, **options: Unpack[StreamingSpeechToTextOptions]
    ) -> None:
        super().__init__(client, StreamingSpeechToTextConfig, options)

    def with_options(self, **overrides: Unpack[StreamingSpeechToTextOptions]) -> Self:
        return self._derive(overrides)

    def listen(
        self,
        audio: AsyncIterable[bytes],
        **overrides: Unpack[StreamingSpeechToTextOptions],
    ) -> Stream[events.Event]:
        return Stream(self._listen(self._resolve(overrides), audio))

    @property
    def _sdk(self) -> AsyncDeepgramClient:
        return self._client.sdk

    async def _listen(
        self, config: StreamingSpeechToTextConfig, audio: AsyncIterable[bytes]
    ) -> AsyncGenerator[events.Event]:
        with translate_errors(SpeechToTextError):
            async with AsyncExitStack() as cleanup:
                with translate_network_errors(SpeechToTextError, provider="deepgram"):
                    connection = await cleanup.enter_async_context(
                        self._sdk.listen.v2.connect(**_query_params(config))
                    )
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
                            message: V2SocketClientResponse = receiver.result()
                        except StopAsyncIteration:
                            break

                        if (event := _normalize_event(message)) is not None:
                            yield event
                        receiver = asyncio.ensure_future(anext(responses))
                finally:
                    await stop_task(receiver)
                    await stop_task(sender)


async def _send_audio(
    connection: AsyncV2SocketClient, audio: AsyncIterable[bytes]
) -> None:
    sent_audio = False
    async for chunk in audio:
        if not chunk:
            continue
        await connection.send_media(chunk)
        sent_audio = True
    if not sent_audio:
        raise ValueError("The audio stream must contain at least one non-empty chunk.")
    await connection.send_close_stream()


def _query_params(config: StreamingSpeechToTextConfig) -> _ListenQuery:
    params = config.model_dump(exclude_none=True, mode="json", by_alias=True)
    query = {key: _query_value(value) for key, value in params.items()}
    return cast(_ListenQuery, query)


def _query_value(value: list[str] | str | float) -> list[str] | str:
    return value if isinstance(value, list) else str(value)


def _normalize_event(message: V2SocketClientResponse) -> events.Event | None:
    if isinstance(message, bytes):
        logger.debug("Ignoring binary Deepgram STT message")
        return None
    payload = message if isinstance(message, dict) else message.model_dump()
    message_type = payload.get("type")
    match message_type:
        case "Connected":
            return events.Connected(request_id=payload["request_id"])
        case "Warning":
            return deepgram_events.StreamWarning(
                request_id=payload["request_id"],
                code=payload["code"],
                description=payload["description"],
            )
        case "Error":
            raise SpeechToTextError(
                payload["description"],
                provider="deepgram",
                error_code=payload["code"],
            )
        case "TurnInfo":
            turn_event = _TURN_EVENTS.get(payload["event"])
            if turn_event is None:
                logger.debug("Ignoring Deepgram turn event %s", payload["event"])
                return None
            fields_without_wire_type = {
                key: value for key, value in payload.items() if key != "type"
            }
            return turn_event.model_validate(fields_without_wire_type)
        case _:
            logger.debug("Ignoring Deepgram STT message %s", message_type)
            return None
