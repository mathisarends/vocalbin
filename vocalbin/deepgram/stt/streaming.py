from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import events, ports
from vocalbin._handles import OptionsHandle
from vocalbin._tasks import stop_task
from vocalbin.deepgram import events as deepgram_events
from vocalbin.deepgram._errors import translate_errors
from vocalbin.deepgram.stt.models import (
    StreamingSpeechToTextConfig,
    StreamingSpeechToTextOptions,
)
from vocalbin.errors import SpeechToTextError
from vocalbin.streams import Stream

if TYPE_CHECKING:
    from deepgram.listen.v2.socket_client import (
        AsyncV2SocketClient,
        V2SocketClientResponse,
    )

    from vocalbin.deepgram.client import Client

_TURN_EVENTS: dict[str, type[events.TurnEvent]] = {
    "StartOfTurn": deepgram_events.TurnStart,
    "Update": deepgram_events.TurnUpdate,
    "EagerEndOfTurn": deepgram_events.TurnEagerEnd,
    "TurnResumed": deepgram_events.TurnResume,
    "EndOfTurn": deepgram_events.TurnEnd,
}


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

    async def _listen(
        self, config: StreamingSpeechToTextConfig, audio: AsyncIterable[bytes]
    ) -> AsyncGenerator[events.Event]:
        with translate_errors(SpeechToTextError):
            async with self._client.sdk.listen.v2.connect(
                **_connect_params(config)
            ) as connection:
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

                        yield _normalize_event(message)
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


def _connect_params(config: StreamingSpeechToTextConfig) -> dict[str, Any]:
    # Deepgram sends every websocket option as a query string parameter.
    params = config.model_dump(exclude_none=True, mode="json", by_alias=True)
    return {
        key: value if isinstance(value, list) else str(value)
        for key, value in params.items()
    }


def _normalize_event(message: V2SocketClientResponse) -> events.Event:
    if isinstance(message, bytes):
        raise ValueError("Unsupported Deepgram STT binary message.")
    # The SDK hands out message types it does not know as plain dictionaries.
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
                raise ValueError(
                    f"Unsupported Deepgram STT turn event: {payload['event']}"
                )
            # The wire discriminator would overwrite the event's own type.
            del payload["type"]
            return turn_event.model_validate(payload)
        case _:
            raise ValueError(f"Unsupported Deepgram STT message type: {message_type}")
