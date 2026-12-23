import asyncio
import logging
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
    Coroutine,
)
from contextlib import asynccontextmanager
from typing import Any

from vocalbin.audio import LiveAudio

logger = logging.getLogger(__name__)


async def receive_while_sending[ItemT](
    responses: AsyncGenerator[ItemT], sending: Coroutine[Any, Any, None]
) -> AsyncGenerator[ItemT]:
    sender = asyncio.create_task(sending)
    receiver = asyncio.ensure_future(anext(responses))
    waiting: set[asyncio.Future[Any]] = {sender, receiver}
    try:
        while True:
            done, waiting = await asyncio.wait(
                waiting, return_when=asyncio.FIRST_COMPLETED
            )
            if sender in done:
                sender.result()
            if receiver not in done:
                continue
            try:
                item = receiver.result()
            except StopAsyncIteration:
                return
            yield item
            receiver = asyncio.ensure_future(anext(responses))
            waiting.add(receiver)
    finally:
        await stop_task(receiver)
        await stop_task(sender)
        await responses.aclose()


async def stop_task(task: asyncio.Future[Any]) -> None:
    was_running = task.cancel()
    try:
        await task
    except (asyncio.CancelledError, StopAsyncIteration):
        return
    except Exception:
        if was_running:
            logger.exception("A background task failed while it was being stopped")
        else:
            logger.debug("A background task had already failed", exc_info=True)


@asynccontextmanager
async def reading[ItemT](
    source: AsyncIterable[ItemT],
) -> AsyncGenerator[AsyncIterable[ItemT]]:
    try:
        yield source
    finally:
        if isinstance(source, AsyncGenerator):
            await source.aclose()


async def forward_audio(
    audio: LiveAudio, send: Callable[[bytes], Awaitable[None]]
) -> None:
    heard_audio = False
    async with reading(audio.chunks) as chunks:
        async for chunk in chunks:
            if chunk:
                heard_audio = True
                await send(chunk)
    if not heard_audio:
        raise ValueError("The live audio must contain at least one chunk.")
