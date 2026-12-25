import asyncio
import queue
import threading
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import closing


async def iterate_in_thread[ItemT](
    generator: Generator[ItemT], *, max_buffer: int
) -> AsyncGenerator[ItemT]:
    loop = asyncio.get_running_loop()
    buffer: queue.Queue[ItemT | BaseException | None] = queue.Queue(max_buffer)
    ready = asyncio.Event()
    stopped = threading.Event()

    def publish(item: ItemT | BaseException | None) -> None:
        buffer.put(item)
        loop.call_soon_threadsafe(ready.set)

    thread = threading.Thread(
        target=_publish_all, args=(generator, publish, stopped), daemon=True
    )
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
        buffer.shutdown(immediate=True)
        await asyncio.to_thread(thread.join)


def _publish_all[ItemT](
    generator: Generator[ItemT],
    publish: Callable[[ItemT | BaseException | None], None],
    stopped: threading.Event,
) -> None:
    try:
        try:
            with closing(generator):
                for chunk in generator:
                    if stopped.is_set():
                        break
                    publish(chunk)
        except BaseException as exc:  # noqa: BLE001 -- The consumer raises it again.
            publish(exc)
        publish(None)
    except queue.ShutDown:
        pass
