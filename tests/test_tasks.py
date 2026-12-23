import asyncio
import logging

import pytest

from vocalbin.tasks import stop_task


async def test_a_failure_while_stopping_a_running_task_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = asyncio.Event()

    async def fail_during_cleanup() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            raise ValueError("cleanup failed")

    task = asyncio.create_task(fail_during_cleanup())
    async with asyncio.timeout(1):
        await started.wait()
        await stop_task(task)

    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    assert "cleanup failed" in caplog.text


async def test_an_earlier_failure_of_a_stopped_task_is_a_debug_detail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="vocalbin.tasks")
    failed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    failed.set_exception(ValueError("already reported"))

    async with asyncio.timeout(1):
        await stop_task(failed)

    assert [record.levelno for record in caplog.records] == [logging.DEBUG]
    assert "already reported" in caplog.text
