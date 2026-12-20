"""Run with: uv run --extra deepgram python -m examples.applications.02_text_chunks"""

import asyncio
from collections.abc import AsyncIterator
from time import perf_counter

from dotenv import load_dotenv

from vocalbin.deepgram import Client, FlushMode

load_dotenv()


async def mock_llm() -> AsyncIterator[str]:
    for phrase in (
        "This sentence is already being spoken. ",
        "This one was written meanwhile. ",
        "And this one comes last.",
    ):
        await asyncio.sleep(0.5)
        yield phrase


async def main() -> None:
    async with Client() as client:
        tts = client.tts(flush_on=FlushMode.FIRST_CHUNK)
        await tts.connect()

        started_at = perf_counter()
        async with tts.stream(mock_llm()) as speech:
            async for chunk in speech:
                elapsed = (perf_counter() - started_at) * 1000
                print(f"[+{elapsed:6.0f} ms] {len(chunk)} bytes")


if __name__ == "__main__":
    asyncio.run(main())
