"""Run with: uv run --extra deepgram python -m examples.applications.03_session"""

import asyncio

from dotenv import load_dotenv

from vocalbin import SpeechSession
from vocalbin.deepgram import Client

load_dotenv()


async def write(speech: SpeechSession) -> None:
    await speech.send("The first sentence is spoken right away. ")
    await speech.flush()
    await asyncio.sleep(1)
    await speech.send("The second one follows later.")
    await speech.finish()


async def main() -> None:
    async with Client() as client, asyncio.TaskGroup() as tasks:
        async with client.tts().session() as speech:
            tasks.create_task(write(speech))
            async for chunk in speech:
                print(f"{len(chunk)} bytes")


if __name__ == "__main__":
    asyncio.run(main())
