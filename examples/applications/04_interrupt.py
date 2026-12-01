"""Run with: uv run python -m examples.applications.04_interrupt"""

import asyncio

from dotenv import load_dotenv

from vocalbin import SpeechStream
from vocalbin.openai import Client, TextToSpeechFormat

load_dotenv()

TEXT = "This is a long answer that nobody will listen to until the end. " * 10


async def play(speech: SpeechStream) -> int:
    played = 0
    async with speech:
        async for chunk in speech:
            played += len(chunk)
            # Stands in for a speaker that plays at realtime speed.
            await asyncio.sleep(0.05)
    return played


async def main() -> None:
    async with Client() as client:
        tts = client.tts(response_format=TextToSpeechFormat.PCM)
        speech = tts.stream(TEXT)
        playback = asyncio.create_task(play(speech))

        await asyncio.sleep(3)
        speech.cancel()
        print(f"interrupted after {await playback} bytes")


if __name__ == "__main__":
    asyncio.run(main())
