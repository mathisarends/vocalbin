r"""Listen to one spoken sentence and answer it aloud. Run with:

uv run --extra cartesia --with sounddevice \
    python -m examples.applications.05_voice_turn

Needs the CARTESIA_API_KEY and CARTESIA_VOICE_ID environment variables.
"""

import asyncio
import os
from collections.abc import AsyncIterator

import sounddevice
from dotenv import load_dotenv

from examples.microphone import microphone
from vocalbin import Speech, cartesia

load_dotenv()


async def mock_llm(heard: str) -> AsyncIterator[str]:
    await asyncio.sleep(0.6)
    for chunk in ("I heard you say: ", f"{heard} ", "This answer is made up."):
        yield chunk
        await asyncio.sleep(0.1)


async def play(speech: Speech) -> None:
    with sounddevice.RawOutputStream(
        samplerate=speech.format.sample_rate,
        channels=speech.format.channels,
        dtype="int16",
    ) as speaker:
        async with speech:
            async for chunk in speech:
                await asyncio.to_thread(speaker.write, chunk)


async def main() -> None:
    async with (
        cartesia.Transcriber() as transcriber,
        cartesia.Voice(os.environ["CARTESIA_VOICE_ID"]) as voice,
    ):
        await voice.warm_up()
        print("Speak one English sentence…")
        heard = await transcriber.listen(microphone())
        print(f"you: {heard.text}")
        await play(voice.speak(mock_llm(heard.text)))


if __name__ == "__main__":
    asyncio.run(main())
