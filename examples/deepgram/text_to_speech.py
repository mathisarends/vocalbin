"""Runnable Deepgram text-to-speech examples.

Run with a valid DEEPGRAM_API_KEY environment variable:

    uv run --extra deepgram python examples/deepgram/text_to_speech.py

Generated audio is written to examples/output/.
"""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import load_dotenv

from vocalbin import AudioFormat, Encoding
from vocalbin.deepgram import Voice

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"


async def complete_audio(voice: Voice) -> None:
    audio = await voice.speak("Hallo aus vocalbin mit Deepgram Aura 2!")
    audio.save(OUTPUT_DIR / "deepgram.wav")
    print(f"complete: {len(audio.data)} bytes, {audio.format}")


async def mp3(voice: Voice) -> None:
    audio = await voice.with_options(format=AudioFormat(Encoding.MP3)).speak(
        "Diese Datei ist ein MP3."
    )
    audio.save(OUTPUT_DIR / "deepgram.mp3")
    print(f"mp3: {len(audio.data)} bytes, {audio.format}")


async def text_chunks(voice: Voice) -> None:
    async def answer() -> AsyncIterator[str]:
        yield "Dieser Satz wird sofort gesprochen. "
        await asyncio.sleep(1)
        yield "Der zweite folgt "
        yield "danach."

    async with voice.speak(answer()) as speech:
        async for chunk in speech:
            print(f"text chunks: +{len(chunk)} bytes")


async def main() -> None:
    async with Voice("aura-2-viktoria-de") as voice:
        await complete_audio(voice)
        await mp3(voice)
        await voice.warm_up()
        await text_chunks(voice)


if __name__ == "__main__":
    asyncio.run(main())
