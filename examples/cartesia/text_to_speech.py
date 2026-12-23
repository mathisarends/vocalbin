"""Runnable Cartesia text-to-speech examples.

Run with valid CARTESIA_API_KEY and CARTESIA_VOICE_ID environment variables:

    uv run --extra cartesia python examples/cartesia/text_to_speech.py

Generated audio is written to examples/output/.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import load_dotenv

from vocalbin import AudioFormat, Encoding
from vocalbin.cartesia import Voice

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"


async def complete_audio(voice: Voice) -> None:
    audio = await voice.speak("Hallo aus vocalbin mit Cartesia!")
    audio.save(OUTPUT_DIR / "cartesia.wav")
    print(f"complete: {len(audio.data)} bytes, {audio.format}")


async def tuned_mp3(voice: Voice) -> None:
    lively = voice.with_options(
        format=AudioFormat(Encoding.MP3), speed=1.1, emotion="excited"
    )
    audio = await lively.speak("Diese Datei ist ein MP3.")
    audio.save(OUTPUT_DIR / "cartesia.mp3")
    print(f"mp3: {len(audio.data)} bytes, {audio.format}")


async def text_chunks(voice: Voice) -> None:
    async def answer() -> AsyncIterator[str]:
        yield "Dieser Text wird "
        yield "Stück für Stück "
        yield "an Cartesia gesendet."

    async with voice.speak(answer()) as speech:
        async for chunk in speech:
            print(f"text chunks: +{len(chunk)} bytes")


async def main() -> None:
    async with Voice(os.environ["CARTESIA_VOICE_ID"], language="de") as voice:
        await complete_audio(voice)
        await tuned_mp3(voice)
        await text_chunks(voice)


if __name__ == "__main__":
    asyncio.run(main())
