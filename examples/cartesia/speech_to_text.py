"""Cartesia speech feeding Cartesia live transcription.

Run with valid CARTESIA_API_KEY and CARTESIA_VOICE_ID environment variables:

    uv run --extra cartesia python examples/cartesia/speech_to_text.py
"""

import asyncio
import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv

from vocalbin import LiveAudio, cartesia, events

load_dotenv()

CHUNK_SIZE = 4800
CHUNK_SECONDS = 0.1


async def at_realtime_speed(audio: bytes) -> AsyncIterator[bytes]:
    for offset in range(0, len(audio), CHUNK_SIZE):
        yield audio[offset : offset + CHUNK_SIZE]
        await asyncio.sleep(CHUNK_SECONDS)


async def main() -> None:
    async with (
        cartesia.Voice(os.environ["CARTESIA_VOICE_ID"], language="en") as voice,
        cartesia.Transcriber(keyterms=["Sonic", "Ink"]) as transcriber,
    ):
        audio = await voice.speak(
            "Hello from Sonic 3.5. Ink 2 will transcribe this audio in real time."
        )
        call = LiveAudio(at_realtime_speed(audio.data), sample_rate=24_000)
        async with transcriber.listen(call) as turns:
            async for event in turns:
                match event:
                    case events.TurnUpdate(transcript=transcript):
                        print(f"update: {transcript}")
                    case events.TurnEnd(transcript=transcript):
                        print(f"final: {transcript}")


if __name__ == "__main__":
    asyncio.run(main())
