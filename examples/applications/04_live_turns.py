"""Deepgram Aura 2 speech feeding Deepgram Flux turn by turn.

uv run --extra deepgram python -m examples.applications.04_live_turns
"""

import asyncio
from collections.abc import AsyncIterator

from dotenv import load_dotenv

from vocalbin import LiveAudio, deepgram, events

load_dotenv()

CHUNK_SIZE = 4800
CHUNK_SECONDS = 0.1


async def at_realtime_speed(audio: bytes) -> AsyncIterator[bytes]:
    for offset in range(0, len(audio), CHUNK_SIZE):
        yield audio[offset : offset + CHUNK_SIZE]
        await asyncio.sleep(CHUNK_SECONDS)


async def main() -> None:
    turn_detection = deepgram.TurnDetection(eager_eot_threshold=0.6, eot_threshold=0.8)
    async with (
        deepgram.Voice() as voice,
        deepgram.Transcriber(turn_detection=turn_detection) as transcriber,
    ):
        audio = await voice.speak(
            "Hello from Aura 2. Flux will transcribe this audio in real time."
        )
        call = LiveAudio(at_realtime_speed(audio.data), sample_rate=24_000)
        async with transcriber.listen(call) as turns:
            async for event in turns:
                match event:
                    case events.TurnUpdate(transcript=transcript) if transcript:
                        print(f"update: {transcript}")
                    case events.TurnEagerEnd(transcript=transcript):
                        print(f"eager end: {transcript}")
                    case events.TurnEnd(transcript=transcript):
                        print(f"final: {transcript}")


if __name__ == "__main__":
    asyncio.run(main())
