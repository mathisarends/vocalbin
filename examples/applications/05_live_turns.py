"""Aura 2 speech feeding Flux conversational transcription.

Run with a valid DEEPGRAM_API_KEY environment variable:

    uv run --extra deepgram python -m examples.applications.05_live_turns
"""

import asyncio
from collections.abc import AsyncIterator

from dotenv import load_dotenv

from vocalbin import events
from vocalbin.deepgram import AudioContainer, Client

load_dotenv()

SAMPLE_RATE = 16000
CHUNK_SIZE = 3200


async def paced_audio(audio: bytes) -> AsyncIterator[bytes]:
    for offset in range(0, len(audio), CHUNK_SIZE):
        yield audio[offset : offset + CHUNK_SIZE]
        await asyncio.sleep(0.1)


async def main() -> None:
    async with Client() as client:
        # Flux expects headerless audio, so the WAV container is switched off.
        tts = client.tts(sample_rate=SAMPLE_RATE, container=AudioContainer.NONE)
        speech = await tts.generate(
            "Hello from Aura 2. Flux will transcribe this audio in real time."
        )

        stt = client.streaming_stt(
            sample_rate=SAMPLE_RATE,
            eager_eot_threshold=0.6,
            eot_threshold=0.8,
        )
        async with stt.listen(paced_audio(speech.data)) as turns:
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
