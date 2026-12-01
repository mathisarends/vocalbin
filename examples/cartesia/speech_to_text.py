import asyncio
import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv

from vocalbin import events
from vocalbin.cartesia import Client, RawOutputFormat

load_dotenv()

SAMPLE_RATE = 16000
CHUNK_SIZE = 3200


async def paced_audio(audio: bytes) -> AsyncIterator[bytes]:
    for offset in range(0, len(audio), CHUNK_SIZE):
        yield audio[offset : offset + CHUNK_SIZE]
        await asyncio.sleep(0.1)


async def main() -> None:
    async with Client() as client:
        tts = client.tts(
            voice_id=os.environ["CARTESIA_VOICE_ID"],
            language="en",
            output_format=RawOutputFormat(sample_rate=SAMPLE_RATE),
        )
        speech = await tts.generate(
            "Hello from Sonic 3.5. Ink 2 will transcribe this audio in real time."
        )

        stt = client.stt(sample_rate=SAMPLE_RATE)
        async with stt.listen(paced_audio(speech.data)) as turns:
            async for event in turns:
                match event:
                    case events.TurnUpdate(transcript=transcript):
                        print(f"update: {transcript}")
                    case events.TurnEnd(transcript=transcript):
                        print(f"final: {transcript}")


if __name__ == "__main__":
    asyncio.run(main())
