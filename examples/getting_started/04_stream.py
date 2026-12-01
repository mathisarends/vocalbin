"""Run with: uv run python -m examples.getting_started.04_stream"""

import asyncio

from dotenv import load_dotenv

from vocalbin.openai import Client, TextToSpeechFormat

load_dotenv()


async def main() -> None:
    async with Client() as client:
        tts = client.tts(response_format=TextToSpeechFormat.PCM)
        async with tts.stream("Audio arrives while it is synthesized.") as speech:
            print(f"{speech.format.encoding} at {speech.format.sample_rate} Hz")
            total = 0
            async for chunk in speech:
                total += len(chunk)
                print(f"+{len(chunk)} bytes")
    print(f"{total} bytes")


if __name__ == "__main__":
    asyncio.run(main())
