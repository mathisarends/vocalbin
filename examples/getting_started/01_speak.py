"""Run with: uv run --extra deepgram python -m examples.getting_started.01_speak"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin import deepgram

load_dotenv()

OUTPUT = Path(__file__).parent.parent / "output" / "speak.wav"


async def main() -> None:
    async with deepgram.Voice() as voice:
        audio = await voice.speak("Hello from vocalbin!")
    audio.save(OUTPUT)
    print(f"{OUTPUT.name}: {len(audio.data)} bytes of {audio.content_type}")


if __name__ == "__main__":
    asyncio.run(main())
