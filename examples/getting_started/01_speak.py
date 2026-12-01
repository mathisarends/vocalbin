"""Run with: uv run python -m examples.getting_started.01_speak"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.openai import Client

load_dotenv()

OUTPUT = Path(__file__).parent.parent / "output" / "speak.mp3"


async def main() -> None:
    async with Client() as client:
        audio = await client.tts(voice="marin").generate("Hello from vocalbin!")
    OUTPUT.write_bytes(audio.data)
    print(f"{OUTPUT.name}: {len(audio.data)} bytes of {audio.content_type}")


if __name__ == "__main__":
    asyncio.run(main())
