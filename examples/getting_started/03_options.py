"""Run with: uv run --extra deepgram python -m examples.getting_started.03_options"""

import asyncio

from dotenv import load_dotenv
from pydantic import ValidationError

from vocalbin import deepgram

load_dotenv()


async def main() -> None:
    async with deepgram.Voice("flux-haley-en", speed=1.1) as voice:
        # A derived voice shares the connection and leaves the original unchanged.
        slow = voice.with_options(speed=0.8)
        for name, speaker in (("voice", voice), ("slow", slow)):
            audio = await speaker.speak("Hello from vocalbin!")
            print(f"{name}: {len(audio.data)} bytes, {speaker.options.speed=}")

        try:
            slow.with_options("aura-2-thalia-en")
        except ValidationError as error:
            print(f"rejected before any request: {error.errors()[0]['msg']}")


if __name__ == "__main__":
    asyncio.run(main())
