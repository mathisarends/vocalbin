"""Run with: uv run python -m examples.getting_started.03_options"""

import asyncio

from dotenv import load_dotenv
from pydantic import ValidationError

from vocalbin.openai import Client, TextToSpeechModel

load_dotenv()


async def main() -> None:
    async with Client() as client:
        tts = client.tts(voice="marin", speed=1.1)
        calm = tts.with_options(instructions="Speak calmly.")

        handle = await tts.generate("Hello!")
        override = await tts.generate("Hello!", speed=0.9)
        derived = await calm.generate("Hello!")
        for name, audio in (
            ("handle", handle),
            ("override", override),
            ("derived", derived),
        ):
            print(f"{name}: {len(audio.data)} bytes")

        # The handle and everything derived from it stay unchanged.
        print(f"tts:  speed={tts.options.speed} {tts.options.instructions=}")
        print(f"calm: speed={calm.options.speed} {calm.options.instructions=}")

        try:
            calm.with_options(model=TextToSpeechModel.TTS_1)
        except ValidationError as error:
            print(f"rejected before any request: {error.errors()[0]['msg']}")


if __name__ == "__main__":
    asyncio.run(main())
