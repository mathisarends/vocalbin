"""Runnable Piper text-to-speech example.

Run with a valid PIPER_MODEL_PATH (and optional PIPER_CONFIG_PATH) environment
variable pointing at a downloaded Piper voice:

    uv run --extra piper python examples/piper/text_to_speech.py

Generated audio is written to examples/output/. Pass a custom text as the first
argument:

    uv run --extra piper python examples/piper/text_to_speech.py "Ein anderer Text"
"""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from vocalbin import piper

load_dotenv()

OUTPUT = Path(__file__).parent.parent / "output" / "piper.wav"


async def main() -> None:
    text = sys.argv[1] if len(sys.argv) > 1 else "Hallo aus vocalbin mit Piper!"
    async with piper.Voice() as voice:
        await voice.warm_up()
        audio = await voice.speak(text)
        audio.save(OUTPUT)
        print(f"complete: {len(audio.data)} bytes at {audio.format.sample_rate} Hz")

        async with voice.with_options(length_scale=1.2).speak(text) as speech:
            async for chunk in speech:
                print(f"slower: +{len(chunk)} bytes")


if __name__ == "__main__":
    asyncio.run(main())
