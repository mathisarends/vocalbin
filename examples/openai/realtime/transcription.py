r"""Transcribe one spoken turn. Run with:

uv run --extra realtime --with sounddevice \
    python -m examples.openai.realtime.transcription
"""

import asyncio

from dotenv import load_dotenv

from examples.microphone import microphone
from vocalbin.openai import Transcriber

load_dotenv()


async def main() -> None:
    async with Transcriber(language="de") as transcriber:
        print("Speak…")
        print((await transcriber.listen(microphone())).text)


if __name__ == "__main__":
    asyncio.run(main())
