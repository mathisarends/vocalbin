r"""Follow a conversation turn by turn. Run with:

uv run --extra realtime --with sounddevice \
    python -m examples.openai.realtime.semantic_vad
"""

import asyncio
from contextlib import suppress

from dotenv import load_dotenv

from examples.microphone import microphone
from examples.openai.realtime.terminal import RealtimeTerminal
from vocalbin import events
from vocalbin.openai import SemanticVad, Transcriber

load_dotenv()


async def main() -> None:
    turn_detection = SemanticVad(eagerness="medium")
    with RealtimeTerminal(
        title="Live transcription · Semantic VAD", fields=["transcript"]
    ) as terminal:
        async with (
            Transcriber(language="de", turn_detection=turn_detection) as transcriber,
            transcriber.listen(microphone()) as turns,
        ):
            async for event in turns:
                match event:
                    case events.Connected():
                        terminal.update(status="Ready")
                    case events.TurnStart():
                        terminal.update(status="Listening")
                    case events.TurnUpdate(transcript=transcript):
                        terminal.update(status="Transcribing", transcript=transcript)
                    case events.TurnEnd(transcript=transcript):
                        terminal.commit("transcript", transcript)
                        terminal.update(status="Ready")


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        asyncio.run(main())
