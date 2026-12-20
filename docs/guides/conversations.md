# Live conversations

A live conversation needs two things beyond plain streaming: speech that starts
before the text is complete, and transcription that knows when a turn is over.
Cartesia and Deepgram offer both.

## Speak while the text is written

`stream()` also takes an async iterable of text chunks. Feed phrases rather than
single LLM tokens; they sound more natural and stay within provider limits.

```python
async with tts.stream(llm_phrases) as speech:
    async for chunk in speech:
        await player.write(chunk)
```

`session()` is the duplex version for full control. Text goes in while audio comes
out, and you decide when the provider synthesizes. Entering the session starts the
request, so text is forwarded as soon as it is sent:

```python
async with tts.session() as speech:
    await speech.send("The first sentence is spoken right away. ")
    await speech.flush()  # synthesize what was sent so far
    await speech.send("The second one follows.")
    await speech.finish()  # no more text
    async for chunk in speech:
        await player.write(chunk)
```

## Follow the turns

`listen()` takes an async iterable of audio chunks and returns a stream of events
shared by all providers. Send audio at realtime speed in small chunks.

```python
from vocalbin import events

async with stt.listen(microphone_chunks) as turns:
    async for event in turns:
        match event:
            case events.TurnUpdate(transcript=transcript):
                print("...", transcript)
            case events.TurnEnd(transcript=transcript):
                print("final:", transcript)
```

| Event | Meaning |
| --- | --- |
| `Connected` | the session is ready |
| `TurnStart` | the user started speaking |
| `TurnUpdate` | a newer transcript of the running turn |
| `TurnEagerEnd` | the turn is probably over; a chance to prepare the reply early |
| `TurnResume` | the user kept speaking after all; discard the prepared reply |
| `TurnEnd` | the turn is over and the transcript is final |

`transcript` is empty when a provider reports no text for an event. Every event has
a `type` from `events.EventType`.

Providers may extend these events with their own fields. Code written against
`vocalbin.events` works unchanged.

## Put it together

Listening, replying and letting the user interrupt (barge-in), without naming a
provider:

```python
import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable

from vocalbin import (
    IncrementalTextToSpeech,
    SpeechStream,
    StreamingSpeechToText,
    events,
)


async def converse(
    stt: StreamingSpeechToText,
    tts: IncrementalTextToSpeech,
    microphone: AsyncIterable[bytes],
    reply: Callable[[str], AsyncIterator[str]],  # your LLM
    play: Callable[[bytes], Awaitable[None]],  # your speaker
) -> None:
    async def speak(speech: SpeechStream) -> None:
        async with speech:
            async for chunk in speech:
                await play(chunk)

    speech: SpeechStream | None = None
    async with asyncio.TaskGroup() as tasks, stt.listen(microphone) as turns:
        async for event in turns:
            match event:
                case events.TurnStart() if speech is not None:
                    speech.cancel()
                case events.TurnEnd(transcript=transcript):
                    speech = tts.stream(reply(transcript))
                    tasks.create_task(speak(speech))
```

[`06_voice_turn`](../../examples/applications/06_voice_turn.py) runs one
turn with a real microphone and speaker.
