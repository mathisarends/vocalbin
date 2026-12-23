# Live conversations

A live conversation needs two things beyond plain streaming: speech that starts
before the text is complete, and transcription that knows when a turn is over.

## Speak while the text is written

`speak()` also takes an async iterable of text, such as the output of an LLM:

```python
async with voice.speak(llm_answer) as speech:
    async for chunk in speech:
        await player.write(chunk)
```

Cartesia and Deepgram start speaking before the text is complete. The other providers
have no incremental input, so their voices collect the text and speak once it ends.
Keep the spaces between chunks: they are joined as they are.

## Listen to live audio

Wrap any async iterable of audio chunks in `LiveAudio` and say what it contains. The
encoding defaults to 16-bit mono PCM:

```python
from vocalbin import Encoding, LiveAudio

microphone = LiveAudio(microphone_chunks, sample_rate=16_000)
phone_call = LiveAudio(call_chunks, sample_rate=8_000, encoding=Encoding.MULAW)
```

Send audio at realtime speed in small chunks of 20 to 100 ms. vocalbin does not record
audio itself; [`examples/microphone.py`](../../examples/microphone.py) is a microphone
you can copy.

Await `listen()` for a single turn, such as one voice command. It returns as soon as
the speaker has finished, and stops listening:

```python
command = await transcriber.listen(microphone)
print(command.text)  # empty if the audio ended without speech
```

## Follow the turns

Iterate it to follow the whole conversation. The events are shared by all providers:

```python
from vocalbin import events

async with transcriber.listen(microphone) as turns:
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

`transcript` is empty when a provider reports no text for an event. OpenAI sends no
`TurnEagerEnd` and `TurnResume`. Providers may extend these events with their own
fields; code written against `vocalbin.events` works unchanged.

`turn_detection=` tunes when a turn ends. Its fields differ per provider and are
described on the provider pages.

## Put it together

Listening, replying and letting the user interrupt (barge-in), without naming a
provider:

```python
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

from vocalbin import LiveAudio, Speech, Transcriber, Voice, events


async def converse(
    transcriber: Transcriber[LiveAudio],
    voice: Voice,
    microphone: LiveAudio,
    reply: Callable[[str], AsyncIterator[str]],  # your LLM
    play: Callable[[bytes], Awaitable[None]],  # your speaker
) -> None:
    async def speak(speech: Speech) -> None:
        async with speech:
            async for chunk in speech:
                await play(chunk)

    speech: Speech | None = None
    async with asyncio.TaskGroup() as tasks, transcriber.listen(microphone) as turns:
        async for event in turns:
            match event:
                case events.TurnStart() if speech is not None:
                    speech.cancel()
                case events.TurnEnd(transcript=transcript):
                    speech = voice.speak(reply(transcript))
                    tasks.create_task(speak(speech))
```

[`05_voice_turn`](../../examples/applications/05_voice_turn.py) runs one
turn with a real microphone and speaker.
