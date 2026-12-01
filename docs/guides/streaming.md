# Streaming speech

`stream()` hands out audio while it is being synthesized, so playback can start
before the whole text is spoken.

```python
from vocalbin.openai import TextToSpeechFormat

async with tts.stream("Hello!", response_format=TextToSpeechFormat.PCM) as speech:
    player.open(speech.format)  # your player; the format is known up front
    async for chunk in speech:
        await player.write(chunk)
```

The returned `SpeechStream` is an async iterator that knows its `AudioFormat`
before the first chunk. Every text-to-speech handle has it.

| Need | API |
| --- | --- |
| Await the complete audio | `await tts.generate(text)` |
| Receive audio as it arrives | `async with tts.stream(text) as speech`, then `async for chunk in speech` |
| Collect a stream into one `Audio` | `await speech.read()` |
| Stop from another task | `speech.cancel()` |
| Feed text while audio arrives | [`tts.stream(chunks)` or `tts.session()`](conversations.md#speak-while-the-text-is-written) |

Run `uv run python -m examples.getting_started.04_stream` for the minimal consumer.

## Pick a format you can play in pieces

Raw PCM can be played chunk by chunk: there is no header to parse and nothing to
decode. `speech.format.container` is `None` for such headerless audio.

## Stop early

Leaving the `async with` block ends the request at once, also when playback
stops early. From any other task, `speech.cancel()` does the same:

```python
speech = tts.stream(text)
playback = asyncio.create_task(play(speech))

await user_pressed_stop.wait()
speech.cancel()  # play() sees the stream end
await playback
```

Cancelling discards the output that has not been consumed yet. Plain
`async for chunk in tts.stream(...)` works too and cleans up when the stream is
exhausted. [`04_interrupt`](../../examples/applications/04_interrupt.py) is a
runnable version.

## Collect a stream

`await speech.read()` collects the whole stream into one `Audio`:

```python
audio = await tts.stream("Hello!").read()
```
