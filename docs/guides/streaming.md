# Streaming speech

`speak()` returns a `Speech`. Await it for the complete audio, or iterate it to start
playback before the whole text is spoken.

```python
async with voice.speak("Hello!") as speech:
    player.open(speech.format)  # your player; the format is known up front
    async for chunk in speech:
        await player.write(chunk)
```

| Need | API |
| --- | --- |
| The complete audio | `await voice.speak(text)` |
| Audio as it arrives | `async with voice.speak(text) as speech`, then `async for chunk in speech` |
| Stop from another task | `speech.cancel()` |
| Speak while the text is written | [`voice.speak(chunks)`](conversations.md#speak-while-the-text-is-written) |

[`04_stream`](../../examples/getting_started/04_stream.py) is the minimal consumer.

Nothing is sent before you await or iterate. A `Speech` is used once; call `speak()`
again to repeat it.

## Pick a format you can play in pieces

The default, raw PCM, can be played chunk by chunk: there is no header to parse and
nothing to decode. `speech.format.container` is `None` for such headerless audio.

## Stop early

Leaving the `async with` block ends the request at once, also when playback
stops early. From any other task, `speech.cancel()` does the same:

```python
speech = voice.speak(text)
playback = asyncio.create_task(play(speech))

await user_pressed_stop.wait()
speech.cancel()  # play() sees the speech end
await playback
```

Cancelling discards the audio that has not been consumed yet. Plain
`async for chunk in voice.speak(...)` works too and cleans up when the speech is
exhausted. [`03_interrupt`](../../examples/applications/03_interrupt.py) is a
runnable version.
