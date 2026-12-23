# Piper

[Piper](https://github.com/OHF-Voice/piper1-gpl) is a local, offline
text-to-speech engine. Install `vocalbin[piper]`, download a voice model, and
pass its path or set `PIPER_MODEL_PATH` (and optionally `PIPER_CONFIG_PATH`):

```python
from vocalbin import piper


async def speak() -> None:
    async with piper.Voice("voices/en_US-lessac-medium.onnx") as voice:
        await voice.warm_up()  # load the model now, off the event loop
        async with voice.speak("Hello from vocalbin!") as speech:
            async for chunk in speech:
                await send_to_player(chunk)
```

Creating a voice never loads the model. `warm_up()` loads it once in a worker
thread; without it the first speech does. Variants from `with_options()` share the
loaded model. Output is raw 16-bit PCM at the model's sample rate, reported on
`audio.format` and `speech.format`.

## Options

Any locally installed Piper voice model works (`.onnx` and `.onnx.json`).

| Option | Meaning |
| --- | --- |
| `speaker_id` | the speaker of a multi-speaker model |
| `length_scale` | speaking rate; larger is slower |
| `noise_scale`, `noise_w_scale` | variation of tone and rhythm |
| `max_buffer_chunks` | audio chunks synthesized ahead of the reader, default `2` |

Synthesis runs in a background thread, which waits when the buffer is full. Leaving
the speech wakes it and releases queued audio. A chunk already being synthesized must
finish before that completes.

`speak()` collects text chunks and speaks once the text is complete. Piper has no
transcriber.
