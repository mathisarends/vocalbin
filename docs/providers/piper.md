# Piper

[Piper](https://github.com/OHF-Voice/piper1-gpl) is a local, offline
text-to-speech engine. Install `vocalbin[piper]`, download a voice model, and
pass its path or set `PIPER_MODEL_PATH` (and optionally `PIPER_CONFIG_PATH`):

```python
from vocalbin.piper import Client


async def speak() -> None:
    async with Client("voices/en_US-lessac-medium.onnx") as client:
        await client.connect()  # load the model now, off the event loop
        tts = client.tts(length_scale=1.1)

        audio = await tts.generate("Hello from vocalbin!")

        async with tts.stream("This text is streamed.") as speech:
            async for chunk in speech:
                await send_to_player(chunk)
```

Creating a client never loads the model. `connect()` loads it once in a worker
thread; without it the first synthesis does. Output is raw 16-bit PCM at the
voice's sample rate, reported on `audio.format` and `speech.format`.

Streaming synthesizes in a background thread and keeps at most
`max_buffer_chunks` pending chunks (default `2`). The thread waits when that
buffer is full; leaving the stream wakes it and releases queued audio. A chunk
already being synthesized must finish before teardown completes.

## Voices and options

Any locally installed Piper voice model (`.onnx` + `.onnx.json`). `speaker_id`
selects a speaker for multi-speaker models; `length_scale`, `noise_scale`, and
`noise_w_scale` tune speaking rate and expressiveness.
