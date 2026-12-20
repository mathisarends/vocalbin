# Cartesia

Install `vocalbin[cartesia]`. Reads `CARTESIA_API_KEY`.

## Text to speech

The client shares one WebSocket between all text-to-speech streams; Cartesia runs
them concurrently on it.

```python
from collections.abc import AsyncIterator

from vocalbin.cartesia import Client, Voice, WavOutputFormat


async def speak(text_chunks: AsyncIterator[str]) -> None:
    async with Client() as client:
        await client.connect()  # optional: open the socket up front
        tts = client.tts(voice_id=Voice.SKYLAR_FRIENDLY_GUIDE, language="en")

        wav = await tts.generate("Hello!", output_format=WavOutputFormat())

        async with tts.stream(text_chunks) as speech:  # text as it arrives
            async for chunk in speech:
                await send_to_player(chunk)
```

`voice_id` is required. `Voice` maps Cartesia's published voice names to their
UUIDs; raw UUID strings remain supported. Refresh the checked-in mapping after
Cartesia adds or renames voices:

```console
uv run --extra cartesia python scripts/generate_voices.py
```

`stream()` takes a complete text or an async iterable of text chunks, and
`session()` adds `flush()` for manual control. Both require
`output_format=RawOutputFormat()` (the default), which is raw 16-bit PCM.
`connect()` only moves the socket setup ahead of the first request; it does not
synthesize speech. A stream that is left early cancels its generation on the
server. `max_buffer_delay_ms` and `timeout_seconds` apply to these WebSocket
requests only, not to `generate()`.

## Live speech to text

`client.stt()` uses the Ink 2 model with built-in turn detection:

```python
from collections.abc import AsyncIterator

from vocalbin import events
from vocalbin.cartesia import Client


async def transcribe(client: Client, audio: AsyncIterator[bytes]) -> None:
    stt = client.stt(sample_rate=16_000)
    async with stt.listen(audio) as turns:
        async for event in turns:
            match event:
                case events.TurnUpdate(transcript=transcript):
                    print(transcript)
                case events.TurnEnd(transcript=transcript):
                    print(f"final: {transcript}")
```

The default input is mono `pcm_s16le` at 16 kHz. Audio should arrive at
realtime speed in small chunks (Cartesia recommends about 100 ms). Ink 2
currently supports English only. Cartesia does not expose Ink 2 through its
batch endpoint, so this handle has no `transcribe()`.

## Models and formats

**Text to speech**: `sonic-3.5`, `sonic-3`, dated model snapshots, and
`sonic-latest`; output containers `raw` (16-bit PCM, WAV, µ-law or A-law
encoding), `wav`, and `mp3`. WebSocket streaming via `stream()` or `session()`
requires the `raw` container.

**Speech to text**: `ink-2` over realtime WebSockets with native turn detection.
Input encodings are `pcm_s16le`, `pcm_s32le`, `pcm_f16le`, `pcm_f32le`,
`pcm_mulaw`, and `pcm_alaw`.
