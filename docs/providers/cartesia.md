# Cartesia

Install `vocalbin[cartesia]`. Reads `CARTESIA_API_KEY`.

## Voice

```python
from collections.abc import AsyncIterator

from vocalbin import cartesia


async def answer(text: AsyncIterator[str]) -> None:
    async with cartesia.Voice(cartesia.VoiceId.SKYLAR_FRIENDLY_GUIDE) as voice:
        await voice.warm_up()  # optional: open the socket up front
        async with voice.speak(text) as speech:
            async for chunk in speech:
                await send_to_player(chunk)
```

The voice is required. `VoiceId` maps Cartesia's published voice names to their
UUIDs; raw UUID strings work as well. Refresh the checked-in mapping after
Cartesia adds or renames voices:

```console
uv run --extra cartesia python scripts/generate_voices.py
```

| Option | Values |
| --- | --- |
| `model` | `sonic-3.5` (default), `sonic-3`, dated snapshots, `sonic-latest` |
| `format` | PCM (default), µ-law, A-law, WAV or MP3 |
| `language` | an ISO-639-1 code such as `de` |
| `speed`, `volume` | `0.6` to `1.5` and `0.5` to `2.0` |
| `emotion`, `pronunciation_dict_id` | see Cartesia's documentation |
| `max_buffer_delay_ms`, `timeout_seconds` | tuning of the WebSocket |

Headerless formats use one WebSocket that all voices of a connection share, and
Cartesia runs their speeches concurrently on it. WAV and MP3 use HTTP, which needs
the complete text first. `max_buffer_delay_ms` and `timeout_seconds` do not apply
there.

## Transcriber

Ink 2 listens to live audio with built-in turn detection. Cartesia offers it for live
audio only, so `cartesia.Transcriber` takes no recordings.

```python
from vocalbin import LiveAudio, cartesia, events


async def follow(microphone: LiveAudio) -> None:
    async with (
        cartesia.Transcriber(keyterms=["vocalbin"]) as transcriber,
        transcriber.listen(microphone) as turns,
    ):
        async for event in turns:
            if isinstance(event, events.TurnEnd):
                print(event.transcript)
```

Audio should arrive at realtime speed in small chunks; Cartesia recommends about
100 ms. Encodings are `pcm_s16le`, `pcm_s32le`, `pcm_f16le`, `pcm_f32le`, `mulaw` and
`alaw`. Ink 2 currently supports English only. Up to 100 `keyterms` with 1200
characters in total name the words to expect.

`turn_detection=cartesia.TurnDetection(...)` tunes the turns:

| Field | Range | Default |
| --- | --- | --- |
| `turn_start_threshold` | `0.5` to `0.9` | `0.8` |
| `turn_eager_end_threshold` | `0.3` to `0.6` | `0.4` |
| `turn_end_threshold` | `0.05` to `0.5` | `0.2` |
| `turn_end_timeout_ms` | `640` to `11200` | Cartesia's |

The thresholds must satisfy start > eager end > end.
