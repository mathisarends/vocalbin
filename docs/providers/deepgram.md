# Deepgram

Install `vocalbin[deepgram]`. Reads `DEEPGRAM_API_KEY`. The client offers three
handles: `tts()` for Aura and Flux TTS, `stt()` for complete recordings with Nova, and
`streaming_stt()` for live conversations with Flux.

## Speech to text

```python
from pathlib import Path

from vocalbin.deepgram import Client


async def transcribe(audio: Path) -> str:
    async with Client() as client:
        stt = client.stt(smart_format=True)
        transcript = await stt.transcribe(audio, keyterms=["vocalbin"])
    return transcript.text
```

File uploads read bounded 64 KiB chunks off the event loop and close the file
when the request finishes or is cancelled. For raw, headerless audio, supply
both `encoding` and `sample_rate`; omit both for containerized recordings.
`keyterms` are Nova 3 only. The returned `Transcript` adds `confidence`,
`detected_language` and `request_id`.

## Live speech to text

```python
from collections.abc import AsyncIterator

from vocalbin import events
from vocalbin.deepgram import Client


async def first_turn(client: Client, audio: AsyncIterator[bytes]) -> str:
    stt = client.streaming_stt(
        sample_rate=16000, eager_eot_threshold=0.6, eot_threshold=0.8
    )
    async with stt.listen(audio) as turns:
        async for event in turns:
            match event:
                case events.TurnEnd(transcript=transcript):
                    return transcript
    return ""
```

Flux emits the shared `Connected`, `TurnStart`, `TurnUpdate`, `TurnEagerEnd`,
`TurnResume` and `TurnEnd` events. Deepgram's versions
(`vocalbin.deepgram.events`) extend them with `turn_index`, `words` (including
their timings) and `end_of_turn_confidence`, so code written against
`vocalbin.events` works unchanged. Non-fatal notices from Deepgram arrive as
`vocalbin.deepgram.events.StreamWarning` and do not end the stream.
`eager_eot_threshold` must not exceed `eot_threshold` (default `0.7`).

`flux-general-multi` follows several languages on one connection.
`language_hints` narrow down which ones to expect, and every turn reports what
was heard in `languages` and the hints in effect in `languages_hinted`. `flux-general-en` rejects hints before connecting.

```python
from collections.abc import AsyncIterator

from vocalbin.deepgram import Client, StreamingSpeechToTextModel, events


async def follow(client: Client, audio: AsyncIterator[bytes]) -> None:
    stt = client.streaming_stt(
        model=StreamingSpeechToTextModel.FLUX_GENERAL_MULTI,
        language_hints=["de", "en"],
    )
    async with stt.listen(audio) as turns:
        async for event in turns:
            match event:
                case events.TurnEnd(transcript=transcript, languages=languages):
                    print(languages, transcript)
```

## Text to speech

```python
from vocalbin.deepgram import Client, TextToSpeechModel


async def speak(client: Client) -> None:
    tts = client.tts(model=TextToSpeechModel.AURA_2_THALIA_EN)
    wav = await tts.generate("Hello from vocalbin!")

    await tts.connect()  # keep a socket open for these options
    async with tts.stream("Hello!") as speech:
        async for chunk in speech:
            await send_to_player(chunk)
```

`generate()` returns what the REST API produces, a WAV file by default.
`stream()` and `session()` use the WebSocket API, which carries headerless
`linear16`, `mulaw` or `alaw`; compressed encodings are rejected before
connecting.

Select a [Flux TTS voice](https://developers.deepgram.com/docs/flux-tts/voices)
with `client.tts(model="flux-haley-en")`. Model strings beginning with `flux-`
use Speak v2. Flux supports `speed` (0.5–1.5 in 0.05 steps), `expressivity`
(beta, integers from −2 to 2), and `normalize_volume` (on by default). For
`linear16` audio, Flux also supports `sample_rate=44100`.
See the [Flux TTS migration guide](../guides/migrate-to-flux-tts.md) for upgrade
steps and example voices.

Deepgram fixes voice and audio format per socket and carries one request at a
time:

- Without `connect()`, every stream opens and closes its own socket.
- After `tts.connect()`, streams with exactly that handle's options reuse one
  socket and run one after another; other options still use their own socket.
  Connect a second handle (`tts.with_options(...)`) to keep a second voice warm.
- An error, a cancellation or an early exit discards the socket so the next
  request starts cleanly.

For an unfinished Flux stream, vocalbin sends `Interrupt` before closing.
Playback position belongs to the audio player, so this interrupt omits the
playback offset.

### Flushing

For text chunks, `flush_on` decides when vocalbin sends a flush:
`FlushMode.END` (default) once at the end, `FlushMode.FIRST_CHUNK` additionally
right after the first chunk, `FlushMode.CHUNK` after every chunk. `session()` ignores `flush_on` and
synthesizes exactly where you call `flush()`.

Flux can produce audio before a flush. Each flush ends a Flux turn, and the
stream yields all of that turn's audio before it counts the turn as complete.

```python
from vocalbin.deepgram import FlushMode

tts = client.tts(flush_on=FlushMode.FIRST_CHUNK)
async with tts.stream(phrase_stream) as speech:
    async for chunk in speech:
        await send_to_player(chunk)
```

[Deepgram limits Aura flushes to 20 per 60 seconds](https://developers.deepgram.com/docs/tts-ws-flush).
vocalbin waits when that budget is exhausted, across all Aura streams of one
client. Feed phrases rather than individual LLM tokens, especially with
`flush_on=FlushMode.CHUNK`; frequent flushes can affect speech naturalness.

[The latency guide](../guides/latency.md) compares the policies.

## Models and formats

**Speech to text**: `nova-3`, `nova-3-general`, `nova-3-medical`, and `nova-2`
over REST.

**Live speech to text**: `flux-general-en` and `flux-general-multi` over the
realtime WebSocket with native turn detection. Input encodings are `linear16`,
`mulaw`, and `alaw`.

**Text to speech** uses Aura voices such as `aura-2-thalia-en` and Flux voices
such as `flux-haley-en`. REST encodings include `linear16`, `mulaw`, `alaw`, `mp3`,
`opus`, `flac`, and `aac`, optionally wrapped in a `wav` or `ogg` container.
`bit_rate` applies to the compressed encodings only.
