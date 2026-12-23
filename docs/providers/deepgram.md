# Deepgram

Install `vocalbin[deepgram]`. Reads `DEEPGRAM_API_KEY`.

## Voice

```python
from collections.abc import AsyncIterator

from vocalbin import deepgram


async def answer(text: AsyncIterator[str]) -> None:
    async with deepgram.Voice("aura-2-thalia-en") as voice:
        await voice.warm_up()  # optional: keep a socket open for this voice
        async with voice.speak(text) as speech:
            async for chunk in speech:
                await send_to_player(chunk)
```

At Deepgram the voice ID includes the model and the language. Editors complete the
Aura 2 voices. IDs beginning with `flux-` select the newer Flux family; see
[migrate to Flux TTS](../guides/migrate-to-flux-tts.md) for voices to try.

| Option | Values |
| --- | --- |
| `format` | PCM (default), µ-law, A-law, WAV, MP3, Opus, AAC or FLAC |
| `speed`, `expressivity`, `normalize_volume` | Flux only |

A complete text has at most 2000 characters.

vocalbin chooses the transport. Text that arrives in chunks uses a WebSocket, and so
does everything after `warm_up()`; a complete text otherwise uses one HTTP request.
Compressed formats and WAV exist over HTTP only, so they wait for the complete text.
See [latency](../guides/latency.md#reuse-a-prepared-connection) for how sockets are
reused and [when Deepgram speaks](../guides/latency.md#when-deepgram-speaks).

## Transcriber

One transcriber listens to recordings with Nova and to live audio with Flux. Without
`model=` it picks the model that fits the call.

| Option | Applies to |
| --- | --- |
| `model`, `language`, `keyterms` | both |
| `smart_format`, `punctuate`, `paragraphs`, `utterances`, `diarize`, `filler_words`, `numerals`, `profanity_filter`, `detect_language` | recordings |
| `turn_detection` | live audio |

### Recordings

```python
from pathlib import Path

from vocalbin import deepgram


async def transcribe(recording: Path) -> str:
    async with deepgram.Transcriber(smart_format=True) as transcriber:
        return (await transcriber.listen(recording)).text
```

Models are `nova-3` (default), `nova-3-general`, `nova-3-medical` and `nova-2`.
`language` is one code, or `"multi"` for a recording that mixes languages. `keyterms`
need Nova 3. The returned `deepgram.Transcript` adds `confidence`,
`detected_language` and `request_id`.

Files are uploaded in chunks of 64 KiB, read off the event loop. Headerless µ-law and
A-law recordings need an `Audio` whose format names the `sample_rate`.

### Live audio

```python
from vocalbin import LiveAudio, deepgram
from vocalbin.deepgram import events


async def follow(microphone: LiveAudio) -> None:
    async with (
        deepgram.Transcriber(language=["de", "en"]) as transcriber,
        transcriber.listen(microphone) as turns,
    ):
        async for event in turns:
            match event:
                case events.TurnEnd(transcript=transcript, languages=languages):
                    print(languages, transcript)
```

English, which is also the default, uses `flux-general-en`. Any other language, or
several, use `flux-general-multi` with these languages as hints. Encodings are
`pcm_s16le`, `mulaw` and `alaw`.

`vocalbin.deepgram.events` extends the shared events with `turn_index`, `words`
including their timings, `end_of_turn_confidence`, `languages` and
`languages_hinted`. Code written against `vocalbin.events` works unchanged. Notices
from Deepgram arrive as `StreamWarning` and do not end the transcription.

`turn_detection=deepgram.TurnDetection(...)` tunes the turns:

| Field | Range | Default |
| --- | --- | --- |
| `eot_threshold` | `0.5` to `0.9` | `0.7` |
| `eager_eot_threshold` | `0.3` to `0.9`, at most `eot_threshold` | off |
| `eot_timeout_ms` | `500` to `60000` | Deepgram's |

`TurnEagerEnd` and `TurnResume` arrive only with an `eager_eot_threshold`.
