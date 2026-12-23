# Voices, transcribers and results

A `Voice` speaks and a `Transcriber` listens. Both hold their options and their
connection, and both are used the same way for every provider:

```python
from vocalbin import deepgram


async def round_trip() -> str:
    async with deepgram.Voice() as voice, deepgram.Transcriber() as transcriber:
        audio = await voice.speak("Hello from vocalbin!")
        transcript = await transcriber.listen(audio)
    return transcript.text
```

Create them once per application and reuse them. `async with` or
`await voice.aclose()` closes the connection.

## Install and authenticate

The base package covers OpenAI and ElevenLabs. Other capabilities are extras:

```bash
uv add vocalbin
uv add "vocalbin[cartesia]"
uv add "vocalbin[deepgram]"
uv add "vocalbin[piper]"     # local, offline
uv add "vocalbin[realtime]"  # live audio with OpenAI
```

Each provider reads its API key from the process environment:
`OPENAI_API_KEY`, `CARTESIA_API_KEY`, `DEEPGRAM_API_KEY` or
`ELEVENLABS_API_KEY`. An explicit `Voice(api_key=...)` takes precedence. Piper
needs no key.

vocalbin never reads a `.env` file on its own. Call `load_dotenv()` in your
application if you keep keys in one.

## Options

Options are plain keyword arguments, typed per provider and validated when the
object is created. `with_options()` derives a variant:

```python
voice = deepgram.Voice("flux-haley-en", speed=1.1)
lively = voice.with_options(expressivity=2)  # keeps haley and 1.1
other = lively.with_options("flux-jordan-en", speed=None)  # Deepgram's default speed
```

- An option that is not passed keeps its value. Passing `None` selects the
  provider's default.
- A variant shares the connection of the original and is cheap. Closing the original
  closes it for both; closing the variant does nothing.
- `voice.options` shows the resolved configuration.

Editors complete known models and voices. Other IDs are forwarded as strings, so a
newly released model works without an update.

These names mean the same everywhere: `model`, `format`, `speed`, `language`,
`keyterms` and `turn_detection`.

## Audio

`await voice.speak(text)` returns an `Audio`:

| Member | Content |
| --- | --- |
| `data` | the audio bytes |
| `format` | `AudioFormat` with `encoding`, `sample_rate`, `channels`, `container`, `bit_rate` |
| `content_type` | the matching MIME type |
| `save(path)` | writes the file; `.wav` adds the header that raw PCM lacks |

Every provider speaks 16-bit PCM at 24 kHz unless you ask for another format; Piper
uses the rate of its voice model. Request a format with an `AudioFormat` and leave out
what does not matter to you:

```python
from vocalbin import AudioFormat, Container, Encoding

mp3 = voice.with_options(format=AudioFormat(Encoding.MP3))
wav = voice.with_options(
    format=AudioFormat(Encoding.PCM_S16LE, container=Container.WAV)
)
```

`save()` never converts between codecs. It raises a `ValueError` when the suffix does
not match the audio.

## Transcripts

`listen()` takes a recording as a `Path` or an `Audio`. The transcript has `text` and
the untouched provider payload on `raw`.

```python
from pathlib import Path

from vocalbin import Audio, AudioFormat, Encoding

from_file = await transcriber.listen(Path("speech.mp3"))
from_bytes = await transcriber.listen(Audio(data, AudioFormat(Encoding.MP3)))
```

Live audio goes through the same method; see
[live conversations](conversations.md#listen-to-live-audio).

## Errors

Every failure at the provider is a `ProviderError`, which carries `provider`,
`error_code`, `status_code` and `request_id`. That includes network failures such as a
refused or dropped connection. The original exception is available as
`error.__cause__`.

```python
from vocalbin import ProviderError

try:
    audio = await voice.speak(text)
except ProviderError as error:
    log.warning("%s failed: %s (%s)", error.provider, error, error.request_id)
```

Invalid arguments are reported before a request is sent, as `ValueError` or
pydantic's `ValidationError`. Errors raised by your own text or audio source reach you
unchanged.
