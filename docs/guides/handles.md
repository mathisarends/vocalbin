# Clients, handles and results

Every provider is used in three steps: one client owns the connection, a handle
carries options, and a call does the work.

```python
from vocalbin import openai


async def speak() -> bytes:
    async with openai.Client() as client:  # owns the connections
        tts = client.tts(voice="marin")  # carries the options
        audio = await tts.generate("Hello from vocalbin!")  # does the work
    return audio.data
```

Create the client once per application and reuse it. Handles are cheap and share
its connections.

## Install and authenticate

The base package covers OpenAI and ElevenLabs. Other capabilities are extras:

```bash
uv add vocalbin
uv add "vocalbin[cartesia]"  # Cartesia TTS and realtime STT
uv add "vocalbin[deepgram]"  # Deepgram Nova 3, Flux and Aura 2
uv add "vocalbin[piper]"     # Piper local/offline TTS
uv add "vocalbin[realtime]"  # OpenAI realtime with your own audio input
uv add "vocalbin[audio]"     # OpenAI realtime plus microphone input
```

Each provider reads its API key from the process environment:
`OPENAI_API_KEY`, `CARTESIA_API_KEY`, `DEEPGRAM_API_KEY` or
`ELEVENLABS_API_KEY`. An explicit `Client(api_key=...)` takes precedence. Piper
needs no key.

vocalbin never reads a `.env` file on its own. Call `load_dotenv()` in your
application if you keep keys in one.

## Options

Options are plain keyword arguments, typed per provider and validated when the
handle is created.

```python
tts = client.tts(voice="marin", speed=1.1)

await tts.generate("Hello")  # voice=marin, speed=1.1
await tts.generate("Hello", speed=0.9)  # one call only
calm = tts.with_options(instructions="Speak calmly.")  # a second handle
```

- An option that is not passed keeps the handle's value.
- Passing `None` selects the provider's default for that call.
- `handle.options` is the resolved, immutable configuration.

Known models, voices and formats are available as enums. Unknown model IDs are
forwarded as strings, so a newly released model works without an update.

## Results

`generate()` returns an `Audio`:

| Attribute | Content |
| --- | --- |
| `data` | the audio bytes |
| `format` | `AudioFormat` with `encoding`, `sample_rate`, `channels`, `container` |
| `content_type` | the matching MIME type |

`transcribe()` takes bytes or a path and returns a `Transcript` with `text` and
the untouched provider payload on `raw`.

```python
from pathlib import Path

stt = client.stt(language="en")
from_file = await stt.transcribe(Path("speech.wav"))
from_bytes = await stt.transcribe(audio.data, filename="speech.mp3")
```

## Errors

Provider failures are raised as `TextToSpeechError` or `SpeechToTextError`. Both
derive from `ProviderError`, which carries `provider`, `error_code`,
`status_code` and `request_id`, and from `VocalbinError`. Invalid arguments are
reported before a request is sent, as `ValueError` or pydantic's
`ValidationError`.

Network failures such as a refused or dropped connection are provider failures as
well. The original exception is available as `error.__cause__`.

```python
from vocalbin import ProviderError

try:
    audio = await tts.generate(text)
except ProviderError as error:
    log.warning("%s failed: %s (%s)", error.provider, error, error.request_id)
```
