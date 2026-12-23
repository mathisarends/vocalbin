# Ports and shared connections

## Depend on a port

Application code can depend on two small abstract base classes instead of on a
provider:

| Port | Method | Implemented by |
| --- | --- | --- |
| `Voice` | `speak(text)`, `warm_up()` | Cartesia, Deepgram, ElevenLabs, Piper |
| `Transcriber[Recording]` | `listen(recording)` | OpenAI, Deepgram, ElevenLabs |
| `Transcriber[LiveAudio]` | `listen(live_audio)` | OpenAI, Deepgram, Cartesia |

Both have `aclose()` and work with `async with`.

```python
from vocalbin import Recording, Transcriber, Voice


async def echo(voice: Voice, transcriber: Transcriber[Recording], text: str) -> str:
    return (await transcriber.listen(await voice.speak(text))).text
```

The type parameter says what a transcriber can listen to. A type checker therefore
rejects `cartesia.Transcriber()` here, because Cartesia listens to live audio only.

Provider-specific options stay where the object is created. The port carries only what
all providers share.

## Bring your own SDK object

Every remote provider accepts its own SDK object. Use this to configure a `base_url`,
timeouts, retries or a proxy, and to share one connection pool between a voice and a
transcriber:

```python
import httpx2

from vocalbin import elevenlabs

headers = {"xi-api-key": key}
async with httpx2.AsyncClient(headers=headers, proxy=proxy) as http:
    voice = elevenlabs.Voice(voice_id, http=http)
    transcriber = elevenlabs.Transcriber(http=http)
```

An injected object stays yours: vocalbin neither loads credentials for it nor closes
it.

| Provider | Argument | Object |
| --- | --- | --- |
| OpenAI | `sdk=` | `openai.AsyncOpenAI` |
| Cartesia | `sdk=` | `cartesia.AsyncCartesia` |
| Deepgram | `sdk=` | `deepgram.AsyncDeepgramClient` |
| ElevenLabs | `http=` | `httpx2.AsyncClient` with an `xi-api-key` header |
| Piper | first argument | an already loaded `piper.PiperVoice` |

For calls vocalbin does not cover, `voice.sdk` and `transcriber.sdk` (`http` for
ElevenLabs) expose the object in use. When configuring `http_client=` on
`AsyncOpenAI`, use an `httpx2.AsyncClient`.
