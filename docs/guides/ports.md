# Ports and shared clients

## Share one client

A client owns connections and credentials. Create it when the application starts,
pass handles to the code that needs them, and close it at shutdown with
`async with` or `await client.aclose()`.

## Depend on a capability

The handles implement small abstract base classes, the ports. Application code
can depend on one of them instead of on a provider:

| Port | Method | Implemented by |
| --- | --- | --- |
| `TextToSpeech` | `generate(text)`, `stream(text)` | every TTS handle |
| `IncrementalTextToSpeech` | `stream(text chunks)`, `session()` | Cartesia, Deepgram TTS handles |
| `SpeechToText` | `transcribe(audio)` | OpenAI, Deepgram, ElevenLabs STT handles |
| `StreamingSpeechToText` | `listen(audio chunks)` | Cartesia, Deepgram Flux handles |
| `Connectable` | `connect()` | Cartesia, Deepgram and Piper TTS handles; Cartesia and Piper clients |
| `AsyncClosable` | `aclose()`, `async with` | every client |

```python
from vocalbin import TextToSpeech


async def announce(tts: TextToSpeech, text: str) -> bytes:
    return (await tts.generate(text)).data
```

When a caller receives a TTS port and needs a provider option, pass the
provider's handle class to `as_provider()`. It returns the same handle with
the concrete type, so editors and type checkers know its keyword arguments.
Passing a different provider's class raises `TypeError` before synthesis.

```python
from vocalbin import IncrementalTextToSpeech, deepgram


def lively_voice(tts: IncrementalTextToSpeech) -> IncrementalTextToSpeech:
    flux = tts.as_provider(deepgram.TextToSpeech)
    return flux.with_options(
        model="flux-haley-en", speed=1.1, expressivity=1, normalize_volume=True
    )
```

`with_options()` creates a derived handle. To override settings for a single
turn on a Flux handle, use its typed `stream(text, expressivity=1)` or
`session(expressivity=1)` method.

## Bring your own SDK object

Every client accepts the provider's own SDK object, which lets you share one
configured instance (custom `base_url`, timeouts, retries, proxies). An injected
object stays owned by you: vocalbin neither loads credentials for it nor closes it.

```python
from openai import AsyncOpenAI

from vocalbin import openai

sdk = AsyncOpenAI(max_retries=5)
client = openai.Client(sdk_client=sdk)
# ... use client.tts() and client.stt(), then close it yourself:
await sdk.close()
```

| Provider | Argument | Object |
| --- | --- | --- |
| OpenAI | `sdk_client=` | `openai.AsyncOpenAI` |
| Cartesia | `sdk_client=` | `cartesia.AsyncCartesia` |
| Deepgram | `sdk_client=` | `deepgram.AsyncDeepgramClient` |
| ElevenLabs | `http_client=` | `httpx2.AsyncClient` with an `xi-api-key` header |
| Piper | `voice=` | an already loaded `piper.PiperVoice` |

For calls vocalbin does not cover, the remote clients expose the wrapped object as
`client.sdk`, or `client.http` for ElevenLabs. When configuring `http_client=` on
`AsyncOpenAI`, use an `httpx2.AsyncClient`.
