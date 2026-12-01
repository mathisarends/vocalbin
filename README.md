# vocalbin

[![PyPI version](https://img.shields.io/pypi/v/vocalbin?style=for-the-badge&logo=pypi&logoColor=white&color=3776AB)](https://pypi.org/project/vocalbin/)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://github.com/mathisarends/vocalbin/blob/main/pyproject.toml)
[![CI status](https://img.shields.io/github/actions/workflow/status/mathisarends/vocalbin/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/mathisarends/vocalbin/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=for-the-badge)](https://github.com/mathisarends/vocalbin/blob/main/LICENSE)

Typed, async speech for Python in which every provider has the same shape.

OpenAI, Cartesia, Deepgram, ElevenLabs and Piper are each one client that hands out
handles. Audio, transcripts, turn events, streams and errors are shared by all of
them, while what makes a provider special stays a typed option on its handle.

Python **3.13+**, Pydantic v2. Provider SDKs beyond OpenAI are optional extras.

## Speak and transcribe

```bash
uv add vocalbin
```

```python
import asyncio
from pathlib import Path

from vocalbin.openai import Client


async def main() -> None:
    async with Client() as client:  # OPENAI_API_KEY
        tts = client.tts(voice="marin", instructions="Speak calmly.")
        audio = await tts.generate("Hello from vocalbin!")
        Path("hello.mp3").write_bytes(audio.data)

        stt = client.stt(language="en")
        transcript = await stt.transcribe(Path("hello.mp3"))
        print(transcript.text)


asyncio.run(main())
```

The client owns the connection: create it once and reuse it. A handle, from `tts()`
or `stt()`, carries validated options and is immutable. The call does the work.
`audio.format` describes the bytes, and `transcript.raw` keeps the provider's
untouched payload.

Override options for one call, or derive a second handle:

```python
await tts.generate("Hello", speed=0.9)  # this call only
excited = tts.with_options(instructions="Speak with excitement.")
```

Invalid options fail before a request is sent. Everything that fails at the
provider is a `ProviderError` with `provider`, `status_code` and `request_id`; see
[clients, handles and results](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/handles.md).

## Every provider has the same shape

### Stream audio and stop it

```python
async with tts.stream("A longer text to speak.") as speech:
    player.open(speech.format)  # known before the first chunk
    async for chunk in speech:
        await player.write(chunk)
```

Leaving the block ends the request, also when playback stops early.
`speech.cancel()` does the same from any other task, for example when the user
interrupts. See
[streaming](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/streaming.md).

### Speak while the text is being written

Cartesia and Deepgram take text as it arrives, such as the phrases of an LLM.
`session()` does the same under your control:

```python
from vocalbin import deepgram

async with deepgram.Client() as client:
    tts = client.tts()

    async with tts.stream(llm_phrases) as speech:  # an async iterable of text
        async for chunk in speech:
            await player.write(chunk)

    async with tts.session() as speech:
        await speech.send("Spoken right away. ")
        await speech.flush()
        await speech.send("Followed by this.")
        await speech.finish()
        async for chunk in speech:
            await player.write(chunk)
```

### Follow a conversation turn by turn

`listen()` turns live audio into turn events that are the same for every provider:

```python
from vocalbin import events

stt = client.streaming_stt(sample_rate=16_000)

async with stt.listen(microphone_chunks) as turns:  # an async iterable of bytes
    async for event in turns:
        match event:
            case events.TurnStart():
                speech.cancel()  # the user interrupts
            case events.TurnUpdate(transcript=transcript):
                print("...", transcript)
            case events.TurnEnd(transcript=transcript):
                print("final:", transcript)
```

[Live conversations](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/conversations.md)
puts listening, replying and interrupting together in one loop.

### Depend on a capability, not a provider

Handles implement small abstract base classes. Only the place that creates the
handle knows the provider:

```python
from vocalbin import TextToSpeech


async def announce(tts: TextToSpeech, text: str) -> bytes:
    return (await tts.generate(text)).data


await announce(openai_client.tts(voice="marin"), "Hello")
await announce(deepgram_client.tts(), "Hello")
```

## Choose a provider

| Provider | Install | Speak | From text chunks | Transcribe | Listen live |
| --- | --- | :---: | :---: | :---: | :---: |
| [OpenAI](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/openai.md) | `vocalbin` | ✓ | | ✓ | ✓ ¹ |
| [Cartesia](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/cartesia.md) | `vocalbin[cartesia]` | ✓ | ✓ | | ✓ |
| [Deepgram](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/deepgram.md) | `vocalbin[deepgram]` | ✓ | ✓ | ✓ | ✓ |
| [ElevenLabs](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/elevenlabs.md) | `vocalbin` | ✓ | | ✓ | |
| [Piper](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/piper.md) (local) | `vocalbin[piper]` | ✓ | | | |

¹ Live transcription and translation are separate
[realtime sessions](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/realtime.md)
with their own events. They need `vocalbin[realtime]`, or `vocalbin[audio]` to
include microphone input.

## Explore the library

Read the [documentation on GitHub](https://github.com/mathisarends/vocalbin/blob/main/docs/index.md).
The guides go from simple to advanced:

| Task | Guide |
| --- | --- |
| Set options, read results and handle errors | [Clients, handles and results](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/handles.md) |
| Play audio as it arrives | [Streaming](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/streaming.md) |
| Swap providers or bring your own SDK client | [Ports and shared clients](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/ports.md) |
| Build a voice conversation with interruptions | [Live conversations](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/conversations.md) |
| Transcribe or translate live with OpenAI | [OpenAI realtime](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/realtime.md) |
| Reduce the time to first audio | [Latency](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/latency.md) |

The [API reference](https://github.com/mathisarends/vocalbin/blob/main/docs/reference/api.md)
summarizes the public API;
[executable examples](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/examples.md)
form a learning path from a first sentence to a full voice turn.

vocalbin 0.x may change its API between minor versions. Read the
[changelog](https://github.com/mathisarends/vocalbin/blob/main/CHANGELOG.md)
before upgrading. For contributions and release checks, see
[development](https://github.com/mathisarends/vocalbin/blob/main/docs/contributing/development.md).

Released under the [MIT License](https://github.com/mathisarends/vocalbin/blob/main/LICENSE).
