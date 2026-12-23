# vocalbin

[![PyPI version](https://img.shields.io/pypi/v/vocalbin?style=for-the-badge&logo=pypi&logoColor=white&color=3776AB)](https://pypi.org/project/vocalbin/)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://github.com/mathisarends/vocalbin/blob/main/pyproject.toml)
[![CI status](https://img.shields.io/github/actions/workflow/status/mathisarends/vocalbin/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/mathisarends/vocalbin/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=for-the-badge)](https://github.com/mathisarends/vocalbin/blob/main/LICENSE)

Typed, async speech for Python: a `Voice` speaks, a `Transcriber` listens.

OpenAI, Cartesia, Deepgram, ElevenLabs and Piper all work the same way. Audio,
transcripts, turn events and errors are shared by all of them, while what makes a
provider special stays a typed option.

Python **3.13+**, Pydantic v2. Provider SDKs beyond OpenAI are optional extras.

## Speak and transcribe

```bash
uv add "vocalbin[deepgram]"
```

```python
import asyncio

from vocalbin import deepgram


async def main() -> None:
    async with deepgram.Voice() as voice, deepgram.Transcriber() as transcriber:
        audio = await voice.speak("Hello from vocalbin!")  # DEEPGRAM_API_KEY
        audio.save("hello.wav")

        transcript = await transcriber.listen(audio)  # or Path("hello.wav")
        print(transcript.text)


asyncio.run(main())
```

A voice and a transcriber hold their options and their connection: create them once
and reuse them. `audio.format` describes the bytes, and `transcript.raw` keeps the
provider's untouched payload.

`with_options()` derives a variant that shares the connection:

```python
german = voice.with_options("aura-2-viktoria-de")
```

Invalid options fail before a request is sent. Everything that fails at the
provider is a `ProviderError` with `provider`, `status_code` and `request_id`; see
[voices, transcribers and results](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/voices-and-transcribers.md).

## One way to do each thing

### Await the result, or iterate it as it arrives

```python
audio = await voice.speak("Hello!")  # the complete audio

async with voice.speak("A longer text to speak.") as speech:
    player.open(speech.format)  # known before the first chunk
    async for chunk in speech:
        await player.write(chunk)
```

Leaving the block ends the request, also when playback stops early.
`speech.cancel()` does the same from any other task, for example when the user
interrupts. See
[streaming](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/streaming.md).

### Speak while the text is being written

`speak()` also takes an async iterable of text, such as the output of an LLM.
Cartesia and Deepgram start speaking before the text is complete:

```python
async with voice.speak(llm_answer) as speech:
    async for chunk in speech:
        await player.write(chunk)
```

### Listen to live audio

`listen()` takes a recording, or live audio from a microphone or a phone call. Await
it for one turn, or iterate it to follow the conversation:

```python
from vocalbin import LiveAudio, deepgram, events

transcriber = deepgram.Transcriber()
microphone = LiveAudio(microphone_chunks, sample_rate=16_000)

async with transcriber.listen(microphone) as turns:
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

### Depend on a voice, not on a provider

`vocalbin.Voice` and `vocalbin.Transcriber` are abstract base classes. Only the place
that creates the object knows the provider:

```python
from vocalbin import Voice


async def announce(voice: Voice, text: str) -> bytes:
    return (await voice.speak(text)).data


await announce(deepgram.Voice("aura-2-thalia-en"), "Hello")
await announce(piper.Voice("voices/en.onnx"), "Hello")
```

## Choose a provider

| Provider | Install | Speaks | Speaks while text arrives | Recordings | Live audio |
| --- | --- | :---: | :---: | :---: | :---: |
| [OpenAI](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/openai.md) | `vocalbin` | | | ✓ | ✓ ¹ |
| [Cartesia](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/cartesia.md) | `vocalbin[cartesia]` | ✓ | ✓ | | ✓ |
| [Deepgram](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/deepgram.md) | `vocalbin[deepgram]` | ✓ | ✓ | ✓ | ✓ |
| [ElevenLabs](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/elevenlabs.md) | `vocalbin` | ✓ | | ✓ | |
| [Piper](https://github.com/mathisarends/vocalbin/blob/main/docs/providers/piper.md) (local) | `vocalbin[piper]` | ✓ | | | |

¹ With `vocalbin[realtime]`. OpenAI's text-to-speech endpoint shuts down on 2027-01-06.

Every voice accepts text chunks; the providers without a check mark collect them
first. Recording from a microphone and playing audio are left to your application;
the [examples](https://github.com/mathisarends/vocalbin/blob/main/examples/microphone.py) show both.

## Explore the library

Read the [documentation on GitHub](https://github.com/mathisarends/vocalbin/blob/main/docs/index.md).
The guides go from simple to advanced:

| Task | Guide |
| --- | --- |
| Set options, read results and handle errors | [Voices, transcribers and results](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/voices-and-transcribers.md) |
| Play audio as it arrives | [Streaming](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/streaming.md) |
| Swap providers or bring your own SDK object | [Ports and shared connections](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/ports.md) |
| Build a voice conversation with interruptions | [Live conversations](https://github.com/mathisarends/vocalbin/blob/main/docs/guides/conversations.md) |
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
