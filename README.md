# 🎙️ vocalbin

![vocalbin — typed, async voice APIs](static/banner.png)

`vocalbin` is a small, typed, asynchronous wrapper around OpenAI, Cartesia,
Deepgram, ElevenLabs, and Piper speech APIs. Every provider is used the same
way (one client, option handles, audio and transcripts in one shape) while its
own options stay fully typed. It validates known model capabilities up front,
forwards future model IDs as strings, keeps the provider's raw response, and
stays independent of application-specific settings or domain code.

## Inhaltsverzeichnis

- [Installation](#installation)
- [The shape of the API](#the-shape-of-the-api)
- [OpenAI](#openai)
- [Cartesia](#cartesia)
- [Deepgram](#deepgram)
- [ElevenLabs](#elevenlabs)
- [Piper](#piper)
- [Realtime transcription](#realtime-transcription)
- [Realtime translation](#realtime-translation)
- [Supported models, voices and formats](#supported-models-voices-and-formats)
- [Examples](#examples)
- [Bring your own client](#bring-your-own-client)
- [Ports](#ports)
- [First-audio latency](#first-audio-latency)
- [Development](#development)
- [Releasing](#releasing)

## Installation

```bash
uv add vocalbin
```

Realtime support is optional so the base package does not install a WebSocket
stack:

```bash
uv add "vocalbin[realtime]"  # custom audio input
uv add "vocalbin[audio]"     # WebSockets plus microphone input
uv add "vocalbin[cartesia]"  # Cartesia TTS and realtime STT
uv add "vocalbin[deepgram]"  # Deepgram Nova 3, Flux and Aura 2
uv add "vocalbin[piper]"     # Piper local/offline TTS
```

Each provider reads its API key from the process environment
(`OPENAI_API_KEY`, `CARTESIA_API_KEY`, `DEEPGRAM_API_KEY`,
`ELEVENLABS_API_KEY`), or takes it as `Client(api_key=...)`. An explicit key
takes precedence, and an injected SDK client loads no credentials at all.
`vocalbin` never reads a `.env` file on its own: call `load_dotenv()` in your
application if you keep keys in one.

## The shape of the API

Every provider follows the same three steps: one **client** owns the
connection, a **handle** carries options, and a **call** does the work.

```python
from vocalbin import openai


async def speak() -> bytes:
    async with openai.Client() as client:  # one connection pool
        tts = client.tts(voice="marin")  # options, validated once
        audio = await tts.generate("Hallo aus vocalbin!")
    return audio.data
```

Create the client once per application and reuse it; handles are cheap and
share its connections. `client.tts()` and `client.stt()` exist on every
provider that offers them.

### Options

Options are plain keyword arguments, typed per provider and validated when the
handle is created. A call accepts the same keywords to override them once, and
`with_options()` derives a new handle. Handles are immutable.

```python
tts = client.tts(voice="marin", speed=1.1)

await tts.generate("Hello")  # voice=marin, speed=1.1
await tts.generate("Hello", speed=0.9)  # one call only
calm = tts.with_options(instructions="Speak calmly.")  # a second handle
```

An option that is not passed keeps the handle's value. Passing `None` selects
the provider's default for that call. `handle.options` is the resolved,
immutable configuration.

### Results

`generate()` returns an `Audio` with the bytes on `data` and an `AudioFormat`
(`encoding`, `sample_rate`, `channels`, `container`) on `format`;
`content_type` gives the matching MIME type. `transcribe()` returns a
`Transcript` with `text` and the untouched provider payload on `raw`.

### Streams

`stream()` returns a `SpeechStream`: an async iterator of audio chunks that
already knows its format and releases the request when it is left.

```python
async with tts.stream("Hello!", response_format=TextToSpeechFormat.PCM) as speech:
    player.open(speech.format)  # your player; the format is known up front
    async for chunk in speech:
        await player.write(chunk)
```

Leaving the `async with` block ends the request immediately, also when playback
stops early. `speech.cancel()` does the same from any other task, for example
when the user interrupts, and `await speech.read()` collects the whole stream
into one `Audio`. Plain `async for chunk in tts.stream(...)` works too.

Providers that accept text while they speak take an async iterable of text
chunks in `stream()` and offer a duplex `session()` for full control:

```python
async with tts.session() as speech:
    await speech.send("The first sentence is spoken right away. ")
    await speech.flush()  # synthesize what was sent so far
    await speech.send("The second one follows.")
    await speech.finish()  # no more text
    async for chunk in speech:
        await player.write(chunk)
```

Live speech to text mirrors this: `stt.listen(audio)` takes an async iterable
of audio chunks and returns a stream of turn events shared by all providers
(`vocalbin.events`).

### Errors

Provider failures are raised as `TextToSpeechError` or `SpeechToTextError`.
Both derive from `ProviderError`, which carries `provider`, `error_code`,
`status_code` and `request_id`, and from `VocalbinError`. Invalid arguments are
reported before a request is sent, as `ValueError` or pydantic's
`ValidationError`.

```python
from vocalbin import ProviderError

try:
    audio = await tts.generate(text)
except ProviderError as error:
    log.warning("%s failed: %s (%s)", error.provider, error, error.request_id)
```

## OpenAI

```python
from pathlib import Path

from vocalbin.openai import Client, TextToSpeechFormat, TextToSpeechVoice


async def round_trip() -> str:
    async with Client() as client:
        tts = client.tts(
            voice=TextToSpeechVoice.MARIN,
            response_format=TextToSpeechFormat.MP3,
            instructions="Sprich ruhig und freundlich.",
        )
        audio = await tts.generate("Hallo aus vocalbin!")

        stt = client.stt(language="de")
        transcript = await stt.transcribe(audio.data, filename="speech.mp3")
        from_file = await stt.transcribe(Path("speech.wav"))
    return transcript.text + from_file.text
```

`transcribe()` accepts bytes or a path; `filename` only sets the multipart
upload name for bytes. `Transcript.raw` is a `dict` for JSON-like formats and a
`str` for `text`, `srt` and `vtt`. Path inputs are streamed in bounded chunks,
with file reads on a worker thread. Retries rewind the file and upload it
again, so keep the source file unchanged until the request completes.

`tts.stream()` yields audio as it arrives without buffering the response.
Choose `TextToSpeechFormat.PCM` when the consumer accepts raw PCM; the stream
then reports 16-bit PCM at 24 kHz as its format.

## Cartesia

Install `vocalbin[cartesia]`. The client shares one WebSocket between all
text-to-speech streams; Cartesia runs them concurrently on it.

```python
from collections.abc import AsyncIterator

from vocalbin.cartesia import Client, Voice, WavOutputFormat


async def speak(text_chunks: AsyncIterator[str]) -> None:
    async with Client() as client:
        await client.connect()  # optional: open the socket up front
        tts = client.tts(voice_id=Voice.SKYLAR_FRIENDLY_GUIDE, language="de")

        wav = await tts.generate("Hallo!", output_format=WavOutputFormat())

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
server.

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

## Deepgram

Install `vocalbin[deepgram]`. The client offers three handles: `tts()` for
Aura 2, `stt()` for complete recordings with Nova, and `streaming_stt()` for
live conversations with Flux.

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
was heard in `languages`. `flux-general-en` rejects hints before connecting.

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

### Text to speech

```python
from vocalbin.deepgram import Client, TextToSpeechModel


async def speak(client: Client) -> None:
    tts = client.tts(model=TextToSpeechModel.AURA_2_THALIA_EN)
    wav = await tts.generate("Hallo aus vocalbin mit Deepgram!")

    await tts.connect()  # keep a socket open for these options
    async with tts.stream("Hello!") as speech:
        async for chunk in speech:
            await send_to_player(chunk)
```

`generate()` returns what the REST API produces, a WAV file by default.
`stream()` and `session()` use the WebSocket API, which carries headerless
`linear16`, `mulaw` or `alaw`; compressed encodings are rejected before
connecting.

Deepgram fixes voice and audio format per socket and carries one request at a
time. Without `connect()`, every stream opens and closes its own socket. After
`tts.connect()`, streams with exactly that handle's options reuse one socket
and run one after another; other options still use their own socket. Connect a
second handle (`tts.with_options(...)`) to keep a second voice warm. An error,
a cancellation or an early exit discards the socket so the next request starts
cleanly.

For text chunks, `flush_on` decides when Deepgram starts synthesizing:
`"end"` (default) once at the end, `"first_chunk"` additionally right after the
first chunk, `"chunk"` after every chunk. `session()` ignores `flush_on` and
synthesizes exactly where you call `flush()`.

```python
tts = client.tts(flush_on="first_chunk")
async with tts.stream(phrase_stream) as speech:
    async for chunk in speech:
        await send_to_player(chunk)
```

[Deepgram limits flushes to 20 per 60 seconds](https://developers.deepgram.com/docs/tts-ws-flush).
vocalbin waits when that budget is exhausted, across all streams of one
client. Feed phrases rather than individual LLM tokens, especially with
`flush_on="chunk"`; frequent flushes can affect speech naturalness.

## ElevenLabs

The base installation includes the adapter. Choose a voice ID available to
your ElevenLabs account.

```python
from vocalbin.elevenlabs import Client


async def round_trip(voice_id: str) -> str:
    async with Client() as client:
        speech = await client.tts(voice_id=voice_id).generate("Hello from vocalbin")
        transcript = await client.stt().transcribe(speech.data, filename="speech.mp3")
    return transcript.text
```

Audio defaults to MP3 at 44.1 kHz and 128 kbps; `OutputFormat` lists the
common formats and any other ElevenLabs format string is forwarded as is, like
future model IDs. `tts.stream(text)` yields audio as it arrives. Scribe v2
accepts encoded audio as bytes or a path.

## Piper

[Piper](https://github.com/OHF-Voice/piper1-gpl) is a local, offline
text-to-speech engine. Install `vocalbin[piper]`, download a voice model, and
pass its path or set `PIPER_MODEL_PATH` (and optionally `PIPER_CONFIG_PATH`):

```python
from vocalbin.piper import Client


async def speak() -> None:
    async with Client("voices/de_DE-thorsten-medium.onnx") as client:
        await client.connect()  # load the model now, off the event loop
        tts = client.tts(length_scale=1.1)

        audio = await tts.generate("Hallo aus vocalbin mit Piper!")

        async with tts.stream("Dieser Text wird gestreamt.") as speech:
            async for chunk in speech:
                await send_to_player(chunk)
```

Creating a client never loads the model. `connect()` loads it once in a worker
thread; without it the first synthesis does. Output is raw 16-bit PCM at the
voice's sample rate, reported on `audio.format` and `speech.format`.

Streaming synthesizes in a background thread and keeps at most
`max_buffer_chunks` pending chunks (default `2`). The thread waits when that
buffer is full; leaving the stream wakes it and releases queued audio. A chunk
already being synthesized must finish before teardown completes.

## Realtime transcription

Realtime transcription uses `gpt-realtime-whisper` and streams partial and final
transcripts. Its public API is grouped under `vocalbin.openai.realtime`:

```python
from vocalbin.openai.realtime import SemanticVadConfig, Transcriber, events


async def transcribe_live() -> None:
    transcriber = Transcriber(
        model="gpt-4o-transcribe",
        language="de",
        turn_detection=SemanticVadConfig(eagerness="medium"),
    )
    async with transcriber:
        async for event in transcriber.stream():
            match event:
                case events.TranscriptDelta(delta=delta):
                    print(delta, end="", flush=True)
                case events.TranscriptCompleted(transcript=transcript):
                    print(f"\n{transcript}")
```

Session options are keyword arguments, validated at construction and available
as `transcriber.options`. A realtime session is single-use: it owns its
microphone or audio source and its WebSocket, so it is created directly instead
of through a shared client.

The default `MicrophoneInput` sends raw 24 kHz mono PCM16 chunks. Pass an
`ports.AudioInput` implementation or wrap an async byte source with `AudioStreamInput`
from `vocalbin.openai.realtime` when audio already comes from a media pipeline.
The existing microphone default is 4,800 samples (200 ms at 24 kHz). Set
`MicrophoneInput(chunk_duration_ms=40)` for smaller input batches, or use 20 ms
when the device and application can keep up. Shorter batches increase scheduling
and network-message overhead; measure end-to-end latency with the actual device.
`chunk_duration_ms` and `chunk_size` are mutually exclusive. The read-only
`sample_rate`, `chunk_size`, and `chunk_duration_ms` properties describe the
resolved capture settings, including rounding to whole samples. If your device
runs at a different rate, pass it explicitly, for example
`MicrophoneInput(sample_rate=48_000, chunk_duration_ms=40)`. Both realtime
services convert the microphone signal to 24 kHz before sending it. Custom
audio sources should provide 24 kHz mono PCM16. `overflow_count` counts reads
with driver-reported sample loss over the lifetime of the microphone input.

With semantic VAD enabled, OpenAI automatically detects completed turns and
commits their transcription buffers. Leave `turn_detection` unset and call
`flush()` to commit a buffer manually. `gpt-realtime-whisper` does not support
turn detection; use `gpt-4o-transcribe` for Semantic VAD.

## Realtime translation

Live interpretation uses the dedicated `gpt-realtime-translate` endpoint. It
continuously returns translated 24 kHz PCM16 audio and target-language transcript
deltas. Optional source-language transcripts use `gpt-realtime-whisper` on the
same session:

```python
from vocalbin.openai.realtime import Translator, events


async def translate_live() -> None:
    translator = Translator(target_language="en")
    translated_audio = bytearray()

    async with translator:
        async for event in translator.stream():
            match event:
                case events.TranslationTranscriptDelta(delta=delta):
                    print(delta, end="", flush=True)
                case events.TranslationAudioDelta(audio=audio):
                    translated_audio.extend(audio)
```

Translation sessions have no assistant turns and do not use `response.create`.
For finite custom inputs, vocalbin sends `session.close` after the last chunk and
keeps draining output until `session.closed`.

The same realtime namespace also provides audio inputs, providers, shared events,
and session enums:

```python
from vocalbin.openai.realtime import (
    AudioStreamInput,
    MicrophoneInput,
    Provider,
    NoiseReduction,
    SessionType,
    events,
    ports,
)
```

## Supported models, voices and formats

**Speech to text** — `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`,
`gpt-4o-transcribe-diarize`, `whisper-1`. Response formats and options are
validated per model (for example, `timestamp_granularities` require `whisper-1`
with `verbose_json`, and `include=["logprobs"]` requires a GPT transcription model
with `json`).

**Text to speech** — `gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`; output formats `mp3`,
`opus`, `aac`, `flac`, `wav`, `pcm`. The legacy `tts-1`/`tts-1-hd` models accept
only the legacy voices and do not support `instructions`.

**Cartesia text to speech** — `sonic-3.5`, `sonic-3`, dated model snapshots, and
`sonic-latest`; output containers `raw` (16-bit PCM, WAV, µ-law or A-law
encoding), `wav`, and `mp3`. WebSocket streaming via `stream()` or `session()`
requires the `raw` container.

**Cartesia speech to text** — `ink-2` over realtime WebSockets with native turn
detection. Input encodings are `pcm_s16le`, `pcm_s32le`, `pcm_f16le`,
`pcm_f32le`, `pcm_mulaw`, and `pcm_alaw`; the model currently supports English.

**Deepgram speech to text** — `nova-3`, `nova-3-general`, `nova-3-medical`, and
`nova-2` over REST; `flux-general-en` and `flux-general-multi` over the realtime
WebSocket with native turn detection. Streaming input encodings are `linear16`,
`mulaw`, and `alaw`.

**Deepgram text to speech** — the Aura 2 voices (`aura-2-thalia-en` and the
English and Spanish voices alongside it); encodings `linear16`, `mulaw`, `alaw`,
`mp3`, `opus`, `flac`, and `aac`, optionally wrapped in a `wav` or `ogg`
container. `bit_rate` applies to the compressed encodings only.

**ElevenLabs** — any text-to-speech model and output format of the account
(default `eleven_multilingual_v2`, `mp3_44100_128`) and Scribe (`scribe_v2`)
for transcription.

**Piper text to speech** — any locally installed Piper voice model (`.onnx` +
`.onnx.json`); output is always raw 16-bit PCM at the voice's native sample
rate. `speaker_id` selects a speaker for multi-speaker models; `length_scale`,
`noise_scale`, and `noise_w_scale` tune speaking rate and expressiveness.

**Realtime** — `gpt-realtime-whisper` for live transcription and
`gpt-realtime-translate` for live speech-to-speech translation. Translation
targets are English, Spanish, Portuguese, French, Japanese, Russian, Chinese,
German, Korean, Hindi, Indonesian, Vietnamese, and Italian.

Known model, voice and format names are available as enums; unknown model IDs
are forwarded as strings, so a newly released model works without an update.

## Examples

The [`examples/`](examples/) directory holds runnable, integration-testable scripts
that exercise every model/voice/format combination and double as documentation.
Scripts are grouped by provider and load a local `.env` themselves. OpenAI's
realtime transcription and translation examples and their shared terminal
renderer live under `examples/openai/realtime/`. With a valid `OPENAI_API_KEY`
set:

```bash
uv run python examples/openai/text_to_speech.py   # every TTS model, voice and format
uv run python examples/openai/speech_to_text.py   # every STT model and response format
uv run python examples/openai/round_trip.py       # generate -> transcribe, self-checking
uv run --extra audio python -m examples.openai.realtime.transcription
uv run --extra audio python -m examples.openai.realtime.semantic_vad
uv run --extra audio python -m examples.openai.realtime.translation
```

Cartesia's request-response, streaming and session calls are demonstrated in one
TTS script. The STT script generates English test audio with Sonic 3.5 and streams
it into Ink 2. Set `CARTESIA_API_KEY` and `CARTESIA_VOICE_ID`, then run:

```bash
uv run --extra cartesia python examples/cartesia/text_to_speech.py
uv run --extra cartesia python examples/cartesia/speech_to_text.py
uv run --extra cartesia --extra audio python examples/cartesia/round_trip.py
```

`round_trip.py` records one English turn from the microphone, sends it through
Ink 2, simulates a streaming LLM response, and plays the Sonic 3.5 response as it
arrives. Timestamped logs make the latency of each stage visible.

Deepgram's REST and WebSocket calls are demonstrated the same way. The STT
script synthesizes its own sample with Aura 2, and `round_trip.py` streams that
audio into Flux. Set `DEEPGRAM_API_KEY`, then run:

```bash
uv run --extra deepgram python examples/deepgram/text_to_speech.py
uv run --extra deepgram python examples/deepgram/speech_to_text.py
uv run --extra deepgram python examples/deepgram/round_trip.py
```

ElevenLabs has a round trip that needs `ELEVENLABS_API_KEY`:

```bash
uv run python examples/elevenlabs/round_trip.py
```

Piper's request-response and streaming calls are demonstrated the same way.
Set `PIPER_MODEL_PATH` (and optionally `PIPER_CONFIG_PATH`) to a downloaded
voice model, then run:

```bash
uv run --extra piper python examples/piper/text_to_speech.py
```

Generated audio and transcripts are written to `examples/output/` (git-ignored).
`speech_to_text.py` synthesizes its own `sample.wav` on first run, so it needs no
external audio file.

## Bring your own client

Every client accepts the provider's own SDK object, which lets you share one
configured instance (custom `base_url`, timeouts, retries, proxies). An injected
object stays owned by the caller: `vocalbin` neither loads credentials for it
nor closes it.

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

The wrapped object is also reachable from the client (`client.sdk`, or
`client.http` for ElevenLabs) for calls `vocalbin` does not cover. When
configuring `http_client=` on `AsyncOpenAI`, use an `httpx2.AsyncClient`.

## Ports

The handles implement small abstract base classes from `vocalbin/ports.py`, so
application code can depend on a capability instead of a provider:

| Port | Method | Implemented by |
| --- | --- | --- |
| `TextToSpeech` | `generate(text)`, `stream(text)` | every TTS handle |
| `IncrementalTextToSpeech` | `stream(text chunks)`, `session()` | Cartesia, Deepgram |
| `SpeechToText` | `transcribe(audio)` | OpenAI, Deepgram, ElevenLabs |
| `StreamingSpeechToText` | `listen(audio chunks)` | Cartesia, Deepgram Flux |
| `Connectable` | `connect()` | Cartesia, Deepgram TTS, Piper |
| `AsyncClosable` | `aclose()`, `async with` | every client |

```python
from vocalbin import TextToSpeech


async def announce(tts: TextToSpeech, text: str) -> bytes:
    return (await tts.generate(text)).data
```

Provider-specific options stay on the handle, which is created where the
provider is chosen; the port carries only what all providers share. The realtime
ports `ports.AudioInput`, `ports.Provider`, `ports.Transcription` and
`ports.Translation` live in `vocalbin/openai/realtime/ports.py`.

## First-audio latency

Reuse one client, call `connect()` where the provider supports it, and forward
stream chunks directly to the consumer. Deepgram supports
`flush_on="first_chunk"` for early phrase output. [The latency guide](docs/latency.md)
explains the tradeoffs and includes a reproducible benchmark with cold/warm
runs, median, p95 and simulated streaming-text input.

[Initial live measurements](docs/benchmarks/2026-10-29-ttfa.md) include 120 samples
and show why connection reuse and flush policies should be measured separately.

## Development

```bash
uv sync
uv run mypy
uv run pytest
```

## Releasing

Release changes are recorded in [the changelog](CHANGELOG.md). Before merging a
release PR, keep the version in `pyproject.toml` and `uv.lock` in sync, set the
release date in the changelog, and wait for CI to pass.

After merging the v0.8.0 release PR, tag its commit on `main` and push the tag:

```bash
git switch main
git pull --ff-only origin main
git tag v0.8.0 <release-merge-commit>
git push origin v0.8.0
```

Replace `<release-merge-commit>` with the merged release commit's SHA. The
[Release workflow](.github/workflows/release.yml) verifies the version and that the
tagged commit belongs to `main`, runs the tests, builds and checks both
distributions, and smoke-tests the wheel. It then publishes to PyPI and creates a
GitHub release with the distributions attached. Check that the workflow succeeds
and that v0.8.0 appears on both PyPI and GitHub.
