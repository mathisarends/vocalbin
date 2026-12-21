# OpenAI realtime

OpenAI offers two live sessions, grouped under `vocalbin.openai.realtime`: a
`Transcriber` and a `Translator`. Install `vocalbin[audio]` for microphone input,
or `vocalbin[realtime]` to supply your own audio.

A realtime session is single-use. It owns its microphone or audio source and its
WebSocket, so it is created directly instead of through a shared client. Session
options are keyword arguments, validated at construction and available on
`options`. The events are those of `vocalbin.openai.realtime.events`, not the
shared `vocalbin.events`.

## Transcription

The `Transcriber` streams partial and final transcripts. It uses
`gpt-realtime-whisper` unless you pass another `model`:

```python
from vocalbin.openai.realtime import SemanticVadConfig, Transcriber, events


async def transcribe_live() -> None:
    transcriber = Transcriber(
        model="gpt-transcribe",
        language="de",
        prompt="Spoken commands about Sonos, Spotify and Philips Hue.",
        turn_detection=SemanticVadConfig(eagerness="high"),
        single_turn=True,
    )
    async with transcriber:
        async for event in transcriber.stream():
            match event:
                case events.TranscriptDelta(delta=delta):
                    print(delta, end="", flush=True)
                case events.TranscriptCompleted(transcript=transcript):
                    print(f"\n{transcript}")
```

OpenAI automatically commits turns with `SemanticVadConfig` or `ServerVadConfig`.
Semantic VAD accepts `low`, `medium`, `high` and `auto` eagerness. Server VAD
accepts `threshold`, `prefix_padding_ms` and `silence_duration_ms`.
`single_turn=True` closes the session when the first committed turn is
transcribed. By default, the transcriber streams every turn.

`gpt-realtime-whisper` and `gpt-live-transcribe` use manual commits. Leave
`turn_detection` unset and call `flush()` to commit the current buffer.
Both models accept `delay`. With `gpt-live-transcribe`, pass `languages` for
language hints, `keywords` for names and terms, and `prompt` for context.
See the [Realtime transcription guide](https://developers.openai.com/api/docs/guides/realtime-transcription).

### Transcribe one turn through the shared port

`openai.StreamingSpeechToText` implements `vocalbin.StreamingSpeechToText`.
Each call to `listen()` starts its own session. The adapter emits `TurnStart`
when OpenAI detects speech, `TurnUpdate` with accumulated transcript text,
and `TurnEnd` with the final transcript. The WebSocket closes before the
adapter yields `TurnEnd`.

```python
from collections.abc import AsyncIterable

from vocalbin import events, openai
from vocalbin.openai.realtime import SemanticVadConfig

stt = openai.StreamingSpeechToText(
    sample_rate=16_000,
    language="de",
    turn_detection=SemanticVadConfig(eagerness="high"),
)


async def recognize(audio: AsyncIterable[bytes], prompt: str) -> str | None:
    async with stt.listen(audio, prompt=prompt) as turns:
        async for event in turns:
            if isinstance(event, events.TurnEnd):
                return event.transcript
    return None
```

## Translation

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

Translation targets are English, Spanish, Portuguese, French, Japanese, Russian,
Chinese, German, Korean, Hindi, Indonesian, Vietnamese, and Italian.

## Audio input

The default `MicrophoneInput` sends raw 24 kHz mono PCM16 chunks. Pass a
`ports.AudioInput` implementation, or wrap an async byte source with
`AudioStreamInput`, when audio already comes from a media pipeline. Custom audio
sources should provide mono PCM16 with complete samples in each chunk.

The default rate is 24 kHz. For 16 kHz audio, use
`AudioStreamInput(source, sample_rate=16_000)` or override the `sample_rate`
property on a custom `AudioInput`. Both realtime services convert other input
rates to 24 kHz. Install `vocalbin[audio]` to enable resampling.

The microphone default is 4,800 samples (200 ms at 24 kHz). Set
`MicrophoneInput(chunk_duration_ms=40)` for smaller input batches, or use 20 ms
when the device and application can keep up. Shorter batches increase scheduling
and network-message overhead; measure end-to-end latency with the actual device.

- `chunk_duration_ms` and `chunk_size` are mutually exclusive.
- The read-only `sample_rate`, `chunk_size`, and `chunk_duration_ms` properties
  describe the resolved capture settings, including rounding to whole samples.
- If your device runs at a different rate, pass it explicitly, for example
  `MicrophoneInput(sample_rate=48_000, chunk_duration_ms=40)`.
- `overflow_count` counts reads with driver-reported sample loss over the
  lifetime of the microphone input.

## Extension points

The ports `AudioInput`, `Provider`, `Transcription` and `Translation` live in
`vocalbin.openai.realtime.ports`. Implement `Provider` to change how the WebSocket
URL and headers are built; `realtime.OpenAIProvider` is the built-in one.
