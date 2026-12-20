# API reference

This page summarizes the public API. Behavior and complete examples live in the
[guides](../index.md), options and models on the provider pages.

## Packages

| Import | Contains |
| --- | --- |
| `vocalbin` | Ports, results, streams and errors shared by all providers |
| `vocalbin.events` | Turn events of live speech to text |
| `vocalbin.openai`, `.cartesia`, `.deepgram`, `.elevenlabs`, `.piper` | `Client`, handles, option enums |
| `vocalbin.deepgram.events` | Turn events with Deepgram's own fields |
| `vocalbin.openai.realtime` | `Transcriber`, `Translator` and audio inputs |

## Clients

| Client | Constructor | Handles |
| --- | --- | --- |
| `openai.Client` | `api_key=None, *, sdk_client=None` | `tts()`, `stt()` |
| `cartesia.Client` | `api_key=None, *, sdk_client=None` | `tts()`, `stt()` |
| `deepgram.Client` | `api_key=None, *, sdk_client=None` | `tts()`, `stt()`, `streaming_stt()` |
| `elevenlabs.Client` | `api_key=None, *, http_client=None` | `tts()`, `stt()` |
| `piper.Client` | `model_path=None, config_path=None, *, voice=None` | `tts()` |

Every client is an async context manager with `aclose()`. Cartesia and Piper
clients also have `connect()`. `sdk` (`http` for ElevenLabs) is the wrapped object.

## Handles

Every handle has `options`, the resolved immutable configuration, and
`with_options(**overrides)`, which returns a new handle. All calls below also
accept option keywords as overrides.

| Call | Returns | Handles |
| --- | --- | --- |
| `await generate(text)` | `Audio` | every `tts()` |
| `stream(text)` | `SpeechStream` | every `tts()` |
| `stream(text_chunks)` | `SpeechStream` | Cartesia and Deepgram `tts()` |
| `session()` | `SpeechSession` | Cartesia and Deepgram `tts()` |
| `await transcribe(audio)` | `Transcript` | OpenAI, Deepgram and ElevenLabs `stt()` |
| `listen(audio_chunks)` | `Stream[Event]` | Cartesia `stt()`, Deepgram `streaming_stt()` |
| `await connect()` | `None` | Cartesia, Deepgram and Piper `tts()` |

`transcribe()` takes bytes or a path. OpenAI and ElevenLabs accept `filename=` to
name the upload.

## Results

| Type | Members |
| --- | --- |
| `Audio` | `data`, `format`, `content_type` |
| `AudioFormat` | `encoding`, `sample_rate`, `channels`, `container`, `content_type` |
| `Transcript` | `text`, `raw` |
| `deepgram.Transcript` | additionally `confidence`, `detected_language`, `request_id` |

`sample_rate` is `None` when a provider does not document the rate of a compressed
codec. `container` is `None` for headerless audio.

## Streams

| Type | Members |
| --- | --- |
| `Stream[T]` | `async with`, `async for`, `cancel()`, `await aclose()` |
| `SpeechStream` | a `Stream[bytes]` with `format` and `await read()` |
| `SpeechSession` | a `SpeechStream` with `await send(text)`, `await flush()`, `await finish()` |

`send()` and `flush()` raise `RuntimeError` after `finish()` or `cancel()`.

## Events

`vocalbin.events`: `Connected`, `TurnStart`, `TurnUpdate`, `TurnEagerEnd`,
`TurnResume` and `TurnEnd`. All carry `request_id`, and turn events carry
`transcript`. See [what they mean](../guides/conversations.md#follow-the-turns).

## Ports

`TextToSpeech`, `IncrementalTextToSpeech`, `SpeechToText`, `StreamingSpeechToText`,
`Connectable` and `AsyncClosable` are abstract base classes. See
[which handle implements which](../guides/ports.md#depend-on-a-capability).

## Errors

```text
VocalbinError
└── ProviderError          provider, error_code, status_code, request_id
    ├── TextToSpeechError
    └── SpeechToTextError
```

Invalid arguments raise `ValueError` or pydantic's `ValidationError` before a
request is sent.

## OpenAI realtime

| Type | Members |
| --- | --- |
| `Transcriber(**options)` | `options`, `stream()`, `await flush()`, `await stop()`, `async with` |
| `Translator(target_language=..., **options)` | `options`, `stream()`, `await stop()`, `async with` |
| `MicrophoneInput`, `AudioStreamInput` | audio sources for `audio_input=` |
| `OpenAIProvider` | builds the WebSocket URL and headers for `provider=` |

Both sessions also accept `api_key=` and `safety_identifier=` in place of
`provider=`.
