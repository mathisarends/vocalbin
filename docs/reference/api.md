# API reference

This page summarizes the public API. Behavior and complete examples live in the
[guides](../index.md), options and models on the provider pages.

## Packages

| Import | Contains |
| --- | --- |
| `vocalbin` | Ports, results and errors shared by all providers |
| `vocalbin.events` | Turn events of live audio |
| `vocalbin.openai`, `.cartesia`, `.deepgram`, `.elevenlabs`, `.piper` | `Voice` (not OpenAI), `Transcriber` (not Piper) and their option types |
| `vocalbin.openai.events`, `vocalbin.deepgram.events` | Turn events with the provider's own fields |

## Voices

| Voice | Positional | Keywords besides the options |
| --- | --- | --- |
| `cartesia.Voice` | `voice` | `api_key`, `sdk` |
| `deepgram.Voice` | `voice="aura-2-thalia-en"` | `api_key`, `sdk` |
| `elevenlabs.Voice` | `voice` | `api_key`, `http` |
| `piper.Voice` | `model=None` | `config_path` |

| Member | Result |
| --- | --- |
| `speak(text)` | `Speech`; `text` is a `str` or an async iterable of `str` |
| `await warm_up()` | prepares the first speech; optional |
| `with_options(voice=None, **options)` | a variant that shares the connection |
| `options` | the resolved `VoiceConfig` |
| `await aclose()`, `async with` | closes what the voice opened |

`piper.Voice.with_options()` takes options only.

## Transcribers

| Transcriber | Listens to | Keywords besides the options |
| --- | --- | --- |
| `openai.Transcriber` | `Recording`, `LiveAudio` | `api_key`, `sdk` |
| `deepgram.Transcriber` | `Recording`, `LiveAudio` | `api_key`, `sdk` |
| `cartesia.Transcriber` | `LiveAudio` | `api_key`, `sdk` |
| `elevenlabs.Transcriber` | `Recording` | `api_key`, `http` |

| Member | Result |
| --- | --- |
| `listen(audio)` | `Transcription` |
| `with_options(**options)` | a variant that shares the connection |
| `options` | the chosen options |
| `await aclose()`, `async with` | closes what the transcriber opened |

An option that does not fit the kind of audio raises a `ValueError` when `listen()` is
called.

## Speech and transcription

| Use | `Speech` | `Transcription` |
| --- | --- | --- |
| `await` | `Audio` | `Transcript`; for live audio the first finished turn |
| `async for` | `bytes` | `Event`; for a recording a single `TurnEnd` |

Both have `cancel()`, `await aclose()` and `async with`. `Speech.format` is known
before the first chunk. `openai.LiveTranscription` adds `await end_turn()`.

## Audio and transcripts

| Type | Members |
| --- | --- |
| `Audio(data, format)` | `data`, `format`, `content_type`, `save(path)`, `to_wav()` |
| `AudioFormat(encoding, sample_rate=None, channels=1, container=None, bit_rate=None)` | the fields and `content_type` |
| `Recording` | `Audio \| Path` |
| `LiveAudio(chunks, *, sample_rate, encoding=PCM_S16LE)` | `chunks`, `format` |
| `Transcript` | `text`, `raw` |
| `deepgram.Transcript` | additionally `confidence`, `detected_language`, `request_id` |

`Encoding` and `Container` name the known values; other strings are accepted.
`sample_rate` is `None` when a provider does not document the rate of a compressed
codec. `container` is `None` for headerless audio.

## Events

`vocalbin.events`: `Connected`, `TurnStart`, `TurnUpdate`, `TurnEagerEnd`,
`TurnResume` and `TurnEnd`. All carry `request_id`, and turn events carry
`transcript`. See [what they mean](../guides/conversations.md#follow-the-turns).

## Errors

```text
VocalbinError
└── ProviderError          provider, error_code, status_code, request_id
```

Invalid arguments raise `ValueError` or pydantic's `ValidationError` before a
request is sent. A missing extra raises `ImportError` on first use.
