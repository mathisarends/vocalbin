# Changelog

## [Unreleased]

### Breaking

| Before | After |
| --- | --- |
| Cartesia `client.tts(..., timeout=3)`, `tts.options.timeout` | `client.tts(..., timeout_seconds=3)`, `tts.options.timeout_seconds` |
| `from vocalbin.openai.realtime import Provider` | `from vocalbin.openai.realtime import OpenAIProvider` |
| `from vocalbin.cartesia.tts import Voice` | `from vocalbin.cartesia import Voice` |
| Deepgram `flush_on="end"`, `"first_chunk"`, `"chunk"` | `flush_on=FlushMode.END`, `FlushMode.FIRST_CHUNK`, `FlushMode.CHUNK` from `vocalbin.deepgram` |

- `cartesia.Client` rejects `timeout=` as an unknown option. Only the keyword and the
  option field changed; the value is still in seconds.
- The port `vocalbin.openai.realtime.ports.Provider` keeps its name. Only the built-in
  implementation was renamed.
- `deepgram.FlushMode` is a `StrEnum` instead of a `Literal` alias. The old strings are
  still accepted at run time, but type checkers reject them.
- The `type` of `vocalbin.events` and `vocalbin.deepgram.events` is a member of the new
  `vocalbin.events.EventType`, and the `type` of `SemanticVadConfig` and
  `ServerVadConfig` is a member of the new
  `vocalbin.openai.realtime.TurnDetectionType`. Both are `StrEnum`s with the old
  values: comparing with the string and JSON output are unchanged, while
  `model_dump()` returns the member. Replace annotations such as
  `Literal["turn.end"]` with `Literal[EventType.TURN_END]`.
- JSON fields are typed with `pydantic.JsonValue` instead of `Any`: `Transcript.raw`,
  `realtime.events.TranscriptCompleted.usage`, and the OpenAI options
  `chunking_strategy` and `extra_body`. Their contents are unchanged. Narrow a value
  before you use it, for example with `isinstance(raw["text"], str)`, and annotate
  dictionaries you pass as `dict[str, JsonValue]`. Values that JSON cannot represent,
  such as tuples, now raise a `ValidationError`.
- `cartesia.TextToSpeechConfig.request_params()` and
  `piper.TextToSpeechConfig.synthesis_params()` return a `TypedDict` instead of
  `dict[str, Any]`. The keys and values are unchanged.
- List options of the speech-to-text configurations are tuples, so a validated
  configuration can no longer be changed in place: `keyterms` in
  `cartesia.SpeechToTextConfig`, `deepgram.SpeechToTextConfig` and
  `deepgram.StreamingSpeechToTextConfig`, `language_hints` in the latter, and
  `timestamp_granularities` and `include` in `openai.SpeechToTextConfig`.
  `client.stt(keyterms=[...])`, `with_options()` and calls still take lists, and now
  any other sequence. A configuration class you construct yourself accepts a list at
  run time, but type checkers expect a tuple. `handle.options.keyterms` returns a
  tuple, which does not equal a list. Requests to the providers are unchanged.
- `logprobs` of `realtime.events.TranscriptDelta` and `TranscriptCompleted` and
  `bytes` of `realtime.events.Logprob` are tuples instead of lists. Iterating,
  indexing and JSON output are unchanged. Replace comparisons with a list, and copy
  with `list(event.logprobs)` before you change the values.

### Added

- `vocalbin.openai.realtime` exports `PCM_SAMPLE_RATE`.
- `vocalbin.openai.realtime.TranscriptionFailedError` with a `code` is raised when
  OpenAI cannot transcribe a committed turn. It is a `RuntimeError`, which was raised
  before.

### Changed

- Warnings from Deepgram Flux text to speech are logged by
  `vocalbin.deepgram.tts.connection` instead of `vocalbin.deepgram.tts.client`.
- Development checks use Smelt 0.33.0 and its House Policy. Every Markdown page in
  `README.md`, `CONTRIBUTING.md`, `vision.md` and `docs/` has a word budget, and
  no paragraph exceeds 75 words. Module filenames have at most two parts, and
  sibling modules imported together do not share a prefix. The checks also cover
  duplicate `StrEnum`s, mutually exclusive flags, repeated `Annotated` parameters,
  mutable fields on frozen models and discriminator names.
- The clients of OpenAI, ElevenLabs, Deepgram and Cartesia keep idle HTTP connections
  for 120 seconds instead of 5, so a turn after a pause skips the handshake. SDK and
  HTTP clients you inject keep their own limits.

### Fixed

- Refused connections, rejected WebSocket handshakes, dropped connections and failed
  transcriptions raise `TextToSpeechError` or `SpeechToTextError` for every provider.
  Before, some of them surfaced as `OSError`, `RuntimeError` or exceptions of
  `websockets` and `httpx2`; the original stays available as `__cause__`. The realtime
  `Transcriber` and `Translator` still raise the original exceptions.
- Cartesia and Deepgram `listen()` skip event types they do not know and log them at
  debug level. Before, a new provider event ended the conversation with a `ValueError`.
- Deepgram text to speech opens sockets of parallel streams at the same time. Before,
  each stream waited for the handshakes of the streams ahead of it.

## [0.11.0] - 2026-12-08

### Added

- OpenAI Realtime transcription supports `gpt-transcribe` with prompts and
  server-side turn detection, and `gpt-live-transcribe` with language and keyword
  hints. OpenAI's `StreamingSpeechToText` adapter emits one turn per listen call.
- OpenAI Realtime resamples custom mono PCM16 streams to 24 kHz when callers
  supply the source sample rate.

### Changed

- The `realtime` and `audio` extras support `websockets>=13,<18`.

## [0.10.0] - 2026-12-05

### Added

- Deepgram Flux text to speech over Speak v2. Pass a voice ID such as
  `flux-haley-en` as `model=` to use it with `generate()`, `stream()`, or
  `session()`.
- Flux TTS supports `speed`, `expressivity`, `normalize_volume`, and 44.1 kHz
  `linear16` output.
- Flux streams yield the full turn's audio before completing and send an
  interrupt when an active stream is cancelled or exited early.

### Changed

- The Deepgram extra requires `deepgram-sdk>=7.19,<8`. Update separately pinned
  SDK dependencies and injected clients to match.

See the [Flux TTS migration guide](docs/guides/migrate-to-flux-tts.md) for voice
IDs, setup, and streaming examples.

## [0.9.0] - 2026-12-01

This release redesigns the public API around one shape for every provider.
It is a breaking change; the table below maps the old calls to the new ones.

### Changed

- Direct imports of underscore-prefixed implementation modules must drop the
  leading underscore from the final component. For example, use
  `vocalbin.deepgram.tts.connection` in place of
  `vocalbin.deepgram.tts._connection`. The same rename applies to the core
  `handles`, `tasks` and `text` modules, each provider's `_errors` module,
  OpenAI STT's `_upload`, and OpenAI Realtime's `_resampling`.
- `vocalbin.openai.realtime.events.__all__` has been removed. Code that reads
  the list or uses a wildcard import should import the event types it needs
  explicitly, for example `from vocalbin.openai.realtime.events import TranscriptDelta`.

- Each provider has one `Client` that owns its connections and hands out option
  handles through `client.tts()` and `client.stt()` (Deepgram also
  `client.streaming_stt()`). The per-capability service classes can no longer
  be constructed on their own.
- Options are typed keyword arguments on the handle and on each call.
  `with_options()` derives a new handle; handles and their `options` are
  immutable. The `config=` argument and `RESET` are removed: an option that is
  not passed keeps the handle's value, and `None` selects the provider default.
- `generate()` returns `vocalbin.Audio` (`data`, `format`, `content_type`) and
  `transcribe()` returns `vocalbin.Transcript` (`text`, `raw`) for every
  provider. Deepgram's transcript keeps `confidence`, `detected_language` and
  `request_id`.
- `stream()` returns a `SpeechStream` that reports its `AudioFormat` before the
  first chunk, ends its request when left through `async with`, and can be
  cancelled from another task. `aclosing()` is no longer needed.
- `stream_incremental()` is gone: Cartesia and Deepgram `stream()` accept a text
  or an async iterable of text chunks.
- Live speech to text is `listen(audio)` on every provider and yields the shared
  `vocalbin.events`. Deepgram's Flux events extend them.
- Provider failures raise `vocalbin.TextToSpeechError` or
  `vocalbin.SpeechToTextError`, both `ProviderError` with `provider`,
  `error_code`, `status_code` and `request_id`. The per-provider error classes
  are removed.
- Deepgram keeps a speak socket warm per connected option set instead of per
  service; streams with other options no longer replace it. `flush_on` is a
  regular option.
- Piper loads its model lazily in a worker thread instead of in the
  constructor; `max_buffer_chunks` is a regular option.
- Realtime `Transcriber` and `Translator` take their session options as
  keywords and expose them as `options`. `TranscriberBuilder`,
  `TranslatorBuilder` and the positional config are removed.
- Credentials are read from the process environment only. A `.env` file in the
  working directory is no longer loaded implicitly.
- Deepgram requires `deepgram-sdk>=7.18,<8`. SDK clients passed as `sdk_client=`
  must come from that version.
- ElevenLabs accepts any model ID and output format string.
- Injected SDK objects are passed as `sdk_client=` (ElevenLabs: `http_client=`,
  an `httpx2.AsyncClient`).

| Before | After |
| --- | --- |
| `TextToSpeech(voice=...)` | `Client().tts(voice=...)` |
| `SpeechToText(language=...)` | `Client().stt(language=...)` |
| `deepgram.StreamingSpeechToText(...)` | `deepgram.Client().streaming_stt(...)` |
| `TextToSpeech(client=sdk)` | `Client(sdk_client=sdk).tts()` |
| `response.audio`, `response.content_type` | `audio.data`, `audio.content_type` |
| `response.sample_rate` | `audio.format.sample_rate` |
| `generate(text, config=TextToSpeechConfig(...))` | `generate(text, **options)` |
| `generate(text, speed=RESET)` | `generate(text, speed=None)` |
| `async with aclosing(tts.stream(text)) as audio:` | `async with tts.stream(text) as speech:` |
| `tts.stream_incremental(chunks)` | `tts.stream(chunks)` |
| `stt.stream(audio)` (Cartesia, Deepgram) | `stt.listen(audio)` |
| `cartesia.events`, `deepgram.SpeechToTextError` | `vocalbin.events`, `vocalbin.SpeechToTextError` |
| `await asyncio.to_thread(piper.TextToSpeech)` | `piper.Client()`, then `await client.connect()` |
| `TranscriberBuilder().language("de").build()` | `Transcriber(language="de")` |
| `TranslatorBuilder().target_language("en").build()` | `Translator(target_language="en")` |
| `transcriber.config` | `transcriber.options` |

### Added

- `session()` on Cartesia and Deepgram text to speech: a duplex request with
  `send()`, `flush()` and `finish()` for callers that decide themselves when
  text is synthesized.
- `vocalbin.AudioFormat` describes encoding, sample rate, channels and container
  of generated audio.
- `SpeechStream.read()` collects a stream into one `Audio`, and
  `SpeechStream.cancel()` stops it from any task.
- Deepgram Flux accepts `language_hints` with `flux-general-multi`, and its turn
  events report `languages`, `languages_hinted` and per-word `start` and `end`.
- Non-fatal Flux warnings arrive as `deepgram.events.StreamWarning`.
- `Connectable` is implemented by Piper to load the voice model ahead of the
  first request.

### Fixed

- Cancelling a speech stream releases its request even while playback is paused.
  Awaiting `aclose()` from another task waits for cleanup to finish.
- Deepgram resends the full file on transcription retries, reports REST transport
  failures as speech errors, and replaces closed TTS sockets before reusing them.
- Handles keep list and dictionary options isolated from caller mutations.
- ElevenLabs reports WAV output as `audio/wav` and rejects WAV for `stream()`.
- OpenAI transcription applies `filename=` to path uploads as well as bytes.
- OpenAI Realtime skips an empty final commit after `flush()` and handles a final
  commit that races with server-side turn detection.
- Realtime `Transcriber` and `Translator` now use the supplied `audio_input`
  even when it evaluates to false. Omit it or pass `None` to use the microphone.

- A failed Deepgram WebSocket handshake no longer carries the API key in the
  chained SDK error.

- OpenAI transcription uploads files in bounded chunks with asynchronous file
  reads and supports retrying partially uploaded files.
- OpenAI Realtime resamples microphone audio to 24 kHz for transcription and
  translation and sends buffered samples before committing the input.

## [0.8.0] - 2026-10-29

### Added

- OpenAI text-to-speech streaming yields audio as it arrives.
- Shared `IncrementalTextToSpeech`, `AsyncClosable`, and `Connectable` ports expose
  incremental text input, async cleanup, and connection preparation.
- Cartesia and Deepgram TTS support `connect()` to prepare reusable WebSocket
  connections before the first request.
- Deepgram incremental TTS supports `flush_on="first_chunk"` and `flush_on="chunk"`
  for earlier phrase output, with flush acknowledgements drained before reuse and
  a per-service flush budget.
- `RESET` restores an individual provider option to its built-in default while
  preserving other constructor defaults.
- `MicrophoneInput(chunk_duration_ms=...)` configures audio batches by duration and
  exposes the effective sample rate, chunk size, and duration.
- The package ships `py.typed` metadata and checks the public API with mypy.
- A [latency guide](docs/guides/latency.md), a cold/warm first-audio benchmark, and
  [initial live measurements](docs/benchmarks/2026-10-29-ttfa.md) document streaming
  latency and connection reuse.

### Fixed

- Per-call options retain unrelated provider defaults; Cartesia calls accept
  configured voices in typed code.
- Realtime transcription drains every committed turn and releases resources when
  startup fails.
- Deepgram validates codec-specific settings, accepts explicit sample rates for
  raw batch audio, and reports the effective REST audio metadata.
- Deepgram file uploads use bounded reads off the event loop and close files on
  completion or cancellation.
- Piper streaming uses bounded buffers with backpressure and avoids blocking the
  event loop during teardown. Explicit config paths take precedence when the
  model path comes from the environment.
- The release workflow uses locked release dependencies and smoke-tests the
  current realtime exports from the built wheel.

[Changes since v0.7.0](https://github.com/mathisarends/vocalbin/compare/v0.7.0...v0.8.0).

[Unreleased]: https://github.com/mathisarends/vocalbin/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.11.0
[0.10.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.10.0
[0.9.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.9.0
[0.8.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.8.0
