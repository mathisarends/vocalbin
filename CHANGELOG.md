# Changelog

## [Unreleased]

### Breaking

- `piper.VoiceConfig.synthesis_params()` is removed. It was undocumented; read the
  fields of `voice.options` instead.

### Fixed

- `deepgram.Transcriber` transcribes headerless µ-law and A-law recordings.
  The call failed because the Deepgram SDK has no argument for the sample rate.

### Changed

- Development checks use Smelt 0.37.0 with the shared Smelt Policy. `smelt verify`
  replaces the separate Smelt and Ruff commands.

## [0.12.0] - 2026-12-23

This release redesigns the public API around two objects: a `Voice` that speaks and a
`Transcriber` that listens. Every call has to be updated. Read these five changes first,
because old code can keep running with a different result or has no direct successor:

1. **OpenAI text to speech is removed.** OpenAI [retires](https://developers.openai.com/api/docs/deprecations)
   `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 2027-01-06. Switch to another provider's voice.
2. **Audio is raw 16-bit PCM at 24 kHz by default**, instead of MP3 (ElevenLabs) or WAV
   (Deepgram `generate()`). Writing `audio.data` to
   `hello.mp3` now produces a broken file. Use `audio.save("hello.wav")` or request
   `format=AudioFormat(Encoding.MP3)`.
3. **`Transcriber` means something new.** It was OpenAI's live session. Now it is the one
   way to transcribe, for recordings and live audio of every provider.
4. **The microphone is gone**, and with it the `audio` extra. Copy
   `examples/microphone.py` into your application and pass it as `LiveAudio`.
5. **Speech translation is removed** without a replacement. Stay on 0.11 or use the
   OpenAI SDK directly if you need `Translator`.

### Breaking

| Before | After |
| --- | --- |
| `async with deepgram.Client() as client`, `client.tts(model="aura-2-luna-en")` | `async with deepgram.Voice("aura-2-luna-en") as voice` |
| `client.stt(...)`, `client.streaming_stt(...)` | `openai.Transcriber(...)`, `deepgram.Transcriber(...)` and so on |
| `await tts.generate(text)` | `await voice.speak(text)` |
| `tts.stream(text)`, `tts.stream(chunks)` | `voice.speak(text)`, `voice.speak(chunks)` |
| `await speech.read()` | `await voice.speak(text)` |
| `tts.session()` with `send()`, `flush()`, `finish()` | `voice.speak(chunks)` with an async iterable |
| `await tts.connect()`, `await client.connect()` | `await voice.warm_up()` |
| `tts.generate(text, speed=0.9)` | `voice.with_options(speed=0.9).speak(text)` |
| `await stt.transcribe(path)` | `await transcriber.listen(path)` |
| `await stt.transcribe(data, filename="a.mp3")` | `await transcriber.listen(Audio(data, AudioFormat(Encoding.MP3)))` |
| `client.stt(sample_rate=16_000).listen(chunks)` | `transcriber.listen(LiveAudio(chunks, sample_rate=16_000))` |
| `Client(sdk_client=sdk)`, ElevenLabs `Client(http_client=http)` | `Voice(..., sdk=sdk)`, `Voice(..., http=http)` |
| `TextToSpeechError`, `SpeechToTextError` | `ProviderError` |

- Options are set on the object, not per call. `with_options()` shares the connection.
- A voice and a transcriber each open their own connection. Pass the same `sdk=` to share
  one.
- The audio options `response_format`, `output_format`, `encoding`, `container`,
  `sample_rate` and `bit_rate` of the voices are one `format=AudioFormat(...)`.
- `voice` replaces Cartesia's and ElevenLabs' `voice_id` and Deepgram's `model`, and is
  the first argument. `keyterms` replaces OpenAI's `keywords`; `language` also takes
  several languages and replaces `languages` and `language_hints`.
- Thresholds for the end of a turn moved into `turn_detection=TurnDetection(...)` for
  Cartesia and Deepgram. OpenAI's `SemanticVadConfig` and `ServerVadConfig` are now
  `openai.SemanticVad` and `openai.ServerVad`.
- `cartesia.Voice`, the list of voice names, is now `cartesia.VoiceId`. The enums for
  models, voices and formats of the other providers are gone; pass the plain strings,
  which editors complete.
- Deepgram's `flush_on` and `FlushMode` are removed. Deepgram starts speaking on its
  own, and vocalbin flushes at the end of the text.
- OpenAI transcribes with `gpt-transcribe` by default, for recordings and live audio.
- The ports are `Voice` and `Transcriber[Recording]` or `Transcriber[LiveAudio]`. They
  replace `TextToSpeech`, `IncrementalTextToSpeech`, `SpeechToText`,
  `StreamingSpeechToText`, `Connectable` and the ports of `vocalbin.openai.realtime`.
- `vocalbin.openai.realtime` is removed. `Transcriber.listen()` returns the shared
  events, and `turns.end_turn()` replaces `flush()`.
- `Transcript.raw` is typed with `pydantic.JsonValue`. Narrow a value before you use it,
  for example with `isinstance(raw["text"], str)`.
- The `type` of an event is a member of the new `vocalbin.events.EventType`, a `StrEnum`
  with the old values.
- `words`, `languages` and `languages_hinted` of Deepgram's turn events are tuples
  instead of lists.

### Added

- `Speech` and `Transcription` can be awaited for the complete result or iterated as it
  arrives. Awaiting live audio returns the first finished turn.
- `audio.save(path)` writes a file and adds the header that a `.wav` file needs.
- Voices of every provider accept text chunks. ElevenLabs and Piper collect them first.
- OpenAI accepts `gpt-transcribe` for recordings, with several languages and `keyterms`.
- Deepgram and Cartesia choose the transport themselves, so every format works with every
  call.
- Deepgram chooses the model for live audio from `language`.

### Changed

- `vocalbin[realtime]` contains everything for live audio with OpenAI, including
  resampling.
- The connections to OpenAI, ElevenLabs, Deepgram and Cartesia keep idle HTTP connections
  for 120 seconds instead of 5, so a turn after a pause skips the handshake. SDK and
  HTTP clients you inject keep their own limits.
- Development checks use Smelt 0.34.0 and its House Policy.

### Deprecated by OpenAI

- OpenAI shuts down the `gpt-4o` transcription models and `whisper-1` on 2027-02-26. The
  new default `gpt-transcribe` is not affected.

### Fixed

- Refused connections, rejected WebSocket handshakes, dropped connections and failed
  transcriptions raise `ProviderError` for every provider. Before, some of them surfaced
  as `OSError`, `RuntimeError` or exceptions of `websockets` and `httpx2`; the original
  stays available as `__cause__`.
- Errors of your own text or audio source are no longer reported as provider failures.
- An error that your text or audio source raises while a stream is being stopped is
  logged. Before, it disappeared without a trace.
- Cartesia and Deepgram skip live event types they do not know and log them at
  debug level. Before, a new provider event ended the conversation with a `ValueError`.
- Deepgram opens the sockets of parallel speeches at the same time. Before,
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

[Unreleased]: https://github.com/mathisarends/vocalbin/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.12.0
[0.11.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.11.0
[0.10.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.10.0
[0.9.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.9.0
[0.8.0]: https://github.com/mathisarends/vocalbin/releases/tag/v0.8.0
