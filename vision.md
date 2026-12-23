# Vision

## What it does

`vocalbin` is a small, standalone Python library for speech APIs. It offers a
clean, typed, async API for two things:

- **Text to speech**: a `Voice` speaks a text, in one piece or as a stream, also
  while the text is still being written (Cartesia, Deepgram, ElevenLabs, Piper)
- **Speech to text**: a `Transcriber` listens to a recording (OpenAI, Deepgram,
  ElevenLabs) or to live audio, turn by turn (OpenAI, Cartesia, Deepgram)

It wraps each provider's SDK behind stable ABC ports, validates model
capabilities early, returns results in one shape without dropping the raw
provider data, and exposes typed events for live audio. A thin credentials
boundary reads the environment variables the providers need. The library stays
independent of any application's settings, web, storage, and domain code.

The goal is to stay small: a minimal API surface, clear types, few required
dependencies, and predictable behavior over a long feature list. Provider SDKs and
WebSocket dependencies remain optional.

## How the API is shaped

There is one canonical way per task, and it is the same for every provider, so
switching or combining providers does not mean learning a second library:

- **Two objects.** A `Voice` and a `Transcriber` hold their options and their
  connection. They are created once and closed once.
- **One method each.** `speak()` and `listen()` return an object that can be awaited
  for the complete result or iterated as it arrives.
- **Options belong to the object.** They are typed keyword arguments, validated at
  construction. `with_options()` derives a variant that shares the connection.
- **Results share one shape.** Audio comes with its format, transcripts with
  their raw payload, live turns as shared events, failures as one error.
- **The library decides what it can.** Transport, socket reuse, flushing and the
  model for live audio follow from the call instead of being options.

Only what providers genuinely share is shared. Provider-specific options stay
on the provider's class instead of being forced into a common denominator.

## What it does not do

`vocalbin` is not a general audio or voice-agent platform. Out of scope:

- Microphones, playback, mixing, or device orchestration
- Speech translation
- Conversion, cutting, normalization, or other signal processing
- Persistence, uploads, object storage, or databases
- Realtime voice agents, assistant dialogs, orchestration, or telephony
- Web, UI, CLI, or application-specific integrations
- Credentials or settings beyond the env vars the providers need,
  including reading `.env` files
- Application business logic or dependencies on other projects

Two conversions exist because a call would fail without them: live audio is
resampled to the rate OpenAI expects, and `Audio.save("x.wav")` adds a WAV header.

Provider-independent ports define the boundary. Unifying many speech providers into
one large abstraction is a non-goal: the shared core stays limited to audio,
transcripts, turn events, streams and errors.

## Guideline for pull requests

A change fits if it directly improves one of the two core flows while respecting
the library boundary—for example: new models, voices, formats, events, or
parameters of a supported provider; fixes to capability validation and result
normalization; better typing or error handling;
backward-compatible API simplifications; tests, docs, and packaging.

Before accepting a PR, all of these should be yes:

1. Does it directly support speaking or transcribing?
2. Does it fit `Voice`, `Transcriber` and the shared results without
   application-specific dependencies?
3. Does the public API stay small, async, typed, and understandable?
4. Is the added dependency or complexity worth it?
5. Are behavior, validation, and backward compatibility covered by tests?

Changes needing general audio processing, framework integration, persistence,
voice-agent behavior, or orchestration belong in the calling application or a
separate package. Reject or split a PR that widens scope just because it's
technically possible here. What matters is not whether a feature involves audio,
but whether it improves one of the two supported flows.
