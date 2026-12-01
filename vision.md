# Vision

## What it does

`vocalbin` is a small, standalone Python library for speech APIs. It offers a
clean, typed, async API for four things:

- Transcribe audio files or bytes (OpenAI, Deepgram, ElevenLabs)
- Turn text into audio, in one piece or as a stream (OpenAI, Cartesia, Deepgram,
  ElevenLabs, Piper)
- Follow a live conversation turn by turn (Cartesia Ink, Deepgram Flux)
- Stream live transcripts and speech-to-speech translation with OpenAI Realtime

It wraps each provider's SDK behind stable ABC ports, validates model
capabilities early, returns results in one shape without dropping the raw
provider data, and exposes typed events for live sessions. A thin credentials
boundary reads the environment variables the clients need. The library stays
independent of any application's settings, web, storage, and domain code.

The goal is to stay small: a minimal API surface, clear types, few required
dependencies, and predictable behavior over a long feature list. Provider SDKs,
WebSocket and microphone dependencies remain optional.

## How the API is shaped

Every provider is used the same way, so switching or combining providers does
not mean learning a second library:

- **One client per provider** owns connections and credentials. It is created
  once and closed once.
- **Handles carry options.** `client.tts(...)` and `client.stt(...)` return
  cheap, immutable handles; a call may override options once, and
  `with_options()` derives a new handle. Options are typed keyword arguments.
- **Results share one shape.** Audio comes with its format, transcripts with
  their raw payload, live turns as shared events, failures as one error family.
- **Streams are explicit resources.** A stream knows its audio format before
  the first chunk and ends its request the moment it is left or cancelled.
- **Convenience first, control on request.** The short path is the default;
  connection warm-up, sessions with manual flushing, cancellation and the
  provider's own SDK object are available without leaving the library.

Only what providers genuinely share is shared. Provider-specific options stay
on the provider's handle instead of being forced into a common denominator.

## What it does not do

`vocalbin` is not a general audio or voice-agent platform. Out of scope:

- Playback, mixing, resampling, or device orchestration
- Conversion, cutting, normalization, or other signal processing
- Persistence, uploads, object storage, or databases
- Realtime voice agents, assistant dialogs, orchestration, or telephony
- Web, UI, CLI, or application-specific integrations
- Credentials or settings beyond the env vars the provider clients need,
  including reading `.env` files
- Application business logic or dependencies on other projects

The optional microphone adapter only supplies the PCM16 input required by the two
realtime flows. It is not intended to become a general recording or device-control
layer.

Provider-independent ports define the boundary. Unifying many speech providers into
one large abstraction is a non-goal: the shared core stays limited to audio,
transcripts, turn events, streams and errors.

## Guideline for pull requests

A change fits if it directly improves one of the four core flows while respecting
the library boundary—for example: new models, voices, formats, events, or
parameters of a supported provider; fixes to capability validation and result
normalization; better typing, error handling, or client config;
backward-compatible API simplifications; tests, docs, and packaging.

Before accepting a PR, all of these should be yes:

1. Does it directly support one of vocalbin's request-response or live speech
   flows?
2. Does it fit the existing client, handle, port, and result boundaries without
   application-specific dependencies?
3. Does the public API stay small, async, typed, and understandable?
4. Is the added dependency or complexity worth it?
5. Are behavior, validation, and backward compatibility covered by tests?

Changes needing general audio processing, framework integration, persistence,
voice-agent behavior, or orchestration belong in the calling application or a
separate package. Reject or split a PR that widens scope just because it's
technically possible here. What matters is not whether a feature involves audio,
but whether it improves one of the four supported flows.
