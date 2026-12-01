# Executable examples

The examples form a learning path in three stages. The numbers give the reading
order within a stage:

1. **[Getting started](#getting-started)**: speak, transcribe, set options and
   stream.
2. **[Applications](#applications)**: ports, incremental text, interruption and
   live turns.
3. **[Providers](#providers)**: every capability of one provider.

Run an example from the checkout with the locked uv environment:

```bash
uv run python -m examples.getting_started.01_speak
```

The examples call the real providers, which is billable. They load a local `.env`
for credentials and write audio to `examples/output/` (git-ignored).

| Provider | Environment |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Cartesia | `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID` |
| Deepgram | `DEEPGRAM_API_KEY` |
| ElevenLabs | `ELEVENLABS_API_KEY` |
| Piper | `PIPER_MODEL_PATH`, optionally `PIPER_CONFIG_PATH` |

## Getting started

These use OpenAI and need no extra.

| # | Example | Shows |
| --- | --- | --- |
| 01 | [Speak](../../examples/getting_started/01_speak.py) | A client, a handle and a call |
| 02 | [Round trip](../../examples/getting_started/02_round_trip.py) | Transcribing generated speech; fails if the phrase is lost |
| 03 | [Options](../../examples/getting_started/03_options.py) | Overrides, derived handles and early validation |
| 04 | [Stream](../../examples/getting_started/04_stream.py) | Audio chunks and their format |

## Applications

| # | Example | Extras | Shows |
| --- | --- | --- | --- |
| 01 | [Provider independent](../../examples/applications/01_provider_independent.py) | `deepgram` | Mixing two providers behind ports |
| 02 | [Text chunks](../../examples/applications/02_text_chunks.py) | `deepgram` | Speaking while a simulated LLM writes, on a warm connection |
| 03 | [Session](../../examples/applications/03_session.py) | `deepgram` | Sending text and flushing while audio arrives |
| 04 | [Interrupt](../../examples/applications/04_interrupt.py) | | Cancelling playback from another task |
| 05 | [Live turns](../../examples/applications/05_live_turns.py) | `deepgram` | Aura 2 speech feeding Flux turn detection |
| 06 | [Voice turn](#voice-turn) | `cartesia`, `audio` | Microphone, live turn, simulated LLM and speaker |

### Voice turn

`uv run --extra cartesia --extra audio python -m examples.applications.06_voice_turn`
records one English turn from the microphone, sends it through Ink 2, simulates a
streaming LLM response and plays the Sonic 3.5 answer as it arrives. Timestamped
logs show the latency of each stage. See
[live conversations](conversations.md) for the full loop with interruption.

## Providers

Run these by path, with the provider's extra where it has one:

```bash
uv run --extra deepgram python examples/deepgram/text_to_speech.py
```

| Provider | Example | Shows |
| --- | --- | --- |
| OpenAI | [Text to speech](../../examples/openai/text_to_speech.py) | Every model, voice and format |
| OpenAI | [Speech to text](../../examples/openai/speech_to_text.py) | Every model and response format |
| OpenAI | [Realtime](#openai-realtime) | Live transcription and translation |
| Cartesia | [Text to speech](../../examples/cartesia/text_to_speech.py) | Request-response, streaming and session calls |
| Cartesia | [Speech to text](../../examples/cartesia/speech_to_text.py) | Sonic 3.5 speech feeding Ink 2 |
| Deepgram | [Text to speech](../../examples/deepgram/text_to_speech.py) | REST and WebSocket calls |
| Deepgram | [Speech to text](../../examples/deepgram/speech_to_text.py) | Transcribing a recording with Nova 3 |
| ElevenLabs | [Round trip](../../examples/elevenlabs/round_trip.py) | Speaking and transcribing |
| Piper | [Text to speech](../../examples/piper/text_to_speech.py) | Local synthesis |

### OpenAI realtime

These read the microphone and render partial results in the terminal:

```bash
uv run --extra audio python -m examples.openai.realtime.transcription
uv run --extra audio python -m examples.openai.realtime.semantic_vad
uv run --extra audio python -m examples.openai.realtime.translation
```

See [the realtime guide](realtime.md).
