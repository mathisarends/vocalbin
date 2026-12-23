# Executable examples

The examples form a learning path in three stages. The numbers give the reading
order within a stage:

1. **[Getting started](#getting-started)**: speak, transcribe, set options and
   stream.
2. **[Applications](#applications)**: ports, text chunks, interruption and
   live turns.
3. **[Providers](#providers)**: every capability of one provider.

Run an example from the checkout with the locked uv environment:

```bash
uv run --extra deepgram python -m examples.getting_started.01_speak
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

These use Deepgram for both directions.

| # | Example | Shows |
| --- | --- | --- |
| 01 | [Speak](../../examples/getting_started/01_speak.py) | A voice, a text and a file |
| 02 | [Round trip](../../examples/getting_started/02_round_trip.py) | Transcribing generated speech; fails if the phrase is lost |
| 03 | [Options](../../examples/getting_started/03_options.py) | Options, variants and early validation |
| 04 | [Stream](../../examples/getting_started/04_stream.py) | Audio chunks and their format |

## Applications

| # | Example | Extras | Shows |
| --- | --- | --- | --- |
| 01 | [Provider independent](../../examples/applications/01_provider_independent.py) | `deepgram` | One voice, two transcribers behind ports |
| 02 | [Text chunks](../../examples/applications/02_text_chunks.py) | `deepgram` | Speaking while a simulated LLM writes, on a warm connection |
| 03 | [Interrupt](../../examples/applications/03_interrupt.py) | `deepgram` | Cancelling playback from another task |
| 04 | [Live turns](../../examples/applications/04_live_turns.py) | `deepgram` | Aura 2 speech feeding Flux turn detection |
| 05 | [Voice turn](#voice-turn) | `cartesia` | Microphone, one live turn, simulated LLM and speaker |

### Voice turn

```bash
uv run --extra cartesia --with sounddevice python -m examples.applications.05_voice_turn
```

[This example](../../examples/applications/05_voice_turn.py) listens to one English
sentence, simulates a streaming LLM and plays the answer as it arrives. See
[live conversations](conversations.md) for the full loop with interruption.

vocalbin contains no microphone and no player.
[`examples/microphone.py`](../../examples/microphone.py) is a complete microphone
built on `sounddevice` that you can copy into your application.

## Providers

Run these by path, with the provider's extra where it has one:

```bash
uv run --extra deepgram python examples/deepgram/text_to_speech.py
```

| Provider | Example | Shows |
| --- | --- | --- |
| OpenAI | [Speech to text](../../examples/openai/speech_to_text.py) | Every model and response format |
| OpenAI | [Live audio](#openai-live-audio) | Transcribing the microphone |
| Cartesia | [Text to speech](../../examples/cartesia/text_to_speech.py) | Formats, tuning and text chunks |
| Cartesia | [Speech to text](../../examples/cartesia/speech_to_text.py) | Sonic 3.5 speech feeding Ink 2 |
| Deepgram | [Text to speech](../../examples/deepgram/text_to_speech.py) | Formats, a warm socket and text chunks |
| Deepgram | [Speech to text](../../examples/deepgram/speech_to_text.py) | Transcribing a recording with Nova 3 |
| ElevenLabs | [Round trip](../../examples/elevenlabs/round_trip.py) | Speaking and transcribing |
| Piper | [Text to speech](../../examples/piper/text_to_speech.py) | Local synthesis |

### OpenAI live audio

The first example prints one spoken turn, the second follows a conversation in the
terminal:

```bash
uv run --extra realtime --with sounddevice python -m examples.openai.realtime.transcription
uv run --extra realtime --with sounddevice python -m examples.openai.realtime.semantic_vad
```

See [OpenAI](../providers/openai.md#live-audio).
