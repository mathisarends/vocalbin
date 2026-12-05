# vocalbin documentation

vocalbin is a small async library for speech APIs. Start with clients and handles;
add streaming and live conversations when your application needs them. The guides
are listed from simple to advanced.

See the [changelog](../CHANGELOG.md) for upgrade steps and earlier releases.

| I want to... | Read |
| --- | --- |
| Speak, transcribe, set options and handle errors | [Clients, handles and results](guides/handles.md) |
| Play audio as it arrives, and stop it | [Streaming](guides/streaming.md) |
| Write code that works with any provider | [Ports and shared clients](guides/ports.md) |
| Switch to a Deepgram Flux voice | [Migrate to Flux TTS](guides/migrate-to-flux-tts.md) |
| Speak while an LLM writes, follow turns, allow interruptions | [Live conversations](guides/conversations.md) |
| Transcribe or translate live with OpenAI | [OpenAI realtime](guides/realtime.md) |
| Get the first audio out sooner, and measure it | [Latency](guides/latency.md) |
| Run a complete example | [Examples](guides/examples.md) |
| Look up a class or method | [API reference](reference/api.md) |
| Contribute or publish a release | [Development](contributing/development.md) |

Models, formats and behavior that belong to one provider:

| Provider | Speaks | Transcribes | Listens live |
| --- | --- | --- | --- |
| [OpenAI](providers/openai.md) | GPT-4o mini TTS, TTS-1 | GPT-4o Transcribe, Whisper | [Realtime sessions](guides/realtime.md) |
| [Cartesia](providers/cartesia.md) | Sonic, from text or text chunks | | Ink 2 |
| [Deepgram](providers/deepgram.md) | Aura and Flux TTS, from text or text chunks | Nova | Flux |
| [ElevenLabs](providers/elevenlabs.md) | Any model of the account | Scribe | |
| [Piper](providers/piper.md) | Local voice models | | |

The [first-audio measurements](benchmarks/2026-10-29-ttfa.md) record a benchmark
run, and the [vision](../vision.md) explains what the library deliberately leaves
out.
