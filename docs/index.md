# vocalbin documentation

vocalbin is a small async library for speech APIs: a `Voice` speaks, a `Transcriber`
listens. The guides are listed from simple to advanced.

See the [changelog](../CHANGELOG.md) for upgrade steps and earlier releases.

| I want to... | Read |
| --- | --- |
| Speak, transcribe, set options and handle errors | [Voices, transcribers and results](guides/voices-and-transcribers.md) |
| Play audio as it arrives, and stop it | [Streaming](guides/streaming.md) |
| Write code that works with any provider | [Ports and shared connections](guides/ports.md) |
| Speak while an LLM writes, follow turns, allow interruptions | [Live conversations](guides/conversations.md) |
| Get the first audio out sooner, and measure it | [Latency](guides/latency.md) |
| Switch to a Deepgram Flux voice | [Migrate to Flux TTS](guides/migrate-to-flux-tts.md) |
| Run a complete example | [Examples](guides/examples.md) |
| Look up a class or method | [API reference](reference/api.md) |
| Contribute or publish a release | [Development](contributing/development.md) |

Models, formats and behavior that belong to one provider:

| Provider | Speaks | Recordings | Live audio |
| --- | --- | --- | --- |
| [OpenAI](providers/openai.md) | | GPT Transcribe, Whisper | GPT Transcribe |
| [Cartesia](providers/cartesia.md) | Sonic, while text arrives | | Ink 2 |
| [Deepgram](providers/deepgram.md) | Aura and Flux, while text arrives | Nova | Flux |
| [ElevenLabs](providers/elevenlabs.md) | Any model of the account | Scribe | |
| [Piper](providers/piper.md) | Local voice models | | |

The [first-audio measurements](benchmarks/2026-10-29-ttfa.md) record a benchmark
run, and the [vision](../vision.md) explains what the library deliberately leaves
out.
