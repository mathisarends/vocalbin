# Examples

The examples form a learning path in three stages. Read each stage in numeric order:

1. [`getting_started/`](getting_started): speak, transcribe, set options and stream.
2. [`applications/`](applications): ports, text chunks, interruption and live turns.
3. One directory per provider: [`openai/`](openai), [`cartesia/`](cartesia),
   [`deepgram/`](deepgram), [`elevenlabs/`](elevenlabs) and [`piper/`](piper).

Run one from the repository root:

```bash
uv run --extra deepgram python -m examples.getting_started.01_speak
```

The [examples guide](../docs/guides/examples.md) describes every example.
