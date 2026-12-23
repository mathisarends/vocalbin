# First-audio latency

Iterate the speech and forward chunks as soon as they arrive instead of awaiting the
complete audio. Pass a complete text when it is already available; Cartesia and
Deepgram also start speaking while an async iterable of text is still running.

## Reuse a prepared connection

Create one voice per application and close it during shutdown. `with_options()`
shares its connection, so deriving a variant per request costs nothing.

vocalbin keeps idle HTTP connections for 120 seconds. An injected SDK or HTTP client
keeps its own limits; HTTPX closes idle connections after 5 seconds by default.

Call `warm_up()` before the first turn. It prepares the provider without generating
speech, and it is optional everywhere:

| Provider | `warm_up()` |
| --- | --- |
| Cartesia | opens the one WebSocket that all voices of the connection share |
| Deepgram | opens and keeps one WebSocket for this voice and format |
| Piper | loads the voice model in a worker thread |
| ElevenLabs | does nothing |

```python
from vocalbin import deepgram

async with deepgram.Voice() as voice:
    await voice.warm_up()
    async with voice.speak(llm_answer) as speech:
        async for chunk in speech:
            await send_to_player(chunk)
```

Deepgram fixes voice and audio format per socket and carries one request at a time:

- After `warm_up()`, speeches with exactly these options reuse one socket and run one
  after another. Warm up a second variant to keep another voice ready.
- Without it, a text stream opens and closes its own socket, and a complete text uses
  an HTTP request.
- Cancelling, an error, or leaving a speech early discards its socket. The next one
  reconnects; a request that fails after sending text is not repeated.

Cartesia runs several speeches concurrently on one socket. Leaving a speech early
cancels it on the server. `max_buffer_delay_ms` controls Cartesia's text buffer. Start
comparisons at `0` for complete phrases or try a small buffer for single tokens, and
compare naturalness as well as latency.

## Stop as soon as the audio is no longer needed

Leaving `async with` or calling `speech.cancel()` from another task ends the request
immediately. Use this for barge-in: stopping playback without ending the speech keeps
the provider generating, and on Deepgram's reused socket it delays the next turn.

## When Deepgram speaks

Deepgram starts speaking while your text is still arriving. vocalbin asks for the rest
with one flush at the end of the text. There is nothing to configure.

Flushing after every sentence does not help. Measured on 23 December 2026 with
`aura-2-thalia-en` over a warm connection, 8 runs each:

| Text | First audio, flush per sentence | First audio, flush at the end |
| --- | ---: | ---: |
| Two phrases, 300 ms apart | 239 ms | 243 ms |
| Two sentences, 1500 ms apart | 246 ms | 246 ms |

[Deepgram allows 20 flushes per 60 seconds](https://developers.deepgram.com/docs/tts-ws-flush),
so the 21st streamed reply within a minute waits.

## Run the benchmark

The repository tool reports JSON and makes real, billable requests for the
selected remote provider. It does not play or save audio. Use the same text,
voice, format, machine and network for comparisons. The script loads a
local `.env` for credentials.

```console
uv run --extra deepgram python scripts/benchmark_tts.py --provider deepgram --runs 10
uv run --extra cartesia python scripts/benchmark_tts.py --provider cartesia --voice YOUR_VOICE_ID --buffer-delay-ms 0 --runs 10
uv run --extra piper python scripts/benchmark_tts.py --provider piper --model-path voices/en.onnx --runs 10
```

`--mode cold` creates a new voice for each sample. `--mode warm` retains one
voice, calls `warm_up()`, and drains `--warmup` requests before
taking samples. `--mode both` is the default. These labels describe
the connection; they cannot force a remote model into a cold or
warm server state. For Piper, a cold sample includes loading the voice model.

Deepgram runs are automatically spaced outside the measured requests to stay within
its flush limit. The report records `request_pause_ms`. Set `--pause-ms 0` to measure
bursts, or choose another gap explicitly. Other providers have no automatic pause.
Request timeouts must cover any simulated delays and intentional waits.

For text that arrives in pieces, pass explicit phrases and optional simulated arrival
delays. The text producer runs concurrently with connection setup.

```console
uv run --extra deepgram python scripts/benchmark_tts.py --provider deepgram --text-chunks "Hello! " "How can I help?" --chunk-delay-ms 300 --runs 10
```

Measurements:

- `first_audio_ms`: start of iteration to the first non-empty audio chunk,
  including connection setup and simulated text delays when applicable.
- `first_text_ms`: availability of the first input chunk relative to that start;
  zero when complete text is supplied.
- `text_to_first_audio_ms`: first audio minus first input availability.
- `total_ms` and `audio_bytes`: the complete speech, with no playback or file
  writes in the measured loop.
- `setup_ms`: creating the voice, reported separately from first audio.
- `warm_up_ms`: `warm_up()` in warm runs, outside first audio.

The summary reports the median and nearest-rank p95 of `first_audio_ms`. Ten runs
are a quick check; use more samples for a useful p95. Empty responses and failed
or timed-out requests fail the benchmark rather than producing favorable samples.

Audio byte arrival and audible playback are separate measurements: decoder,
resampling, network forwarding and playback prefill can add latency afterwards.
When the library is used through a server, measure time at the final consumer too
so proxy and server buffering is included.
