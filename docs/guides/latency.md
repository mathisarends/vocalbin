# First-audio latency

Use `stream()` and forward audio chunks as soon as they arrive instead of
collecting them in a `bytes` object. Pass a complete text when it is already
available; Cartesia and Deepgram also take an async iterable of text chunks, so
the provider receives text as it is produced.

## Reuse a prepared connection

Create one client per application and close it during shutdown. Handles share
the client's connections, so creating them per request costs nothing.

Clients keep idle HTTP connections for 120 seconds. An injected SDK or HTTP client
keeps its own limits; HTTPX closes idle connections after 5 seconds by default.

Cartesia, Deepgram TTS and Piper implement `vocalbin.Connectable`. Call
`connect()` before the first turn; it prepares the provider without generating
speech.

```python
from vocalbin.deepgram import Client, FlushMode

async with Client() as client:
    tts = client.tts(flush_on=FlushMode.FIRST_CHUNK)
    await tts.connect()
    async with tts.stream(phrase_stream) as speech:
        async for chunk in speech:
            await send_to_player(chunk)
```

Deepgram fixes voice and audio format per socket and carries one request at a
time:

- After `tts.connect()`, streams with exactly that handle's options reuse one
  socket and are serialized on it.
- Streams with other options open and close their own socket, as every stream
  does without `connect()`. Connect a second handle to keep another voice warm.
- Cancellation, an error, or leaving a stream early discards its socket. The
  next request reconnects; requests that fail after sending text are not
  automatically replayed.

Cartesia supports multiple contexts on one connection. `client.connect()`
prepares the socket all later streams share, and leaving a stream early cancels
its generation on the server. The `max_buffer_delay_ms` option controls the
text buffer. Start comparisons at `0` for complete phrases or try a small
buffer for incoming tokens, and compare naturalness as well as latency.

For OpenAI, reuse the same client and choose
`response_format=TextToSpeechFormat.PCM` when the consumer accepts raw PCM. The
wrapper passes HTTP response chunks through without waiting for the complete
response. For Piper, `connect()` loads the voice model in a worker thread;
without it the first synthesis pays for loading.

## Stop as soon as the audio is no longer needed

A stream that is left through `async with`, or cancelled with
`speech.cancel()` from another task, ends its request immediately. Use this for
barge-in: stopping playback without ending the stream keeps the provider
generating, and on Deepgram's reused socket it delays the next turn.

## Choose when Deepgram flushes

`flush_on=FlushMode.END` synthesizes once all text has arrived.
`FlushMode.FIRST_CHUNK` flushes the first non-empty input chunk immediately, then
flushes the rest at EOF. `FlushMode.CHUNK` flushes every non-empty input chunk. A
single-chunk request sends only one flush in every mode. Set the policy on the handle or override it per
`stream()` call. `session()` ignores it and synthesizes exactly where `flush()`
is called.

An earlier flush does not guarantee lower TTFA: complete phrases can already
trigger audio before EOF. In the [first live measurements](../benchmarks/2026-10-29-ttfa.md),
`FlushMode.END` was faster than `FlushMode.FIRST_CHUNK` for the tested phrase stream. Compare the
policies with your actual input instead of assuming the early-flush mode wins.

Feed complete phrases to the early-flush modes. Sending one token at a time can
hurt prosody and exhaust [Deepgram's 20-flush/60-second budget](https://developers.deepgram.com/docs/tts-ws-flush).
The limiter is shared by all streams of one client, including reconnects, and
waits before sending a flush when that budget is exhausted. Every acknowledgement
is drained before the connection is reused.

## Run the benchmark

The repository tool reports JSON and makes real, billable requests for the
selected remote provider. It does not play or save audio. Use the same text,
voice/model, encoding, machine and network for comparisons. The script loads a
local `.env` for credentials.

```console
uv run --extra deepgram python scripts/benchmark_tts.py --provider deepgram --runs 10
uv run --extra cartesia python scripts/benchmark_tts.py --provider cartesia --voice YOUR_VOICE_ID --buffer-delay-ms 0 --runs 10
uv run python scripts/benchmark_tts.py --provider openai --runs 10
uv run --extra piper python scripts/benchmark_tts.py --provider piper --model-path voices/en.onnx --runs 10
```

`--mode cold` creates a new client for each sample. `--mode warm` retains one
client, calls `connect()` where supported, and drains `--warmup` requests before
taking samples. `--mode both` is the default. These labels describe
client/connection lifecycle; they cannot force a remote model into a cold or
warm server state. For Piper, a cold sample includes loading the voice model.

Deepgram runs are automatically spaced outside the measured requests, using the
expected flush count, to avoid exhausting its rolling flush budget during normal
comparisons. The report records `request_pause_ms`. Set `--pause-ms 0` to measure
bursts including limiter waits, or choose another gap explicitly. Other providers
have no automatic pause. Request timeouts must cover any simulated delays and
intentional rate-limit waits.

For incremental text, pass explicit phrase chunks and optional simulated arrival
delays. The text producer runs concurrently with connection setup.

```console
uv run --extra deepgram python scripts/benchmark_tts.py --provider deepgram --text-chunks "Hello! " "How can I help?" --chunk-delay-ms 300 --flush-on first_chunk --runs 10
uv run --extra deepgram python scripts/benchmark_tts.py --provider deepgram --text-chunks "Hello! " "How can I help?" --chunk-delay-ms 300 --flush-on end --runs 10
```

Measurements:

- `first_audio_ms`: start of stream consumption to the first non-empty audio chunk,
  including connection setup and simulated text delays when applicable.
- `first_text_ms`: availability of the first input chunk relative to that start;
  zero when complete text is supplied.
- `text_to_first_audio_ms`: first audio minus first input availability.
- `total_ms` and `audio_bytes`: full stream consumption, with no playback or file
  writes in the measured loop.
- `setup_ms`: client creation, reported separately from TTFA.
- `connect_ms`: explicit preparation for warm runs (socket setup or model
  loading), outside TTFA.

The summary reports the median and nearest-rank p95 of `first_audio_ms`. Ten runs
are a quick check; use more samples for a useful p95. Empty responses and failed
or timed-out requests fail the benchmark rather than producing favorable samples.
The configured timeout applies to each request and to explicit connection setup.

Raw PCM prevents a container header from being counted as the first audio data.
Audio byte arrival and audible playback are separate measurements: decoder,
resampling, network forwarding and playback prefill can add latency afterwards.
When the library is used through a server, measure time at the final consumer too
so proxy/server buffering is included.
