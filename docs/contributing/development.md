# Development and releases

Read the [vision](../../vision.md) for what belongs in the library and
[Contributing](../../CONTRIBUTING.md) before opening a pull request.

```bash
uv sync --all-extras
uv run smelt style sync --check --active
uv run ruff check --no-fix --no-fix-only
uv run ruff format --check
uv run smelt check
uv run mypy
uv run pytest
```

Tests run offline against fake clients and require 100% statement and branch
coverage.

The source conventions are the Smelt House Style in `.smelt/style.yml` and the
project choices in [`smelt.yml`](../../smelt.yml). `uv run smelt check --changed`
reports only new findings. Install the Codex skill with `uv run smelt skill install`;
add `--force` after an upgrade.

Keep provider SDKs out of the shared core, including through intermediate
imports. Put public methods before their private helpers and make parameters
after the third positional argument keyword-only. In async tests, bound waits
for events and tasks so a stalled stream fails the test.

Import provider SDKs inside the function that needs them, so that a provider package
imports without its extra. Ruff's `TID253` rejects them at module level.

Never edit `.smelt/style.yml`. After raising the `smelt-cli` pin, update it with
`uv run smelt style sync`
([House Style](https://github.com/mathisarends/smelt/blob/main/docs/policy.md)).

## Provider behavior the code relies on

These facts about services and SDKs explain code that looks unusual. Update them
when a provider changes.

### All providers

- Credentials come from the process environment only. Loading a `.env` file is the
  application's decision.
- Cancelling an `asyncio.to_thread()` call does not stop the thread. A file that
  opens after the cancellation still has to be closed.
- Cancelling a speech or transcription interrupts the waiting consumer as `asyncio.timeout()` does. A
  cancellation requested by anyone else still propagates.
- HTTPX closes idle connections after 5 seconds, which is shorter than most pauses in
  a conversation. Each connection raises the limit to `KEEPALIVE_SECONDS`.
- `OSError` is translated only while connecting, because later it can come from the
  caller's own audio or text source.
- `with_options()` copies the object and borrows its connection. Only the original
  closes it, so that a short-lived variant never cuts off others.
- Awaiting live audio returns after the first `TurnEnd` and closes the connection. The
  empty transcript stands for audio that ended without speech.
- `AudioFormat.sample_rate` is `None` when a provider does not document the rate of
  a compressed codec.

### OpenAI

- The SDK rewinds a file-like request body through `seekable()`, `tell()` and
  `seek()` before a retry. Older SDK versions iterate the body again instead.
- The SDK encodes the form itself when the content type starts with lowercase
  `multipart/form-data`. The upload sends `Multipart/form-data`, which is equivalent
  for the server and leaves the already encoded body alone.

### OpenAI realtime

- The SDK opens the socket, so its key, headers and base URL apply to live audio too.
  It does not wrap handshake and connection errors of `websockets`.
- A session does not end on its own. It is over once the input is cleared and every
  committed item is transcribed.
- `input_audio_buffer.cleared` is the barrier after the final commit. Transcriptions
  of committed items can complete out of order around it.
- Server-side turn detection can commit the buffer before the final manual commit
  arrives. The service then reports an empty commit, which is not a failure. The
  final commit carries an event ID so that only this error is ignored.
- Manual commits during turn detection can assign a different item ID. The next
  committed item takes over the turn whose start was reported.
- A commit without a preceding `speech_started` contains only silence when turn
  detection is on, so its transcript is not a turn.
- SoXR's `LQ` filter is bandlimited and keeps little audio buffered, which suits live
  input better than the higher qualities.

### Cartesia

- The SDK does not wrap handshake and connection errors of `websockets`.
- MP3 and WAV are not available over the WebSocket. They use HTTP.
- The SDK routes messages to one queue per context. Closing the socket only stops its
  listener, so the receive iterator never ends. The stream also watches
  `wait_closed()`.
- The SDK unregisters a context after yielding its terminal message. The stream
  therefore advances the iterator once more before it ends.

### Deepgram

- The SDK has no `close()`. The connection owns the HTTP transport to close it.
- A complete text without a warm socket goes over HTTP, which saves the handshake and
  the flush. Text chunks and warm voices use the WebSocket.
- Aura and Flux start speaking on their own, so vocalbin flushes once, at the end of
  the text. Flushing Aura after each sentence was
  [measured](../guides/latency.md#when-deepgram-speaks) and gained nothing.
- Deepgram allows 20 Aura flushes per 60 seconds. The next one waits.
- Compressed formats and containers are not available over the WebSocket.
- Flux sends no `EndOfTurn` when the audio stops right after the last word. vocalbin
  ends such a turn with its latest transcript, as OpenAI and Cartesia do.
- A failed handshake reports the request headers, including the API key. The chained
  SDK error is stripped of it before it can reach a traceback.
- Message types that the SDK does not know arrive as plain dictionaries.
- WebSocket options are query parameters, so numbers become strings.
- `transcribe_file()` takes no sample rate. Headerless audio puts it in the query.
- The `type` of a `TurnInfo` message would overwrite the type of the vocalbin event.
- The SDK retries with the same request body, which HTTPX iterates again. The file is
  rewound at the start of every iteration.
- Binary audio frames carry no turn ID, so streams use a shared socket one at a time.
- A response can arrive while `send_flush()` is still awaiting the socket, so a flush
  counts as pending before it is sent.
- Flux acknowledges `Flush` before all audio of the turn has arrived;
  `SpeechMetadata` marks the end. Aura answers `Flushed` after the audio.
- The SDK keeps its connection object after the peer closes the socket, so the socket
  state is checked before reuse.
- MP3 and AAC are always 22,050 Hz and Opus is 48,000 Hz. Deepgram rejects a sample
  rate for them.

### ElevenLabs

- The `/stream` endpoint has no WAV output, so WAV files come from the plain endpoint.

### Piper

- A speech announces its format before the model is loaded. The sample rate comes from
  the JSON description beside the model.
- Closing a speech shuts the buffer down before it joins the producer thread, because
  the producer may be blocked on a full buffer.

## Maintain the docs

The README contains the core API and links. Put explanations under `docs/guides/`,
provider specifics under `docs/providers/`, API summaries under `docs/reference/`
and contributor material here. Add new pages to the
[documentation index](../index.md) and new scripts to the
[examples guide](../guides/examples.md). Keep public documentation in English.

README links are absolute because PyPI renders the file as well; links between
other pages are relative.

## Release to PyPI

`.github/workflows/release.yml` publishes `vocalbin` to PyPI when a `v*` tag is
pushed. Authentication uses PyPI Trusted Publishing (OIDC); no API token is
stored in GitHub.

### Configure Trusted Publishing once

1. Create a GitHub environment named `pypi` under **Settings > Environments**.
   Optionally require approval and restrict deployments to tags matching `v*`.
2. Add a GitHub Trusted Publisher to the `vocalbin` project on PyPI:

   | Setting | Value |
   | --- | --- |
   | Owner | `mathisarends` |
   | Repository | `vocalbin` |
   | Workflow | `release.yml` |
   | Environment | `pypi` |

If the PyPI project does not exist yet, create a pending publisher at
<https://pypi.org/manage/account/publishing/> using the same values.

### Prepare a release

Record the changes in [the changelog](../../CHANGELOG.md) and set the release date
there. Then set the release version in a release PR, which keeps `pyproject.toml`
and `uv.lock` in sync:

```bash
uv version 0.2.0
uv run pytest
git add CHANGELOG.md pyproject.toml uv.lock
git commit -m "Release 0.2.0"
```

After the PR is merged and the `Tests` workflow succeeds on `main`, tag the merged
commit:

```bash
git switch main
git pull --ff-only origin main
version="$(uv version --short)"
git tag -a "v$version" -m "Release v$version"
git push origin "v$version"
```

The release workflow then:

1. Confirms that the tagged commit belongs to `main` and the tag matches the
   version in `pyproject.toml`.
2. Installs the locked dependencies and runs all tests with 100% statement and
   branch coverage.
3. Builds the wheel and source distribution, checks their metadata, and installs
   the wheel in a clean environment.
4. Publishes the verified artifacts to PyPI through OIDC.
5. Creates a GitHub Release with generated notes and both distributions attached.

Check that the workflow succeeds and that the version appears on both PyPI and
GitHub.

### Failures

- PyPI versions are immutable. Fix a broken release with a new version; yank the
  old version if necessary.
- An OIDC error usually means the owner, repository, workflow, or environment
  differs from the PyPI Trusted Publisher configuration.
- A mismatched tag is rejected before publishing. Create a tag matching
  `uv version --short`.
