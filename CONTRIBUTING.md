# Contributing to vocalbin

Thanks for your interest in improving `vocalbin`. This project is intentionally
small: a typed, asynchronous wrapper around OpenAI's speech, realtime
transcription, and realtime translation APIs. A small API surface, clear types,
few required dependencies and predictable behavior matter more than a long
feature list.

## Scope: read the Vision first

Before opening an issue or pull request, please read [`vision.md`](vision.md). It
defines what this library does, what it deliberately does **not** do, and the
guardrails for future changes.

A change is in scope only if you can answer **yes** to the five questions listed
under _"Guideline for pull requests"_ in [`vision.md`](vision.md) — in
short:

1. Does it directly support one of vocalbin's request-response or realtime OpenAI
   audio flows?
2. Does it fit the existing request/response/port/client boundaries without adding
   application-specific dependencies?
3. Does the public API stay small, async, typed and understandable?
4. Is the added dependency or complexity justified by a concrete benefit?
5. Are behavior, validation and backward compatibility covered by tests?

Work that needs general audio processing, framework integration, persistence,
voice-agent behavior or orchestration belongs in the calling application or a
separate package, not here.

## Development setup

```bash
uv sync
uv sync --extra audio
uv run mypy
uv run pytest
```

Tests run offline against fake clients, so no `OPENAI_API_KEY` is required for the
suite. A key is only needed to run the scripts in [`examples/`](examples/) against
the real API.

## Code conventions

These follow [`AGENTS.md`](AGENTS.md):

- Use absolute imports everywhere, including package re-exports in `__init__.py`.
- Model provider interfaces with `ABC` and `@abstractmethod`, not `Protocol`.
  Keep the provider ports beside the models they describe: speech ports in
  `vocalbin/ports.py`, realtime ports in `vocalbin/openai/realtime/ports.py`.
- Do not write comments; keep docstrings to ports and other ABCs. Put a non-obvious
  reason into a name, a test name or the
  [provider notes](docs/contributing/development.md#provider-behavior-the-code-relies-on).
- Validate model capabilities up front (see `vocalbin/openai/stt/models.py`) and keep
  raw provider data available on responses rather than discarding it.

## Pull requests

- Keep changes focused; split unrelated work into separate pull requests.
- Add or update tests for any behavior, validation rule or capability change.
- Update the provider's page in [`docs/providers/`](docs/providers/) and the
  relevant script(s) in [`examples/`](examples/) when you add or change a model,
  voice, format or parameter. The [`README.md`](README.md) shows only the idea and
  the core API; see
  [development](docs/contributing/development.md#maintain-the-docs).
- Make sure `uv run pytest` and
  `uv run smelt check --strict-coverage --fail-on warning` pass before submitting.

A pull request that widens the project's scope only because the implementation is
technically possible here should be declined or split, as described in
[`vision.md`](vision.md).
