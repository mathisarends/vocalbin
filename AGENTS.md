# Repository conventions

Write code in the style of its neighbors, then run `uv run smelt check --changed`
and repair new findings. Use `uv run smelt explain <rule>` when a finding is unclear.
Before committing, run every check, also when an earlier one fails:

```bash
uv run smelt policy check --active
uv run ruff check --no-fix --no-fix-only
uv run ruff format --check
uv run smelt check
```

- Name modules and packages without a leading underscore. Python special
  modules such as `__init__.py` and `__main__.py` keep their standard names.
- Use absolute imports everywhere, including package re-exports in `__init__.py`.
- Model provider interfaces with `ABC` and `@abstractmethod`, not `Protocol`.
- Keep the ports in `vocalbin/ports.py`. Every provider implements them in
  `voice.py` and `transcriber.py`.
- Keep credential loading beside each provider's connection (e.g.
  `vocalbin/openai/credentials.py`, `vocalbin/cartesia/credentials.py`) and use
  `pydantic-settings`. Providers with no remote credentials (e.g. the local
  `vocalbin/piper/config.py`) follow the same beside-the-connection,
  `pydantic-settings` pattern but are named `config.py`, not `credentials.py`.
- Declare `__all__` only in `__init__.py`; regular modules must not repeat their
  public names in a trailing `__all__`.
- Do not write comments. Docstrings belong only on ports and other ABCs, where they
  state the contract. Put a non-obvious reason into a name, a test name, or
  "Provider behavior the code relies on" in `docs/contributing/development.md`.
- Keep the reason in `# smelt: ignore[...]` and `# noqa: ... --`; it states a fact
  about the code.
