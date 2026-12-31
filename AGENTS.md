# Repository conventions

Write code in the style of its neighbors, then run `uv run smelt check --changed`
and repair new findings. `uv run smelt explain <rule>` explains one.
Before committing, run every check, also when an earlier one fails:

```bash
uv run smelt policy check --active
uv run ruff check --no-fix --no-fix-only
uv run ruff format --check
uv run smelt check
```

- Model provider interfaces with `ABC` and `@abstractmethod`, not `Protocol`. Keep the
  ports in `vocalbin/ports.py`; providers implement them in `voice.py` and
  `transcriber.py`.
- Load credentials with `pydantic-settings` in `credentials.py` beside the provider's
  connection, or in `config.py` if it has no remote credentials, as in `vocalbin/piper/`.
- Declare `__all__` only in `__init__.py`.
- Do not write comments. Docstrings belong only on ports and other ABCs, where they
  state the contract. Put a non-obvious reason into a name, a test name, or
  "Provider behavior the code relies on" in `docs/contributing/development.md`.
- Keep the reason in `# smelt: ignore[...]` and `# noqa: ... --`; it states a fact
  about the code.
