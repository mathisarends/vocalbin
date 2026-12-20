# Repository conventions

Use `uv run smelt context <path> --guide` for the rules that apply to a module.
Run `uv run smelt check --strict-coverage --fail-on warning` before committing.

- Name modules and packages without a leading underscore. Python special
  modules such as `__init__.py` and `__main__.py` keep their standard names.
- Use absolute imports everywhere, including package re-exports in `__init__.py`.
- Model provider interfaces with `ABC` and `@abstractmethod`, not `Protocol`.
- Keep provider ports beside the models they describe: speech ports in
  `vocalbin/ports.py`, realtime ports in `vocalbin/openai/realtime/ports.py`.
- Keep the realtime package self-contained: it must not import
  any other `vocalbin` module except `vocalbin/openai/credentials.py`.
- Keep credential loading beside each provider's client (e.g.
  `vocalbin/openai/credentials.py`, `vocalbin/cartesia/credentials.py`) and use
  `pydantic-settings`. Providers with no remote credentials (e.g. the local
  `vocalbin/piper/config.py`) follow the same beside-the-client,
  `pydantic-settings` pattern but are named `config.py`, not `credentials.py`.
- Declare `__all__` only in `__init__.py`; regular modules must not repeat their
  public names in a trailing `__all__`.
- Do not write comments. Docstrings belong only on ports and other ABCs, where they
  state the contract. Put a non-obvious reason into a name, a test name, or
  "Provider behavior the code relies on" in `docs/contributing/development.md`.
- Keep the reason in `# smelt: ignore[...]` and `# noqa: ... --`; it states a fact
  about the code.
