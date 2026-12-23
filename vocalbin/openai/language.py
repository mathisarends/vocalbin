from typing import Annotated

from pydantic import AfterValidator, Field, JsonValue

from vocalbin.text import normalize_iso_639_1

type Language = Annotated[str, AfterValidator(normalize_iso_639_1)]
type Languages = Annotated[tuple[Language, ...], Field(min_length=1)]


def language_fields(
    language: str | tuple[str, ...] | None, *, model_takes_several: bool
) -> dict[str, JsonValue]:
    if language is None:
        return {}
    if isinstance(language, tuple):
        return {"languages": list(language)}
    return {"languages": [language]} if model_takes_several else {"language": language}
