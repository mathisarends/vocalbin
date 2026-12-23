from typing import Annotated

from pydantic import AfterValidator


def _must_not_be_blank(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("languages and keyterms must not be blank")
    return normalized


type Language = Annotated[str, AfterValidator(_must_not_be_blank)]
type Keyterms = tuple[Annotated[str, AfterValidator(_must_not_be_blank)], ...]
