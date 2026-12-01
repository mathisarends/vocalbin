from collections.abc import Mapping
from copy import copy, deepcopy
from typing import Any, Self

from pydantic import BaseModel


class OptionsHandle[ClientT, ConfigT: BaseModel]:
    """An immutable set of validated options bound to a provider client.

    Only the explicitly passed options are kept, so a per-call override or a
    derived handle inherits them and re-applies the provider defaults for the rest.
    """

    def __init__(
        self,
        client: ClientT,
        config_type: type[ConfigT],
        options: Mapping[str, Any],
    ) -> None:
        self._client = client
        self._config_type = config_type
        self._options = deepcopy(dict(options))
        self._config = config_type(**self._options)

    @property
    def options(self) -> ConfigT:
        return self._config.model_copy(deep=True)

    def _resolve(self, overrides: Mapping[str, Any]) -> ConfigT:
        if not overrides:
            return self._config
        return self._config_type(**{**self._options, **overrides})

    def _derive(self, overrides: Mapping[str, Any]) -> Self:
        derived = copy(self)
        derived._options = {**self._options, **deepcopy(dict(overrides))}
        derived._config = self._config_type(**derived._options)
        return derived
