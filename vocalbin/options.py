from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


def change_voice[ConfigT: BaseModel](
    config: ConfigT, voice: str | None, changes: Mapping[str, Any]
) -> ConfigT:
    chosen_voice = {} if voice is None else {"voice": voice}
    return change(config, {**changes, **chosen_voice})


def change[ConfigT: BaseModel](config: ConfigT, changes: Mapping[str, Any]) -> ConfigT:
    chosen = {name: getattr(config, name) for name in config.model_fields_set}
    return type(config).model_validate({**chosen, **changes})


def derive[HandleT](handle: HandleT, attributes: Mapping[str, Any]) -> HandleT:
    derived = copy(handle)
    for name, value in attributes.items():
        setattr(derived, name, value)
    return derived


@dataclass(frozen=True, slots=True)
class ListeningOptions[RecordingT: BaseModel, LiveT: BaseModel]:
    provider: str
    recording_type: type[RecordingT]
    live_type: type[LiveT]

    def validated[OptionsT: Mapping[str, object]](self, options: OptionsT) -> OptionsT:
        copied = deepcopy(options)
        try:
            self.for_recording(copied)
        except ValueError as recording_error:
            try:
                self.for_live_audio(copied)
            except ValueError as live_error:
                is_meant_for_live_audio = _unusable(
                    self.recording_type, copied
                ) and not _unusable(self.live_type, copied)
                error = live_error if is_meant_for_live_audio else recording_error
                raise error from None
        return copied

    def for_recording(self, options: Mapping[str, Any]) -> RecordingT:
        return self._configure(self.recording_type, options, purpose="a recording")

    def for_live_audio(self, options: Mapping[str, Any]) -> LiveT:
        return self._configure(self.live_type, options, purpose="live audio")

    def _configure[ConfigT: BaseModel](
        self, config_type: type[ConfigT], options: Mapping[str, Any], *, purpose: str
    ) -> ConfigT:
        if unusable := _unusable(config_type, options):
            raise ValueError(
                f"{self.provider} cannot use {', '.join(unusable)} with {purpose}"
            )
        return config_type.model_validate(options)


def _unusable(
    config_type: type[BaseModel], options: Mapping[str, Any]
) -> Sequence[str]:
    return sorted(options.keys() - config_type.model_fields.keys())
