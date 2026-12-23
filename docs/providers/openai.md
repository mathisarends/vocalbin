# OpenAI

Included in the base installation. Reads `OPENAI_API_KEY`. Live audio needs
`vocalbin[realtime]`.

vocalbin has no OpenAI voice. OpenAI
[shuts down](https://developers.openai.com/api/docs/deprecations) `gpt-4o-mini-tts`,
`tts-1` and `tts-1-hd` on 2027-01-06, and their successor speaks only through the
Realtime API.

## Transcriber

```python
from pathlib import Path

from vocalbin import openai


async def transcribe() -> str:
    async with openai.Transcriber(language="en", keyterms=["vocalbin"]) as transcriber:
        return (await transcriber.listen(Path("speech.mp3"))).text
```

The same transcriber listens to recordings and to live audio. The default model for
both is `gpt-transcribe`.

| Option | Applies to |
| --- | --- |
| `model`, `language`, `prompt`, `keyterms` | both |
| `response_format`, `temperature`, `timestamp_granularities`, `include`, `chunking_strategy`, `extra_body` | recordings |
| `turn_detection`, `delay`, `noise_reduction`, `include_logprobs` | live audio |

Options are validated per model. `gpt-transcribe` and `gpt-live-transcribe` take
several languages and `keyterms`. `timestamp_granularities` require `whisper-1` with
`verbose_json`, and `include=["logprobs"]` requires `gpt-4o-transcribe` or
`gpt-4o-mini-transcribe` with `json`.

### Recordings

Models: `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`,
`gpt-4o-transcribe-diarize` and `whisper-1`. OpenAI has announced the end of the
`gpt-4o` models and `whisper-1` for 2027-02-26.

`Transcript.raw` is a `dict` for JSON-like formats and a `str` for `text`, `srt` and
`vtt`. A `Path` is uploaded in bounded chunks, with file reads on a worker thread. A
retry uploads the file again, so keep it unchanged until the request completes.

### Live audio

```python
from vocalbin import LiveAudio, events, openai


async def follow(microphone: LiveAudio) -> None:
    turn_detection = openai.SemanticVad(eagerness="high")
    async with (
        openai.Transcriber(turn_detection=turn_detection) as transcriber,
        transcriber.listen(microphone) as turns,
    ):
        async for event in turns:
            if isinstance(event, events.TurnEnd):
                print(event.transcript)
```

- `SemanticVad` ends a turn when the sentence sounds finished. It is the default, with
  `medium` eagerness; `low`, `high` and `auto` are the alternatives.
- `ServerVad` ends a turn after silence and accepts `threshold`, `prefix_padding_ms`
  and `silence_duration_ms`.
- `gpt-realtime-whisper` and `gpt-live-transcribe` have no turn detection. End a turn
  by hand with `await turns.end_turn()`, for example when a push-to-talk button is
  released. They accept `delay` from `minimal` to `xhigh`.

Live audio is mono `pcm_s16le`. vocalbin resamples it to the 24 kHz that OpenAI
expects. `noise_reduction` is `far_field` by default; use `near_field` for a headset or
`None` for clean audio. `openai.events.TurnEnd` adds `logprobs` and `usage`.

See OpenAI's
[Realtime transcription guide](https://developers.openai.com/api/docs/guides/realtime-transcription)
for the differences between the models.
