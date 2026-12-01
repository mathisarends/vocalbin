# OpenAI

Included in the base installation. Reads `OPENAI_API_KEY`.

```python
from pathlib import Path

from vocalbin.openai import Client, TextToSpeechFormat, TextToSpeechVoice


async def round_trip() -> str:
    async with Client() as client:
        tts = client.tts(
            voice=TextToSpeechVoice.MARIN,
            response_format=TextToSpeechFormat.MP3,
            instructions="Speak calmly and kindly.",
        )
        audio = await tts.generate("Hello from vocalbin!")

        stt = client.stt(language="en")
        transcript = await stt.transcribe(audio.data, filename="speech.mp3")
        from_file = await stt.transcribe(Path("speech.wav"))
    return transcript.text + from_file.text
```

`transcribe()` accepts bytes or a path; `filename` only sets the multipart
upload name for bytes. `Transcript.raw` is a `dict` for JSON-like formats and a
`str` for `text`, `srt` and `vtt`. Path inputs are streamed in bounded chunks,
with file reads on a worker thread. Retries rewind the file and upload it
again, so keep the source file unchanged until the request completes.

`tts.stream()` yields audio as it arrives without buffering the response.
Choose `TextToSpeechFormat.PCM` when the consumer accepts raw PCM; the stream
then reports 16-bit PCM at 24 kHz as its format.

Live transcription and translation are separate sessions, described in
[OpenAI realtime](../guides/realtime.md).

## Models and formats

**Text to speech**: `gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`; output formats `mp3`,
`opus`, `aac`, `flac`, `wav`, `pcm`. The legacy `tts-1` and `tts-1-hd` models
accept only the legacy voices and do not support `instructions`.

**Speech to text**: `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`,
`gpt-4o-transcribe-diarize`, `whisper-1`. Response formats and options are
validated per model. For example, `timestamp_granularities` require `whisper-1`
with `verbose_json`, and `include=["logprobs"]` requires `gpt-4o-transcribe` or
`gpt-4o-mini-transcribe` with `json`.
