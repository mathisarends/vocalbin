# ElevenLabs

Included in the base installation. Reads `ELEVENLABS_API_KEY`.

```python
from vocalbin import elevenlabs


async def round_trip(voice_id: str) -> str:
    async with (
        elevenlabs.Voice(voice_id) as voice,
        elevenlabs.Transcriber(language="en") as transcriber,
    ):
        audio = await voice.speak("Hello from vocalbin")
        return (await transcriber.listen(audio)).text
```

## Voice

Pass the ID of a voice that is available to your ElevenLabs account.

| Option | Values |
| --- | --- |
| `model` | any model of the account; default `eleven_multilingual_v2` |
| `format` | PCM (default), µ-law, A-law, WAV, MP3 or Opus |

MP3 defaults to 44.1 kHz and Opus to 48 kHz, both at 128 kbit/s. Set `sample_rate` and
`bit_rate` on the `AudioFormat` for others; ElevenLabs refuses combinations it does
not offer or that your plan does not include.

`speak()` collects text chunks and speaks once the text is complete.

## Transcriber

Scribe (`scribe_v2`) transcribes recordings, given as a `Path` or an `Audio`. The
options are `model` and `language`, a code with two or three letters. ElevenLabs
detects the language without it. Live audio is not supported.
