# ElevenLabs

Included in the base installation. Reads `ELEVENLABS_API_KEY`. Choose a voice ID
available to your ElevenLabs account.

```python
from vocalbin.elevenlabs import Client


async def round_trip(voice_id: str) -> str:
    async with Client() as client:
        speech = await client.tts(voice_id=voice_id).generate("Hello from vocalbin")
        transcript = await client.stt().transcribe(speech.data, filename="speech.mp3")
    return transcript.text
```

Audio defaults to MP3 at 44.1 kHz and 128 kbps; `OutputFormat` lists the
common formats and any other ElevenLabs format string is forwarded as is, like
future model IDs. `tts.stream(text)` yields audio as it arrives. Scribe v2
accepts encoded audio as bytes or a path.

## Models and formats

Any text-to-speech model and output format of the account (default
`eleven_multilingual_v2`, `mp3_44100_128`), and Scribe (`scribe_v2`) for
transcription.
