# Migrate to Deepgram Flux TTS

Upgrade the application dependency and set `DEEPGRAM_API_KEY` in the process
environment. If your application declares `deepgram-sdk` separately or passes
an `AsyncDeepgramClient` via `sdk_client=`, use `deepgram-sdk>=7.19,<8`.

```bash
uv add 'vocalbin[deepgram]>=0.10.0'
```

## Choose a voice

Pass the voice ID as `model=` on `deepgram.Client.tts()`. Flux voice IDs are
strings. `TextToSpeechModel` contains Aura 2 IDs. Use one of these Flux IDs to
try the integration, then audition voices using your application's text.
[Deepgram voice catalog](https://developers.deepgram.com/docs/flux-tts/voices)

| Language | Voices to try |
| --- | --- |
| English | `flux-haley-en`, `flux-jordan-en` |
| German | `flux-janine-de`, `flux-benjamin-de` |
| Spanish | `flux-carmen-es`, `flux-alfredo-es` |

### From Deepgram Aura

Change the model ID where your app creates the TTS handle. If your app stores
the ID in a settings file or environment variable, update it there.
`aura-2-thalia-en` is the default when `model=` is omitted.

```diff
-tts = client.tts(model="aura-2-thalia-en")
+tts = client.tts(model="flux-haley-en")
```

### From another TTS provider

Create the handle with `vocalbin.deepgram.Client` and pass it to the code that
consumes `vocalbin.TextToSpeech` or `vocalbin.IncrementalTextToSpeech`. Set
provider-specific options where you create the handle. For example, replace
the old voice setting with Deepgram's `model=` and select Deepgram's `encoding`
and `sample_rate` for your playback pipeline.

```python
from pathlib import Path

from vocalbin.deepgram import Client


async def write_greeting() -> None:
    async with Client() as client:
        tts = client.tts(model="flux-janine-de", speed=0.95)
        audio = await tts.generate("Guten Tag! Wie kann ich Ihnen helfen?")
        Path("greeting.wav").write_bytes(audio.data)
```

## Stream audio and handle interruptions

Flux streaming yields headerless audio. Configure the player from
`speech.format` before writing the first chunk. `linear16` defaults to 24 kHz
and also supports 44.1 kHz with Flux. `connect()` warms a socket for that
handle's voice and audio options.

```python
async def play_reply(client, phrases, player):
    tts = client.tts(model="flux-haley-en", sample_rate=24_000)
    await tts.connect()
    async with tts.stream(phrases) as speech:
        player.open(speech.format)
        async for chunk in speech:
            await player.write(chunk)
```

`phrases` can be a string or an async iterable of text chunks. Keep spaces
between successive phrases. Start with `flush_on=FlushMode.END` for one response per
Flux turn. Each flush ends the current turn, and audio can arrive before that
flush. With `session()`, `flush()` lets your app end a turn and `finish()` ends
text input. [Deepgram WebSocket migration guide](https://developers.deepgram.com/docs/flux-tts/migrating)

On barge-in, stop playback, discard buffered audio in the player, and call
`speech.cancel()`. When Flux synthesis is still active, vocalbin sends
`Interrupt` before closing the socket.

Flux supports `speed` from `0.5` to `1.5` in `0.05` steps, beta `expressivity`
from `-2` to `2`, and `normalize_volume=False` to opt out of Deepgram's default
loudness normalization. Use a fresh handle or reset these options to `None`
when switching a Flux handle to Aura. Reset `sample_rate` too if the Flux
handle uses 44.1 kHz.
