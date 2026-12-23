# Migrate to Deepgram Flux TTS

Flux is Deepgram's conversational family of voices. It needs `vocalbin[deepgram]` and
`DEEPGRAM_API_KEY`. If your application declares `deepgram-sdk` separately or passes
an `AsyncDeepgramClient` as `sdk=`, use `deepgram-sdk>=7.19,<8`.

## Choose a voice

Pass a Flux voice ID to `deepgram.Voice`. Try one of these, then audition voices from
the [Deepgram voice catalog](https://developers.deepgram.com/docs/flux-tts/voices)
with your application's text.

| Language | Voices to try |
| --- | --- |
| English | `flux-haley-en`, `flux-jordan-en` |
| German | `flux-janine-de`, `flux-benjamin-de` |
| Spanish | `flux-carmen-es`, `flux-alfredo-es` |

Coming from Aura, only the ID changes:

```diff
-voice = deepgram.Voice("aura-2-thalia-en")
+voice = deepgram.Voice("flux-haley-en")
```

Coming from another provider, replace the place that creates the voice. Code that
depends on `vocalbin.Voice` stays as it is.

## What Flux adds

```python
from vocalbin import deepgram


async def write_greeting() -> None:
    async with deepgram.Voice("flux-janine-de", speed=0.95) as voice:
        audio = await voice.speak("Guten Tag! Wie kann ich Ihnen helfen?")
        audio.save("greeting.wav")
```

- `speed` from `0.5` to `1.5` in `0.05` steps
- `expressivity` from `-2` to `2` (beta)
- `normalize_volume=False` opts out of Deepgram's loudness normalization
- PCM also at 44.1 kHz: `format=AudioFormat(Encoding.PCM_S16LE, 44_100)`

Aura rejects these options. Reset them to `None` when you derive an Aura voice from a
Flux voice, and the format too if it uses 44.1 kHz.

## Stream audio and handle interruptions

```python
async def play_reply(voice, answer, player):
    await voice.warm_up()
    async with voice.speak(answer) as speech:
        player.open(speech.format)
        async for chunk in speech:
            await player.write(chunk)
```

`answer` can be a string or an async iterable of text chunks. Flux decides itself when
it has enough text to start speaking; one call to `speak()` is one Flux turn.

On barge-in, stop playback, discard buffered audio in the player, and call
`speech.cancel()`. When Flux is still speaking, vocalbin sends `Interrupt` before
closing the socket.
