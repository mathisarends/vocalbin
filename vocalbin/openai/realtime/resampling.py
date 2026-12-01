from vocalbin.openai.realtime.models import PCM_SAMPLE_RATE


class _MicrophoneResampler:
    def __init__(self, sample_rate: int) -> None:
        try:
            import numpy
            import soxr
        except ImportError as exc:
            raise ImportError(
                "Microphone resampling requires the 'audio' extra: "
                "pip install 'vocalbin[audio]'"
            ) from exc

        self._numpy = numpy
        # SoXR's low-quality filter is bandlimited and keeps live buffering small.
        self._stream = soxr.ResampleStream(
            sample_rate, PCM_SAMPLE_RATE, 1, dtype="int16", quality="LQ"
        )

    def convert(self, chunk: bytes) -> bytes:
        return self._convert(chunk, last=False)

    def drain(self) -> bytes:
        audio = self._convert(b"", last=True)
        self._stream.clear()
        return audio

    def _convert(self, chunk: bytes, *, last: bool) -> bytes:
        samples = self._numpy.frombuffer(chunk, dtype=self._numpy.int16)
        audio = self._stream.resample_chunk(samples, last=last)
        return audio.astype("<i2", copy=False).tobytes()
