import asyncio
import io
import threading
from collections.abc import Iterator
from email import policy
from email.parser import BytesParser
from pathlib import Path

import httpx2
import pytest
from openai import AsyncOpenAI

from vocalbin.openai import Transcriber


async def test_missing_and_invalid_paths_are_rejected(tmp_path: Path) -> None:
    async with Transcriber(api_key="local") as transcriber:
        with pytest.raises(ValueError, match="does not exist"):
            await transcriber.listen(tmp_path / "missing.wav")
        with pytest.raises(ValueError, match="not a file"):
            await transcriber.listen(tmp_path)


async def test_openai_path_upload_streams_and_rewinds_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = bytes(range(256)) * 1025
    path = tmp_path / "recording.wav"
    path.write_bytes(audio)
    loop_thread = threading.get_ident()
    reads: list[int] = []
    files: list[io.BufferedReader] = []
    attempts = 0

    class AudioFile(io.BufferedReader):
        def read(self, size: int = -1) -> bytes:
            assert threading.get_ident() != loop_thread
            assert 0 < size <= 64 * 1024
            data = super().read(size)
            reads.append(len(data))
            return data

    def open_file(path: Path, mode: str) -> AudioFile:
        assert threading.get_ident() != loop_thread
        file = AudioFile(io.FileIO(path, mode))
        files.append(file)
        return file

    class RetryTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx2.Request
        ) -> httpx2.Response:
            nonlocal attempts
            attempts += 1
            assert request.url.path == "/custom/audio/transcriptions"
            assert request.headers["authorization"] == "Bearer local"
            assert request.headers["x-test"] == "preserved"
            assert "transfer-encoding" not in request.headers
            if attempts == 1:
                async for chunk in request.stream:
                    if reads:
                        assert chunk == audio[: 64 * 1024]
                        assert reads == [64 * 1024]
                        break
                return httpx2.Response(500, headers={"retry-after-ms": "1"})

            body = await request.aread()
            assert int(request.headers["content-length"]) == len(body)
            headers = f"Content-Type: {request.headers['content-type']}\r\n\r\n"
            multipart = BytesParser(policy=policy.default).parsebytes(
                headers.encode() + body
            )
            parts = list(multipart.iter_parts())
            uploaded = parts.pop()
            assert uploaded.get_filename() == "recording.wav"
            assert uploaded.get_payload(decode=True) == audio
            fields = [
                (
                    part.get_param("name", header="Content-Disposition"),
                    part.get_payload(),
                )
                for part in parts
            ]
            assert ("model", "whisper-1") in fields
            assert ("response_format", "verbose_json") in fields
            assert ("language", "fr") in fields
            assert ("timestamp_granularities[]", "word") in fields
            assert ("timestamp_granularities[]", "segment") in fields
            assert ("chunking_strategy[type]", "server_vad") in fields
            return httpx2.Response(200, json={"text": "hello", "duration": 1.0})

    async with httpx2.AsyncClient(transport=RetryTransport()) as http:
        client = AsyncOpenAI(
            api_key="local",
            base_url="https://example.invalid/custom/",
            default_headers={"x-test": "preserved"},
            http_client=http,
        )
        monkeypatch.setattr(Path, "open", open_file)
        transcriber = Transcriber(
            sdk=client,
            model="whisper-1",
            response_format="verbose_json",
            timestamp_granularities=[
                "word",
                "segment",
            ],
            language="de",
            chunking_strategy={"type": "server_vad"},
            extra_body={"language": "fr"},
        )
        response = await transcriber.listen(path)

    assert response.text == "hello"
    assert not isinstance(response.raw, str)
    assert response.raw["duration"] == 1.0
    assert attempts == 2
    assert sum(reads) == len(audio) + 64 * 1024
    assert len(files) == 1 and files[0].closed


async def test_openai_path_upload_keeps_plain_text_response(tmp_path: Path) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert b'name="response_format"\r\n\r\ntext\r\n' in request.content
        assert b'name="file"; filename="speech.wav"' in request.content
        return httpx2.Response(200, text="plain transcript")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        stt = Transcriber(sdk=AsyncOpenAI(api_key="local", http_client=http))
        result = await stt.with_options(response_format="text").listen(path)

    assert result.text == result.raw == "plain transcript"


class SlowFileOpen:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.files: list[io.FileIO] = []
        self.error: OSError | None = None

    def __call__(self, path: Path, mode: str) -> io.FileIO:
        self.entered.set()
        assert self.release.wait(timeout=5)
        if self.error is not None:
            raise self.error
        file = io.FileIO(path, mode)
        self.files.append(file)
        return file


@pytest.fixture
def slow_open(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowFileOpen]:
    opening = SlowFileOpen()
    monkeypatch.setattr(Path, "open", lambda path, mode: opening(path, mode))
    yield opening
    opening.release.set()


async def cancel_upload_while_opening(path: Path, opening: SlowFileOpen) -> None:
    async with Transcriber(api_key="local") as transcriber:
        task = asyncio.ensure_future(transcriber.listen(path))
        assert await asyncio.to_thread(opening.entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        opening.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)


@pytest.fixture
def speech_file(tmp_path: Path) -> Path:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")
    return path


async def test_openai_path_upload_closes_file_when_open_is_cancelled(
    speech_file: Path, slow_open: SlowFileOpen
) -> None:
    await cancel_upload_while_opening(speech_file, slow_open)

    assert len(slow_open.files) == 1 and slow_open.files[0].closed


async def test_openai_path_upload_stays_cancelled_when_the_late_open_fails(
    speech_file: Path, slow_open: SlowFileOpen
) -> None:
    slow_open.error = OSError("open failed")

    await cancel_upload_while_opening(speech_file, slow_open)

    assert slow_open.files == []


async def test_openai_path_upload_closes_file_when_send_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"audio")
    files: list[io.FileIO] = []
    sending = asyncio.Event()

    def open_file(path: Path, mode: str) -> io.FileIO:
        file = io.FileIO(path, mode)
        files.append(file)
        return file

    async def respond(request: httpx2.Request) -> httpx2.Response:
        assert b"audio" in request.content
        sending.set()
        await asyncio.Event().wait()
        raise AssertionError("Expected cancellation")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        stt = Transcriber(sdk=AsyncOpenAI(api_key="local", http_client=http))
        monkeypatch.setattr(Path, "open", open_file)
        task = asyncio.ensure_future(stt.listen(path))
        async with asyncio.timeout(5):
            await sending.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert len(files) == 1 and files[0].closed
