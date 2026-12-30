"""Tests for SmallestEvaluator (Smallest.ai Pulse pre-recorded STT)."""

from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from scripts.eval.evaluators.asr import SmallestEvaluator

pytestmark = pytest.mark.usefixtures("no_retry_backoff")


def _response(status: int, payload: dict[str, str] | None = None) -> httpx.Response:
    """An httpx response with `status` and `payload` as its JSON body."""
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "https://test"))


@pytest.fixture
def audio() -> dict[str, object]:
    """Provide one second of 16 kHz silence as a dataset audio dict."""
    return {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000}


class TestSmallestEvaluator:
    """Requests send WAV with auth, retry 429/5xx only, and reject non-success payloads."""

    def test_returns_transcription_and_sends_wav(
        self, monkeypatch: pytest.MonkeyPatch, audio: dict[str, object]
    ) -> None:
        post = MagicMock(return_value=_response(200, {"status": "success", "transcription": "hi"}))
        monkeypatch.setattr("httpx.post", post)

        text, elapsed, confidence = SmallestEvaluator(api_key="sk").transcribe(audio)

        assert (text, confidence) == ("hi", None)
        assert elapsed >= 0
        request = post.call_args.kwargs
        assert request["params"] == {"model": "pulse", "language": "en"}
        assert request["headers"] == {"Authorization": "Bearer sk", "Content-Type": "audio/wav"}
        assert request["content"][:4] == b"RIFF"

    def test_retries_rate_limit(
        self, monkeypatch: pytest.MonkeyPatch, audio: dict[str, object]
    ) -> None:
        ok = _response(200, {"status": "success", "transcription": "ok"})
        post = MagicMock(side_effect=[_response(429), _response(503), ok])
        monkeypatch.setattr("httpx.post", post)

        text, _, _ = SmallestEvaluator(api_key="sk").transcribe(audio)

        assert text == "ok"
        assert post.call_count == 3

    def test_client_error_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch, audio: dict[str, object]
    ) -> None:
        post = MagicMock(return_value=_response(401))
        monkeypatch.setattr("httpx.post", post)

        with pytest.raises(httpx.HTTPStatusError, match="401"):
            SmallestEvaluator(api_key="sk").transcribe(audio)
        assert post.call_count == 1

    def test_non_success_payload_raises(
        self, monkeypatch: pytest.MonkeyPatch, audio: dict[str, object]
    ) -> None:
        post = MagicMock(return_value=_response(200, {"status": "error", "message": "bad"}))
        monkeypatch.setattr("httpx.post", post)

        with pytest.raises(RuntimeError, match="non-success"):
            SmallestEvaluator(api_key="sk").transcribe(audio)
