from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from local_voice_ai import latency
from local_voice_ai.latency import LatencyTracker, latency_report
from local_voice_ai.low_latency_tts import LowLatencySentenceTokenizer
from local_voice_ai.providers.nemo_speech import _realtime_url
from local_voice_ai.services.kokoro import server as kokoro


def test_realtime_url_replaces_openai_v1_suffix() -> None:
    assert _realtime_url("http://stt:8000/v1") == "ws://stt:8000/v1/realtime"
    assert _realtime_url("https://localhost:8000") == "wss://localhost:8000/v1/realtime"


def test_tokenizer_releases_clause_before_full_sentence() -> None:
    tokenizer = LowLatencySentenceTokenizer(min_chars=20, max_chars=48)
    chunks = tokenizer.tokenize(
        "The answer is forty two, and here is the longer explanation that follows."
    )
    assert chunks[0] == "The answer is forty two,"
    assert all(len(chunk) <= 48 for chunk in chunks[:-1])


@pytest.mark.asyncio
async def test_streaming_tokenizer_releases_during_generation() -> None:
    stream = LowLatencySentenceTokenizer(min_chars=20, max_chars=48).stream()
    stream.push_text("This is enough text to release, but generation is still running")
    first = await stream.__anext__()
    assert first.token == "This is enough text to release,"
    await stream.aclose()


def test_kokoro_pcm_is_incremental(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def pipeline(text: str, *, voice: str, speed: float):
        calls.append(text)
        yield None, None, np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        yield None, None, np.array([0.5], dtype=np.float32)

    monkeypatch.setattr(kokoro, "_pipeline", pipeline)
    chunks = list(kokoro._stream_pcm("hello", "af_nova", 1.0))
    assert calls == ["hello"]
    assert len(chunks) == 2
    assert len(chunks[0]) == 6  # three signed 16-bit samples


class _FakeSession:
    def __init__(self) -> None:
        self.handlers = {}

    def on(self, name, callback):
        self.handlers[name] = callback


def test_latency_tracker_records_acceptance(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_path = tmp_path / "latency.jsonl"
    tracker = LatencyTracker(path=str(log_path), target_ms=500, vad_min_silence_ms=0)
    session = _FakeSession()
    tracker.attach(session)
    monkeypatch.setattr(latency.uuid, "uuid4", lambda: SimpleNamespace(hex="abc123000000"))

    session.handlers["user_state_changed"](
        SimpleNamespace(old_state="listening", new_state="speaking", created_at=10.0)
    )
    session.handlers["user_state_changed"](
        SimpleNamespace(old_state="speaking", new_state="listening", created_at=11.0)
    )
    session.handlers["agent_state_changed"](
        SimpleNamespace(old_state="thinking", new_state="speaking", created_at=11.42)
    )

    row = json.loads(log_path.read_text().strip())
    assert row["speech_end_to_first_audio_ms"] == 420.0
    assert row["target_met"] is True
    report = latency_report(str(log_path), target_ms=500)
    assert report["p95_ms"] == 420.0
    assert report["acceptance_met"] is True


def test_latency_report_before_first_turn(tmp_path) -> None:
    assert latency_report(str(tmp_path / "missing.jsonl")) == {"turns": 0, "target_ms": 500}
