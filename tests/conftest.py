from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas.transcription import TranscriptSegment, WordTimestamp
from app.services.job_manager import JobManager, ServiceContainer
from app.services.llm_postprocess import LLMPostProcessor
from app.services.rag import TranscriptRAGService
from app.services.vad import VoiceActivityDetector


class FakeASREngine:
    device = "cpu"
    compute_type = "int8"

    def load(self) -> None:
        return None

    def transcribe_file(self, audio_path, *, task="transcribe", language=None, word_timestamps=True) -> dict:
        segments = [
            TranscriptSegment(
                id=0,
                start=0.0,
                end=1.8,
                text="We need to schedule the GPU deployment tomorrow.",
                words=[
                    WordTimestamp(word="We", start=0.0, end=0.2, probability=0.98),
                    WordTimestamp(word="schedule", start=0.6, end=1.1, probability=0.95),
                ]
                if word_timestamps
                else [],
            ),
            TranscriptSegment(
                id=1,
                start=1.9,
                end=3.5,
                text="Speaker two will verify the Redis queue.",
                words=[],
            ),
        ]
        return {
            "text": " ".join(s.text for s in segments),
            "task": task or "transcribe",
            "language": language or "en",
            "language_probability": 0.99,
            "duration": 3.5,
            "device": "cpu",
            "segments": segments,
        }

    def transcribe_pcm(self, audio_float32: np.ndarray, *, task="transcribe", language=None) -> dict:
        return {
            "text": "Live chunk transcribed",
            "task": task or "transcribe",
            "language": language or "en",
            "language_probability": 0.97,
            "segments": [TranscriptSegment(id=0, start=0.0, end=1.0, text="Live chunk transcribed")],
        }


class FakeDiarizer:
    def assign_speakers(self, audio_path, segments, device="cpu"):
        for idx, seg in enumerate(segments):
            seg.speaker = f"SPEAKER_0{idx % 2}"
        return segments


def make_wav_bytes(duration_sec: float = 0.5, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    pcm = (np.sin(2 * np.pi * freq_hz * t) * 12000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch):
    settings = Settings(
        temp_dir=tmp_path / "temp",
        data_dir=tmp_path / "data",
        preload_model_on_startup=False,
        llm_base_url="http://127.0.0.1:9/v1",
        llm_timeout_seconds=0.2,
    )
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    app = create_app()
    services = ServiceContainer(
        settings=settings,
        asr=FakeASREngine(),  # type: ignore[arg-type]
        diarizer=FakeDiarizer(),  # type: ignore[arg-type]
        llm=LLMPostProcessor(settings),
        rag=TranscriptRAGService(settings),
    )
    job_manager = JobManager(services=services)
    with TestClient(app) as client:
        app.state.services = services
        app.state.job_manager = job_manager
        app.state.vad = VoiceActivityDetector(sample_rate=16000)
        yield client
