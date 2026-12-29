from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import ctranslate2
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel

from app.config import Settings
from app.schemas.transcription import TranscriptSegment, WordTimestamp
from app.services.media import decode_media_to_float32

logger = logging.getLogger(__name__)


def resolve_device_and_compute(settings: Settings) -> tuple[str, str]:
    """Resolve device and compute type with automatic CUDA detection."""
    has_cuda = ctranslate2.get_cuda_device_count() > 0
    if settings.whisper_device == "auto":
        device = "cuda" if has_cuda else "cpu"
    else:
        device = settings.whisper_device

    if settings.whisper_compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        compute_type = settings.whisper_compute_type

    return device, compute_type


class ASREngine:
    """Thread-safe lazy/startup wrapper around faster-whisper with GPU batching."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device, self.compute_type = resolve_device_and_compute(settings)
        self._model: WhisperModel | None = None
        self._batched: BatchedInferencePipeline | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        logger.info(
            "Loading WhisperModel(model=%s, device=%s, compute_type=%s)",
            self.settings.whisper_model,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(
            self.settings.whisper_model,
            device=self.device,
            compute_type=self.compute_type,
        )
        if self.device == "cuda" and self.settings.whisper_batch_size > 1:
            self._batched = BatchedInferencePipeline(model=self._model)
            logger.info("Enabled GPU BatchedInferencePipeline (batch_size=%d)", self.settings.whisper_batch_size)

    def _ensure_loaded(self) -> WhisperModel:
        if self._model is None:
            self.load()
        assert self._model is not None
        return self._model

    def transcribe_file(
        self,
        audio_path: Path | str,
        *,
        task: Literal["transcribe", "translate"] | None = None,
        language: str | None = None,
        word_timestamps: bool = True,
    ) -> dict:
        """Transcribe or translate an audio file and return text, language metadata, and segments."""
        model = self._ensure_loaded()
        chosen_task = task or self.settings.default_task
        vad_params = {"min_silence_duration_ms": self.settings.live_silence_ms}
        # Decode audio via PyAV ourselves to avoid faster-whisper's av.open(..., metadata_errors=...) mismatch on PyAV 19+
        audio_array = decode_media_to_float32(Path(audio_path), sample_rate=16000)

        if self._batched is not None:
            segments_iter, info = self._batched.transcribe(
                audio_array,
                batch_size=self.settings.whisper_batch_size,
                task=chosen_task,
                language=language,
                beam_size=self.settings.whisper_beam_size,
                word_timestamps=word_timestamps,
                vad_filter=True,
                vad_parameters=vad_params,
            )
        else:
            segments_iter, info = model.transcribe(
                audio_array,
                task=chosen_task,
                language=language,
                beam_size=self.settings.whisper_beam_size,
                word_timestamps=word_timestamps,
                vad_filter=True,
                vad_parameters=vad_params,
            )

        segments: list[TranscriptSegment] = []
        text_parts: list[str] = []
        for idx, seg in enumerate(segments_iter):
            clean_text = seg.text.strip()
            if not clean_text:
                continue
            words = [
                WordTimestamp(
                    word=w.word,
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                    probability=round(float(w.probability), 4) if w.probability is not None else None,
                )
                for w in (seg.words or [])
            ]
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=clean_text,
                    words=words,
                )
            )
            text_parts.append(clean_text)

        return {
            "text": " ".join(text_parts),
            "task": chosen_task,
            "language": getattr(info, "language", None),
            "language_probability": (
                round(float(info.language_probability), 4)
                if getattr(info, "language_probability", None) is not None
                else None
            ),
            "duration": (
                round(float(info.duration), 3)
                if getattr(info, "duration", None) is not None
                else None
            ),
            "device": self.device,
            "segments": segments,
        }

    def transcribe_pcm(
        self,
        audio_float32: np.ndarray,
        *,
        task: Literal["transcribe", "translate"] | None = None,
        language: str | None = None,
    ) -> dict:
        """Transcribe a float32 16 kHz mono numpy array directly (used by live WebSocket streaming)."""
        model = self._ensure_loaded()
        chosen_task = task or self.settings.default_task
        segments_iter, info = model.transcribe(
            audio_float32,
            task=chosen_task,
            language=language,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        segments: list[TranscriptSegment] = []
        text_parts: list[str] = []
        for idx, seg in enumerate(segments_iter):
            clean = seg.text.strip()
            if not clean:
                continue
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=clean,
                )
            )
            text_parts.append(clean)

        return {
            "text": " ".join(text_parts),
            "task": chosen_task,
            "language": getattr(info, "language", None),
            "language_probability": (
                round(float(info.language_probability), 4)
                if getattr(info, "language_probability", None) is not None
                else None
            ),
            "segments": segments,
        }
