from __future__ import annotations

import logging
from pathlib import Path

from app.config import Settings
from app.schemas.transcription import TranscriptSegment

logger = logging.getLogger(__name__)


class DiarizationService:
    """GPU speaker diarization using WhisperX / Pyannote when installed & configured."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline = None

    def _load_pipeline(self, device: str):
        if self._pipeline is not None:
            return self._pipeline
        if not self.settings.hf_token:
            raise RuntimeError("HF_TOKEN is required for pyannote speaker diarization")

        # Prefer whisperx DiarizationPipeline; fall back to pyannote.audio directly
        try:
            from whisperx.diarize import DiarizationPipeline

            self._pipeline = DiarizationPipeline(use_auth_token=self.settings.hf_token, device=device)
            return self._pipeline
        except ImportError:
            from pyannote.audio import Pipeline
            import torch

            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.settings.hf_token,
            )
            if device == "cuda" and torch.cuda.is_available():
                pipeline.to(torch.device("cuda"))
            self._pipeline = pipeline
            return self._pipeline

    def assign_speakers(
        self,
        audio_path: Path | str,
        segments: list[TranscriptSegment],
        device: str = "cpu",
    ) -> list[TranscriptSegment]:
        """Annotate segments with speaker IDs; degrades gracefully if diarization extras are absent."""
        if not segments:
            return segments
        try:
            pipeline = self._load_pipeline(device)
            diarization = pipeline(str(audio_path))
        except Exception as exc:
            logger.warning("Speaker diarization skipped (%s)", exc)
            return segments

        # Extract (start, end, speaker) spans from either whisperx DataFrame or pyannote Annotation
        spans: list[tuple[float, float, str]] = []
        if hasattr(diarization, "iterrows"):
            for _, row in diarization.iterrows():
                spans.append((float(row["start"]), float(row["end"]), str(row["speaker"])))
        elif hasattr(diarization, "itertracks"):
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                spans.append((float(turn.start), float(turn.end), str(speaker)))

        if not spans:
            return segments

        for seg in segments:
            best_speaker: str | None = None
            best_overlap = 0.0
            for sp_start, sp_end, speaker in spans:
                overlap = max(0.0, min(seg.end, sp_end) - max(seg.start, sp_start))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = speaker
            seg.speaker = best_speaker

        return segments
