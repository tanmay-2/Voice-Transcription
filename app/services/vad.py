from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """Real-time VAD for WebSocket audio streaming.

    Uses Silero VAD (`silero-vad` + `torch`) when installed; otherwise falls back
    to an RMS energy gate so live streaming works cleanly without PyTorch locally.
    """

    def __init__(self, sample_rate: int = 16000, energy_threshold: float = 0.012) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self._silero_model = None
        self._torch = None
        self.backend = "rms-energy"
        self._try_load_silero()

    def _try_load_silero(self) -> None:
        try:
            import torch
            from silero_vad import load_silero_vad

            self._torch = torch
            self._silero_model = load_silero_vad()
            self.backend = "silero-vad"
            logger.info("Loaded Silero VAD for real-time WebSocket streaming")
        except Exception as exc:
            logger.info("Silero VAD package unavailable (%s); using RMS energy VAD fallback", exc)

    def is_speech(self, audio_float32: np.ndarray, threshold: float = 0.45) -> bool:
        """Return True if the audio window contains speech."""
        if audio_float32.size == 0:
            return False

        if self._silero_model is not None and self._torch is not None:
            # Silero VAD v5 expects 512-sample windows at 16 kHz
            window_size = 512 if self.sample_rate == 16000 else 256
            if audio_float32.size >= window_size:
                probs: list[float] = []
                with self._torch.no_grad():
                    for start in range(0, audio_float32.size - window_size + 1, window_size):
                        chunk = self._torch.from_numpy(audio_float32[start : start + window_size].copy())
                        prob = float(self._silero_model(chunk, self.sample_rate).item())
                        probs.append(prob)
                return max(probs, default=0.0) >= threshold

        rms = float(np.sqrt(np.mean(np.square(audio_float32))))
        return rms >= self.energy_threshold
