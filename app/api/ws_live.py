from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Literal

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.job_manager import ServiceContainer
from app.services.media import decode_audio_bytes_to_float32
from app.services.vad import VoiceActivityDetector

logger = logging.getLogger(__name__)
router = APIRouter(tags=["live-streaming"])


@router.websocket("/live-transcription")
async def live_transcription_ws(websocket: WebSocket) -> None:
    """Real-time Silero VAD + chunked Faster-Whisper WebSocket stream.

    Accepts:
      - Binary frames: raw 16 kHz mono 16-bit PCM audio bytes
      - JSON frames:
          {"type": "config", "task": "transcribe"|"translate", "language": null|"en"}
          {"type": "audio", "data": "<base64 PCM int16>"}
          {"type": "flush"}  -> force-transcribe current audio buffer
    """
    await websocket.accept()
    services: ServiceContainer = websocket.app.state.services
    vad: VoiceActivityDetector = websocket.app.state.vad
    settings = services.settings

    task: Literal["transcribe", "translate"] = settings.default_task
    language: str | None = None
    sample_rate = settings.live_sample_rate
    min_samples = int(settings.live_min_chunk_seconds * sample_rate)
    max_samples = int(settings.live_max_chunk_seconds * sample_rate)

    speech_buffer = np.array([], dtype=np.float32)
    silence_chunks = 0

    await websocket.send_json(
        {
            "type": "ready",
            "vadBackend": vad.backend,
            "device": services.asr.device,
            "sampleRate": sample_rate,
            "task": task,
        }
    )

    async def emit_transcription(audio_arr: np.ndarray, *, event_type: str) -> None:
        if audio_arr.size == 0:
            return
        result = await asyncio.to_thread(
            services.asr.transcribe_pcm,
            audio_arr,
            task=task,
            language=language,
        )
        if result["text"]:
            await websocket.send_json(
                {
                    "type": event_type,
                    "text": result["text"],
                    "task": result["task"],
                    "language": result["language"],
                    "languageProbability": result["language_probability"],
                    "segments": [s.model_dump() for s in result["segments"]],
                }
            )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            raw_bytes: bytes | None = message.get("bytes")
            text_payload: str | None = message.get("text")

            if text_payload is not None:
                try:
                    data = json.loads(text_payload)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON message"})
                    continue

                msg_type = data.get("type")
                if msg_type == "config":
                    if data.get("task") in ("transcribe", "translate"):
                        task = data["task"]
                    if "language" in data:
                        language = data["language"] or None
                    await websocket.send_json({"type": "configured", "task": task, "language": language})
                    continue
                if msg_type == "flush":
                    await emit_transcription(speech_buffer, event_type="final")
                    speech_buffer = np.array([], dtype=np.float32)
                    silence_chunks = 0
                    continue
                if msg_type == "audio" and data.get("data"):
                    raw_bytes = base64.b64decode(data["data"])
                else:
                    continue

            if raw_bytes:
                pcm = decode_audio_bytes_to_float32(raw_bytes, sample_rate=sample_rate)
                if pcm.size == 0:
                    continue

                has_speech = vad.is_speech(pcm)
                if has_speech:
                    speech_buffer = np.concatenate([speech_buffer, pcm])
                    silence_chunks = 0
                elif speech_buffer.size > 0:
                    silence_chunks += 1
                    speech_buffer = np.concatenate([speech_buffer, pcm])

                # Emit final segment on speech pause or max buffer limit
                if speech_buffer.size >= max_samples or (
                    silence_chunks >= 2 and speech_buffer.size >= min_samples
                ):
                    await emit_transcription(speech_buffer, event_type="final")
                    speech_buffer = np.array([], dtype=np.float32)
                    silence_chunks = 0

    except WebSocketDisconnect:
        logger.debug("Live transcription WebSocket disconnected")
    except Exception as exc:
        logger.exception("WebSocket streaming error: %s", exc)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
