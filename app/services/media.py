from __future__ import annotations

import os
import uuid
import wave
from pathlib import Path

import aiofiles
import av
import numpy as np
from fastapi import HTTPException, UploadFile, status

from app.config import Settings

VIDEO_EXTENSIONS = {"mp4", "mov", "mkv", "avi", "webm"}
AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac"}
CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks


def get_extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


def validate_upload_filename(filename: str | None, settings: Settings) -> str:
    """Validate uploaded filename and return its normalized lowercase extension."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename",
        )
    ext = get_extension(filename)
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {ext}. Allowed types: {list(settings.allowed_extensions)}",
        )
    return ext


async def save_upload_to_temp(upload: UploadFile, settings: Settings) -> tuple[Path, str]:
    """Stream an UploadFile to temp_dir while enforcing max upload size and non-empty check."""
    ext = validate_upload_filename(upload.filename, settings)
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    target_path = settings.temp_dir / f"{uuid.uuid4()}.{ext}"

    total_bytes = 0
    try:
        async with aiofiles.open(target_path, "wb") as out_file:
            while chunk := await upload.read(CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded file exceeds maximum allowed size of {settings.max_upload_mb} MB",
                    )
                await out_file.write(chunk)
    except Exception:
        target_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    return target_path, ext


def _decode_pcm16_mono(input_path: Path, sample_rate: int = 16000) -> bytes:
    """Decode any audio/video file via PyAV into raw 16-bit mono PCM bytes."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    pcm_chunks: list[bytes] = []

    with av.open(str(input_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in media file: {input_path.name}")

        stream = audio_streams[0]
        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                pcm_chunks.append(bytes(rf.planes[0]))

    for rf in resampler.resample(None):
        pcm_chunks.append(bytes(rf.planes[0]))

    return b"".join(pcm_chunks)


def decode_media_to_float32(input_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio/video file to normalized float32 [-1.0, 1.0] mono audio."""
    pcm_bytes = _decode_pcm16_mono(input_path, sample_rate=sample_rate)
    return decode_audio_bytes_to_float32(pcm_bytes, sample_rate=sample_rate)


def extract_wav_16k_mono(input_path: Path, output_path: Path | None = None) -> Path:
    """Decode any audio/video file via PyAV into a 16 kHz mono 16-bit PCM WAV file."""
    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_16k.wav")

    pcm_bytes = _decode_pcm16_mono(input_path, sample_rate=16000)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(16000)
        wav_file.writeframes(pcm_bytes)

    return output_path


def prepare_audio_for_asr(input_path: Path, ext: str) -> tuple[Path, bool]:
    """Return (asr_ready_path, should_delete_after) extracting 16kHz WAV for video containers."""
    if ext in VIDEO_EXTENSIONS:
        wav_path = extract_wav_16k_mono(input_path)
        return wav_path, True
    return input_path, False


def decode_audio_bytes_to_float32(raw_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Decode raw PCM int16 bytes into normalized float32 [-1.0, 1.0] mono audio."""
    if not raw_bytes:
        return np.array([], dtype=np.float32)
    even_len = len(raw_bytes) - (len(raw_bytes) % 2)
    if even_len == 0:
        return np.array([], dtype=np.float32)
    samples = np.frombuffer(raw_bytes[:even_len], dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def cleanup_paths(*paths: Path | None) -> None:
    for path in paths:
        if path is not None and path.exists():
            try:
                os.remove(path)
            except OSError:
                pass
