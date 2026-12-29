from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Voice-Transcription-V4"
    host: str = "0.0.0.0"
    port: int = 8080
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    max_upload_mb: int = 500
    temp_dir: Path = Path("./temp_audio")
    data_dir: Path = Path("./data")

    # Allowed extensions matching AudioValidationUtil.java plus common web audio formats
    allowed_extensions: tuple[str, ...] = (
        "mp3",
        "wav",
        "m4a",
        "mp4",
        "mov",
        "mkv",
        "avi",
        "webm",
        "ogg",
        "flac",
    )

    # ASR settings
    whisper_model: str = "base"
    whisper_device: Literal["auto", "cuda", "cpu"] = "auto"
    whisper_compute_type: Literal["auto", "float16", "int8", "int8_float16"] = "auto"
    whisper_batch_size: int = 16
    whisper_beam_size: int = 1
    default_task: Literal["transcribe", "translate"] = "transcribe"
    preload_model_on_startup: bool = True

    # Live streaming settings
    live_sample_rate: int = 16000
    live_min_chunk_seconds: float = 1.2
    live_max_chunk_seconds: float = 10.0
    live_silence_ms: int = 500

    # Diarization settings
    enable_diarization: bool = False
    hf_token: str | None = None

    # Job queue settings
    job_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"

    # LLM post-processing settings (OpenAI-compatible API: vLLM, Ollama, OpenAI, etc.)
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_timeout_seconds: float = 60.0

    # RAG settings
    rag_backend: Literal["local", "qdrant"] = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "transcripts"
    embedding_model: str = "BAAI/bge-m3"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
