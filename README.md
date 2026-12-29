# Voice Transcription V4 (Pure-Python GPU AI/ML Platform)

Drop-in FastAPI replacement for the Spring Boot + Flask backend, covering all three migration phases:

1. **Phase 1 — 1:1 API Parity (port `8080`)**
   - `POST /api/transcription/upload` returns the exact `ApiResponse<TranscriptionData>` contract (`success`, `message`, `data: { fileName, transcriptionText, processingTimeMs }`).
   - Supports up to 500 MB uploads (`mp3`, `wav`, `m4a`, `mp4`, `mov`, `mkv`, `avi`, `webm`, `ogg`, `flac`) and extracts 16 kHz mono PCM WAV from videos via **PyAV (`av`)**.
2. **Phase 2 — Upgraded ASR & Live Streaming**
   - `POST /api/v2/transcription/upload`: returns timestamped `segments`, word-level `words`, `language`, `languageProbability`, `durationSeconds`, and supports `task=transcribe|translate`.
   - `WS /live-transcription`: Silero VAD (with RMS energy fallback) + chunked `faster-whisper` streaming over raw 16 kHz PCM binary or JSON base64 frames.
3. **Phase 3 — GPU AI/ML Layer**
   - **Batched GPU ASR**: uses `BatchedInferencePipeline` with `float16` automatically when CUDA is detected (`large-v3-turbo` on GPU server), falling back to CPU `int8` locally.
   - **Speaker Diarization**: `diarize=true` via WhisperX / `pyannote.audio` (`HF_TOKEN`).
   - **Async Job Queue + SSE**: `POST /api/v2/jobs`, `GET /api/v2/jobs/{jobId}`, `GET /api/v2/jobs/{jobId}/events` (in-process async queue locally, Redis + ARQ GPU worker in production).
   - **LLM Insights & RAG Search**: `POST /api/v2/ai/summarize`, `POST /api/v2/rag/search`, `POST /api/v2/rag/ask` (OpenAI-compatible `vLLM`/`Ollama` + Qdrant in production, with local heuristic + numpy store fallback).

## Local Run (Port 8080)

```bash
uv sync --extra dev
uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

## GPU Server Deployment (Docker + Redis + Qdrant)

```bash
cp .env.example .env
# Set HF_TOKEN in .env if enabling pyannote speaker diarization
docker compose up --build
```
