from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_ai import router as ai_router
from app.api.routes_jobs import router as jobs_router
from app.api.routes_upload import router as upload_router
from app.api.ws_live import router as ws_router
from app.config import get_settings
from app.services.asr_engine import ASREngine
from app.services.diarization import DiarizationService
from app.services.job_manager import JobManager, ServiceContainer
from app.services.llm_postprocess import LLMPostProcessor
from app.services.rag import TranscriptRAGService
from app.services.vad import VoiceActivityDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    asr = ASREngine(settings)
    if settings.preload_model_on_startup:
        asr.load()

    services = ServiceContainer(
        settings=settings,
        asr=asr,
        diarizer=DiarizationService(settings),
        llm=LLMPostProcessor(settings),
        rag=TranscriptRAGService(settings),
    )
    job_manager = JobManager(services=services)
    await job_manager.init()

    app.state.services = services
    app.state.job_manager = job_manager
    app.state.vad = VoiceActivityDetector(sample_rate=settings.live_sample_rate)

    try:
        yield
    finally:
        await job_manager.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="4.0.0",
        description="Pure-Python GPU AI/ML Voice & Video Transcription Platform",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(upload_router)
    app.include_router(jobs_router)
    app.include_router(ai_router)
    app.include_router(ws_router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_ui() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    @app.get("/health", tags=["system"])
    async def health() -> dict:
        services: ServiceContainer = app.state.services
        vad: VoiceActivityDetector = app.state.vad
        return {
            "status": "ok",
            "app": settings.app_name,
            "whisperModel": settings.whisper_model,
            "device": services.asr.device,
            "computeType": services.asr.compute_type,
            "vadBackend": vad.backend,
            "jobBackend": "redis" if app.state.job_manager._redis is not None else "memory",
            "ragBackend": "qdrant" if services.rag._qdrant is not None else "local",
        }

    return app


app = create_app()
