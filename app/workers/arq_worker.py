from __future__ import annotations

from pathlib import Path

from arq.connections import RedisSettings

from app.config import get_settings
from app.schemas.transcription import JobStatusResponse
from app.services.asr_engine import ASREngine
from app.services.diarization import DiarizationService
from app.services.job_manager import JobOptions, ServiceContainer, run_transcription_pipeline
from app.services.llm_postprocess import LLMPostProcessor
from app.services.rag import TranscriptRAGService


async def startup(ctx: dict) -> None:
    """Load GPU models once inside the dedicated ARQ GPU worker process."""
    settings = get_settings()
    asr = ASREngine(settings)
    asr.load()
    ctx["services"] = ServiceContainer(
        settings=settings,
        asr=asr,
        diarizer=DiarizationService(settings),
        llm=LLMPostProcessor(settings),
        rag=TranscriptRAGService(settings),
    )


async def process_transcription_job(
    ctx: dict,
    job_id: str,
    source_path_str: str,
    original_filename: str,
    ext: str,
    options_dict: dict,
) -> str:
    """Execute transcription + diarization + LLM + RAG on the GPU worker and update Redis status."""
    services: ServiceContainer = ctx["services"]
    redis = ctx["redis"]
    options = JobOptions(**options_dict)
    status_obj = JobStatusResponse(
        jobId=job_id,
        status="processing",
        progress=5,
        stage="starting",
        fileName=original_filename,
    )

    async def publish() -> None:
        await redis.set(f"job:{job_id}", status_obj.model_dump_json(), ex=86400)

    await publish()

    def on_progress(pct: int, stage: str) -> None:
        status_obj.progress = pct
        status_obj.stage = stage

    try:
        result = await run_transcription_pipeline(
            services,
            source_path=Path(source_path_str),
            original_filename=original_filename,
            ext=ext,
            options=options,
            progress_cb=on_progress,
        )
        status_obj.status = "completed"
        status_obj.progress = 100
        status_obj.stage = "completed"
        status_obj.result = result
        await publish()
        return "completed"
    except Exception as exc:
        status_obj.status = "failed"
        status_obj.stage = "failed"
        status_obj.error = str(exc)
        await publish()
        raise


class WorkerSettings:
    functions = [process_transcription_job]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 2
