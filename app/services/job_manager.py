from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from app.config import Settings
from app.schemas.transcription import JobStatusResponse, RichTranscriptionData
from app.services.asr_engine import ASREngine
from app.services.diarization import DiarizationService
from app.services.llm_postprocess import LLMPostProcessor
from app.services.media import cleanup_paths, prepare_audio_for_asr
from app.services.rag import TranscriptRAGService

logger = logging.getLogger(__name__)


@dataclass
class JobOptions:
    task: Literal["transcribe", "translate"] = "transcribe"
    language: str | None = None
    diarize: bool = False
    summarize: bool = False
    index_rag: bool = False


@dataclass
class ServiceContainer:
    settings: Settings
    asr: ASREngine
    diarizer: DiarizationService
    llm: LLMPostProcessor
    rag: TranscriptRAGService


async def run_transcription_pipeline(
    services: ServiceContainer,
    *,
    source_path: Path,
    original_filename: str,
    ext: str,
    options: JobOptions,
    progress_cb: Callable[[int, str], None] | None = None,
) -> RichTranscriptionData:
    """Shared transcription pipeline used by sync upload, memory jobs, and Redis/ARQ GPU workers."""
    start_ms = time.perf_counter()
    extracted_wav: Path | None = None

    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    try:
        report(15, "extracting_audio")
        asr_path, should_delete_wav = await asyncio.to_thread(prepare_audio_for_asr, source_path, ext)
        if should_delete_wav:
            extracted_wav = asr_path

        report(35, "transcribing")
        asr_result = await asyncio.to_thread(
            services.asr.transcribe_file,
            asr_path,
            task=options.task,
            language=options.language,
            word_timestamps=True,
        )

        segments = asr_result["segments"]

        if options.diarize or services.settings.enable_diarization:
            report(65, "diarizing")
            segments = await asyncio.to_thread(
                services.diarizer.assign_speakers,
                asr_path,
                segments,
                asr_result["device"],
            )

        insights = None
        if options.summarize and asr_result["text"]:
            report(80, "summarizing")
            insights = await services.llm.summarize(asr_result["text"], language=asr_result["language"])

        indexed = False
        if options.index_rag and segments:
            report(90, "indexing_rag")
            count = await asyncio.to_thread(services.rag.index_segments, original_filename, segments)
            indexed = count > 0

        elapsed_ms = int((time.perf_counter() - start_ms) * 1000)
        report(100, "completed")
        return RichTranscriptionData(
            fileName=original_filename,
            transcriptionText=asr_result["text"],
            processingTimeMs=elapsed_ms,
            task=asr_result["task"],
            language=asr_result["language"],
            languageProbability=asr_result["language_probability"],
            durationSeconds=asr_result["duration"],
            device=asr_result["device"],
            segments=segments,
            insights=insights,
            indexedForRag=indexed,
        )
    finally:
        cleanup_paths(source_path, extracted_wav)


@dataclass
class JobManager:
    """Manages async jobs via in-process asyncio queue (dev) or Redis/ARQ (GPU production)."""

    services: ServiceContainer
    _jobs: dict[str, JobStatusResponse] = field(default_factory=dict)
    _tasks: set[asyncio.Task] = field(default_factory=set)
    _redis = None

    async def init(self) -> None:
        if self.services.settings.job_backend == "redis":
            try:
                from arq import create_pool
                from arq.connections import RedisSettings

                self._redis = await create_pool(RedisSettings.from_dsn(self.services.settings.redis_url))
                logger.info("Connected JobManager to Redis ARQ (%s)", self.services.settings.redis_url)
            except Exception as exc:
                logger.warning("Redis/ARQ unavailable (%s); using in-process async job queue", exc)
                self._redis = None

    async def close(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self._redis is not None:
            await self._redis.close()

    async def submit_job(
        self,
        *,
        source_path: Path,
        original_filename: str,
        ext: str,
        options: JobOptions,
    ) -> JobStatusResponse:
        job_id = str(uuid.uuid4())
        status_obj = JobStatusResponse(
            jobId=job_id,
            status="queued",
            progress=0,
            stage="queued",
            fileName=original_filename,
        )
        self._jobs[job_id] = status_obj

        if self._redis is not None:
            await self._save_redis_status(status_obj)
            await self._redis.enqueue_job(
                "process_transcription_job",
                job_id,
                str(source_path),
                original_filename,
                ext,
                options.__dict__,
            )
            return status_obj

        task = asyncio.create_task(
            self._run_local_job(job_id, source_path, original_filename, ext, options)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return status_obj

    async def _run_local_job(
        self,
        job_id: str,
        source_path: Path,
        original_filename: str,
        ext: str,
        options: JobOptions,
    ) -> None:
        job = self._jobs[job_id]
        job.status = "processing"

        def on_progress(pct: int, stage: str) -> None:
            job.progress = pct
            job.stage = stage

        try:
            result = await run_transcription_pipeline(
                self.services,
                source_path=source_path,
                original_filename=original_filename,
                ext=ext,
                options=options,
                progress_cb=on_progress,
            )
            job.status = "completed"
            job.progress = 100
            job.stage = "completed"
            job.result = result
        except Exception as exc:
            logger.exception("Async job %s failed", job_id)
            job.status = "failed"
            job.stage = "failed"
            job.error = str(exc)

    async def _save_redis_status(self, status_obj: JobStatusResponse) -> None:
        if self._redis is not None:
            await self._redis.set(f"job:{status_obj.jobId}", status_obj.model_dump_json(), ex=86400)

    async def get_job(self, job_id: str) -> JobStatusResponse | None:
        if self._redis is not None:
            raw = await self._redis.get(f"job:{job_id}")
            if raw:
                return JobStatusResponse.model_validate(json.loads(raw))
        return self._jobs.get(job_id)
