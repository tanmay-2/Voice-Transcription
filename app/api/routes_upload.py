from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Query, Request, UploadFile

from app.schemas.transcription import ApiResponse, RichTranscriptionData, TranscriptionData
from app.services.job_manager import JobOptions, ServiceContainer, run_transcription_pipeline
from app.services.media import save_upload_to_temp

router = APIRouter(tags=["transcription"])


@router.post(
    "/api/transcription/upload",
    response_model=ApiResponse[TranscriptionData],
    summary="Phase 1 1:1 drop-in replacement for Spring Boot /api/transcription/upload",
)
async def upload_v1_parity(
    request: Request,
    file: UploadFile = File(...),
    task: Literal["transcribe", "translate"] | None = Query(default=None),
    language: str | None = Query(default=None),
) -> ApiResponse[TranscriptionData]:
    services: ServiceContainer = request.app.state.services
    source_path, ext = await save_upload_to_temp(file, services.settings)
    rich = await run_transcription_pipeline(
        services,
        source_path=source_path,
        original_filename=file.filename or source_path.name,
        ext=ext,
        options=JobOptions(task=task or services.settings.default_task, language=language),
    )
    return ApiResponse[TranscriptionData](
        success=True,
        message="Transcription completed successfully",
        data=TranscriptionData(
            fileName=rich.fileName,
            transcriptionText=rich.transcriptionText,
            processingTimeMs=rich.processingTimeMs,
        ),
    )


@router.post(
    "/api/v2/transcription/upload",
    response_model=ApiResponse[RichTranscriptionData],
    summary="Phase 2/3 rich transcription with segments, language detection, diarization, summary, and RAG",
)
async def upload_v2_rich(
    request: Request,
    file: UploadFile = File(...),
    task: Literal["transcribe", "translate"] = Query(default="transcribe"),
    language: str | None = Query(default=None),
    diarize: bool = Query(default=False),
    summarize: bool = Query(default=False),
    index_rag: bool = Query(default=False),
) -> ApiResponse[RichTranscriptionData]:
    services: ServiceContainer = request.app.state.services
    source_path, ext = await save_upload_to_temp(file, services.settings)
    rich = await run_transcription_pipeline(
        services,
        source_path=source_path,
        original_filename=file.filename or source_path.name,
        ext=ext,
        options=JobOptions(
            task=task,
            language=language,
            diarize=diarize,
            summarize=summarize,
            index_rag=index_rag,
        ),
    )
    return ApiResponse[RichTranscriptionData](
        success=True,
        message="Transcription completed successfully",
        data=rich,
    )
