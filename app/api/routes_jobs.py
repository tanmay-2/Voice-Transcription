from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from app.schemas.transcription import ApiResponse, JobCreateResponse, JobStatusResponse
from app.services.job_manager import JobManager, JobOptions
from app.services.media import save_upload_to_temp

router = APIRouter(prefix="/api/v2/jobs", tags=["jobs"])


@router.post("", response_model=ApiResponse[JobCreateResponse], status_code=status.HTTP_202_ACCEPTED)
async def create_transcription_job(
    request: Request,
    file: UploadFile = File(...),
    task: Literal["transcribe", "translate"] = Query(default="transcribe"),
    language: str | None = Query(default=None),
    diarize: bool = Query(default=False),
    summarize: bool = Query(default=False),
    index_rag: bool = Query(default=False),
) -> ApiResponse[JobCreateResponse]:
    job_manager: JobManager = request.app.state.job_manager
    source_path, ext = await save_upload_to_temp(file, job_manager.services.settings)
    job = await job_manager.submit_job(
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
    return ApiResponse[JobCreateResponse](
        success=True,
        message="Transcription job queued",
        data=JobCreateResponse(jobId=job.jobId, status=job.status, fileName=job.fileName),
    )


@router.get("/{job_id}", response_model=ApiResponse[JobStatusResponse])
async def get_job_status(request: Request, job_id: str) -> ApiResponse[JobStatusResponse]:
    job_manager: JobManager = request.app.state.job_manager
    job = await job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")
    return ApiResponse[JobStatusResponse](success=True, message="Job status retrieved", data=job)


@router.get("/{job_id}/events")
async def stream_job_events(request: Request, job_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) progress stream for a queued transcription job."""
    job_manager: JobManager = request.app.state.job_manager
    initial = await job_manager.get_job(job_id)
    if initial is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")

    async def event_generator():
        last_payload = ""
        while True:
            if await request.is_disconnected():
                break
            job = await job_manager.get_job(job_id)
            if job is None:
                break
            payload = job.model_dump_json()
            if payload != last_payload:
                last_payload = payload
                yield f"data: {payload}\n\n"
            if job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
