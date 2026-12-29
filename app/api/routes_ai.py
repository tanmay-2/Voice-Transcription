from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request

from app.schemas.transcription import (
    ApiResponse,
    RagAskRequest,
    RagAskResponse,
    RagMatch,
    RagSearchRequest,
    SummarizeRequest,
    TranscriptInsights,
)
from app.services.job_manager import ServiceContainer

router = APIRouter(prefix="/api/v2", tags=["ai-rag"])


@router.post("/ai/summarize", response_model=ApiResponse[TranscriptInsights])
async def summarize_transcript(request: Request, body: SummarizeRequest) -> ApiResponse[TranscriptInsights]:
    services: ServiceContainer = request.app.state.services
    insights = await services.llm.summarize(body.text, language=body.language)
    return ApiResponse[TranscriptInsights](
        success=True,
        message="Transcript summarized successfully",
        data=insights,
    )


@router.post("/rag/search", response_model=ApiResponse[list[RagMatch]])
async def search_transcripts(request: Request, body: RagSearchRequest) -> ApiResponse[list[RagMatch]]:
    services: ServiceContainer = request.app.state.services
    matches = await asyncio.to_thread(
        services.rag.search,
        body.query,
        top_k=body.topK,
        file_name=body.fileName,
    )
    return ApiResponse[list[RagMatch]](
        success=True,
        message=f"Found {len(matches)} matching transcript segments",
        data=matches,
    )


@router.post("/rag/ask", response_model=ApiResponse[RagAskResponse])
async def ask_transcripts(request: Request, body: RagAskRequest) -> ApiResponse[RagAskResponse]:
    services: ServiceContainer = request.app.state.services
    matches = await asyncio.to_thread(
        services.rag.search,
        body.question,
        top_k=body.topK,
        file_name=body.fileName,
    )
    answer, provider = await services.llm.answer_with_context(body.question, matches)
    return ApiResponse[RagAskResponse](
        success=True,
        message="Question answered from transcript knowledge base",
        data=RagAskResponse(
            question=body.question,
            answer=answer,
            provider=provider,
            sources=matches,
        ),
    )
