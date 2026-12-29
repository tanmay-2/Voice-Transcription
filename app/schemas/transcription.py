from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """1:1 parity wrapper matching Java com.Voice_Transcription_V2.common.ApiResponse."""

    success: bool
    message: str
    data: T | None = None


class TranscriptionData(BaseModel):
    """1:1 parity payload matching Java TranscriptionResponse."""

    fileName: str
    transcriptionText: str
    processingTimeMs: int


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float | None = None


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)


class TranscriptInsights(BaseModel):
    summary: str
    actionItems: list[str] = Field(default_factory=list)
    keyTopics: list[str] = Field(default_factory=list)
    sentiment: str = "neutral"
    provider: str = "heuristic"


class RichTranscriptionData(TranscriptionData):
    """Extended Phase 2/3 transcription payload retaining Phase 1 fields."""

    task: Literal["transcribe", "translate"] = "transcribe"
    language: str | None = None
    languageProbability: float | None = None
    durationSeconds: float | None = None
    device: str = "cpu"
    segments: list[TranscriptSegment] = Field(default_factory=list)
    insights: TranscriptInsights | None = None
    indexedForRag: bool = False


class JobCreateResponse(BaseModel):
    jobId: str
    status: Literal["queued", "processing", "completed", "failed"]
    fileName: str


class JobStatusResponse(BaseModel):
    jobId: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: int = 0
    stage: str = "queued"
    fileName: str
    error: str | None = None
    result: RichTranscriptionData | None = None


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: str | None = None


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    topK: int = Field(default=5, ge=1, le=25)
    fileName: str | None = None


class RagMatch(BaseModel):
    docId: str
    fileName: str
    start: float
    end: float
    speaker: str | None = None
    text: str
    score: float


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    topK: int = Field(default=5, ge=1, le=25)
    fileName: str | None = None


class RagAskResponse(BaseModel):
    question: str
    answer: str
    provider: str
    sources: list[RagMatch] = Field(default_factory=list)
