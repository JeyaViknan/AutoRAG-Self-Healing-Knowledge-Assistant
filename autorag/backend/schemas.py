from __future__ import annotations

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    doc_id: str
    chunk_id: str
    score: float
    text: str
    metadata: dict = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)


class AskResponse(BaseModel):
    answer: str
    confidence: float
    retries: int
    queries_used: list[str]
    sources: list[SourceChunk]
    latency_ms: int


class HealthResponse(BaseModel):
    status: str

