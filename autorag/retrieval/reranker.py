from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sentence_transformers import CrossEncoder

from autorag.retrieval.hybrid_retriever import RetrievedChunk


@dataclass
class RerankedChunk:
    chunk: RetrievedChunk
    score: float


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self._model = CrossEncoder(model_name, max_length=512)

    def rerank(self, query: str, chunks: Iterable[RetrievedChunk], top_k: int) -> list[RerankedChunk]:
        chunk_list = list(chunks)
        if not chunk_list:
            return []
        pairs = [(query, c.chunk.text) for c in chunk_list]
        scores = self._model.predict(pairs)
        scored = [RerankedChunk(chunk=c, score=float(s)) for c, s in zip(chunk_list, scores)]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

