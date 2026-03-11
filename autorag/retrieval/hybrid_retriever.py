from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from autorag.ingestion.models import Chunk
from autorag.retrieval.bm25_retriever import BM25Hit, BM25Index
from autorag.retrieval.vector_store import FaissIndex, VectorHit


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    source: str  # "bm25" | "vector" | "hybrid"


def _load_chunks(index_dir: Path) -> dict[str, Chunk]:
    chunks_path = index_dir / "chunks.jsonl"
    if not chunks_path.exists():
        return {}
    out: dict[str, Chunk] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        c = Chunk(doc_id=r["doc_id"], chunk_id=r["chunk_id"], text=r["text"], metadata=r.get("metadata") or {})
        out[c.chunk_id] = c
    return out


class HybridRetriever:
    def __init__(self, *, chunk_map: dict[str, Chunk], bm25: BM25Index, faiss_index: FaissIndex, embedder: SentenceTransformer):
        self._chunk_map = chunk_map
        self._bm25 = bm25
        self._faiss = faiss_index
        self._embedder = embedder

    @staticmethod
    def from_index_dir(index_dir: Path, embedding_model_name: str, bm25_k: int, vector_k: int) -> "HybridRetriever":
        chunk_map = _load_chunks(index_dir)
        bm25 = BM25Index.load(index_dir)
        faiss_index = FaissIndex.load(index_dir)
        embedder = SentenceTransformer(embedding_model_name)
        retriever = HybridRetriever(chunk_map=chunk_map, bm25=bm25, faiss_index=faiss_index, embedder=embedder)
        retriever._bm25_k = bm25_k
        retriever._vector_k = vector_k
        return retriever

    def retrieve(self, query: str, *, bm25_k: int | None = None, vector_k: int | None = None) -> list[RetrievedChunk]:
        bm25_k = bm25_k or getattr(self, "_bm25_k", 30)
        vector_k = vector_k or getattr(self, "_vector_k", 30)

        bm25_hits: list[BM25Hit] = self._bm25.search(query, k=bm25_k)
        q_emb = self._embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0]
        vector_hits: list[VectorHit] = self._faiss.search(np.asarray(q_emb, dtype=np.float32), k=vector_k)

        # Merge by chunk_id, prefer max normalized score across channels.
        merged: dict[str, dict] = {}
        if bm25_hits:
            bm25_scores = np.asarray([h.score for h in bm25_hits], dtype=np.float32)
            bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-6)
            for h, ns in zip(bm25_hits, bm25_norm.tolist()):
                merged[h.chunk_id] = {"score": float(ns), "source": "bm25"}

        if vector_hits:
            v_scores = np.asarray([h.score for h in vector_hits], dtype=np.float32)
            v_norm = (v_scores - v_scores.min()) / (v_scores.max() - v_scores.min() + 1e-6)
            for h, ns in zip(vector_hits, v_norm.tolist()):
                cur = merged.get(h.chunk_id)
                if cur is None or ns > cur["score"]:
                    merged[h.chunk_id] = {"score": float(ns), "source": "vector" if cur is None else "hybrid"}
                else:
                    cur["source"] = "hybrid"

        results: list[RetrievedChunk] = []
        for cid, v in merged.items():
            c = self._chunk_map.get(cid)
            if not c:
                continue
            results.append(RetrievedChunk(chunk=c, score=float(v["score"]), source=str(v["source"])))
        results.sort(key=lambda r: r.score, reverse=True)
        return results

