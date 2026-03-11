from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from autorag.ingestion.models import Chunk


@dataclass
class VectorHit:
    chunk_id: str
    score: float


@dataclass
class FaissIndex:
    index: faiss.Index
    chunk_ids: list[str]

    @staticmethod
    def build(embeddings: np.ndarray, chunks: list[Chunk]) -> "FaissIndex":
        # embeddings expected normalized; use inner product == cosine similarity
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        chunk_ids = [c.chunk_id for c in chunks]
        return FaissIndex(index=index, chunk_ids=chunk_ids)

    def search(self, query_emb: np.ndarray, k: int) -> list[VectorHit]:
        q = np.asarray(query_emb, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        scores, idx = self.index.search(q, k)
        hits: list[VectorHit] = []
        for s, i in zip(scores[0].tolist(), idx[0].tolist()):
            if i < 0:
                continue
            hits.append(VectorHit(chunk_id=self.chunk_ids[i], score=float(s)))
        return hits

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "faiss.index"))
        (index_dir / "faiss_meta.json").write_text(json.dumps({"chunk_ids": self.chunk_ids}), encoding="utf-8")

    @staticmethod
    def load(index_dir: Path) -> "FaissIndex":
        index = faiss.read_index(str(index_dir / "faiss.index"))
        meta = json.loads((index_dir / "faiss_meta.json").read_text(encoding="utf-8"))
        return FaissIndex(index=index, chunk_ids=list(meta["chunk_ids"]))

