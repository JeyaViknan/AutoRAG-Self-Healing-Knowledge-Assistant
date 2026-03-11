from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from autorag.ingestion.models import Chunk


_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.group(0).lower() for t in _TOKEN.finditer(text)]


@dataclass
class BM25Hit:
    chunk_id: str
    score: float


@dataclass
class BM25Index:
    bm25: BM25Okapi
    chunk_ids: list[str]

    @staticmethod
    def build(chunks: list[Chunk]) -> "BM25Index":
        corpus_tokens = [_tokenize(c.text) for c in chunks]
        bm25 = BM25Okapi(corpus_tokens)
        chunk_ids = [c.chunk_id for c in chunks]
        return BM25Index(bm25=bm25, chunk_ids=chunk_ids)

    def search(self, query: str, k: int) -> list[BM25Hit]:
        q = _tokenize(query)
        scores = self.bm25.get_scores(q)
        # top-k indices
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [BM25Hit(chunk_id=self.chunk_ids[i], score=float(scores[i])) for i in best if scores[i] > 0]

    def save(self, index_dir: Path) -> None:
        # rank_bm25 isn't easily serializable; persist tokenized corpus to rebuild quickly.
        index_dir.mkdir(parents=True, exist_ok=True)
        meta = {"chunk_ids": self.chunk_ids, "corpus_tokens": self.bm25.corpus}
        (index_dir / "bm25.json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def load(index_dir: Path) -> "BM25Index":
        meta = json.loads((index_dir / "bm25.json").read_text(encoding="utf-8"))
        bm25 = BM25Okapi(meta["corpus_tokens"])
        return BM25Index(bm25=bm25, chunk_ids=list(meta["chunk_ids"]))

