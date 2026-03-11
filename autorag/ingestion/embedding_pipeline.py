from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from autorag.ingestion.chunker import chunk_documents
from autorag.ingestion.models import Chunk, Document
from autorag.retrieval.bm25_retriever import BM25Index
from autorag.retrieval.vector_store import FaissIndex


def _write_chunks(index_dir: Path, chunks: list[Chunk]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for c in chunks:
        out.append(
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "text": c.text,
                "metadata": c.metadata,
            }
        )
    (index_dir / "chunks.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")


def build_or_update_indexes(
    *,
    docs: list[Document],
    data_dir: Path,
    index_dir: Path,
    embedding_model_name: str,
    chunk_min_tokens: int,
    chunk_max_tokens: int,
) -> None:
    """
    Production note: this is a simple "rebuild" approach. In real systems you'd do incremental updates.
    """
    index_dir.mkdir(parents=True, exist_ok=True)

    # Load any previously ingested documents from disk? For now, we index only the uploaded docs.
    chunks = chunk_documents(docs, min_tokens=chunk_min_tokens, max_tokens=chunk_max_tokens, tokenizer_name=embedding_model_name)
    _write_chunks(index_dir, chunks)

    # BM25
    bm25 = BM25Index.build(chunks)
    bm25.save(index_dir)

    # Embeddings + FAISS
    model = SentenceTransformer(embedding_model_name)
    texts = [c.text for c in chunks]
    embs = model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    embs = np.asarray(embs, dtype=np.float32)

    faiss_index = FaissIndex.build(embs, chunks)
    faiss_index.save(index_dir)

