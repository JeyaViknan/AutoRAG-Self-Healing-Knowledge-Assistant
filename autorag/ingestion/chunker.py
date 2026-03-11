from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from transformers import AutoTokenizer

from autorag.ingestion.models import Chunk, Document


@dataclass(frozen=True)
class ChunkingConfig:
    min_tokens: int
    max_tokens: int
    tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2"


_PARA_SPLIT = re.compile(r"\n\s*\n+")


def _normalize_ws(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", s).strip()


def semantic_adaptive_chunk(document: Document, cfg: ChunkingConfig) -> list[Chunk]:
    """
    Adaptive semantic chunking:
    - split by paragraph boundaries
    - greedily pack paragraphs until within [min_tokens, max_tokens]
    """
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer_name, use_fast=True)
    paras = [_normalize_ws(p) for p in _PARA_SPLIT.split(document.text) if _normalize_ws(p)]
    chunks: list[Chunk] = []

    buf: list[str] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        text = "\n\n".join(buf).strip()
        chunk_id = f"{document.doc_id}:{len(chunks):04d}"
        chunks.append(
            Chunk(
                doc_id=document.doc_id,
                chunk_id=chunk_id,
                text=text,
                metadata={**document.metadata, "chunk_index": len(chunks)},
            )
        )
        buf = []
        buf_tokens = 0

    for p in paras:
        p_tokens = len(tok.encode(p, add_special_tokens=False))

        # If a single paragraph is huge, hard-split by sentence-ish boundaries.
        if p_tokens > cfg.max_tokens:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                sent_tokens = len(tok.encode(sent, add_special_tokens=False))
                if buf_tokens + sent_tokens > cfg.max_tokens and buf_tokens >= cfg.min_tokens:
                    flush()
                buf.append(sent)
                buf_tokens += sent_tokens
            if buf_tokens >= cfg.min_tokens:
                flush()
            continue

        if buf_tokens + p_tokens > cfg.max_tokens and buf_tokens >= cfg.min_tokens:
            flush()

        buf.append(p)
        buf_tokens += p_tokens

        if buf_tokens >= cfg.max_tokens:
            flush()

    flush()
    return chunks


def chunk_documents(docs: Iterable[Document], min_tokens: int, max_tokens: int, tokenizer_name: str) -> list[Chunk]:
    cfg = ChunkingConfig(min_tokens=min_tokens, max_tokens=max_tokens, tokenizer_name=tokenizer_name)
    all_chunks: list[Chunk] = []
    for d in docs:
        all_chunks.extend(semantic_adaptive_chunk(d, cfg))
    return all_chunks

