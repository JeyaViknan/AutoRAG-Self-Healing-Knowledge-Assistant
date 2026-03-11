from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from autorag.retrieval.reranker import RerankedChunk


@dataclass
class ContextBuilder:
    max_tokens: int
    tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    def __post_init__(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, use_fast=True)

    def build(self, ranked_chunks: Iterable[RerankedChunk], top_k: int) -> tuple[str, List[RerankedChunk]]:
        """
        Select top-k while respecting max token budget.
        """
        selected: List[RerankedChunk] = []
        buf: list[str] = []
        total_tokens = 0
        for rc in ranked_chunks:
            if len(selected) >= top_k:
                break
            t = rc.chunk.chunk.text
            n_tok = len(self._tokenizer.encode(t, add_special_tokens=False))
            if total_tokens + n_tok > self.max_tokens and selected:
                break
            selected.append(rc)
            buf.append(t)
            total_tokens += n_tok
        context = "\n\n---\n\n".join(buf)
        return context, selected

