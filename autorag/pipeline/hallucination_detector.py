from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from autorag.backend.config import settings
from autorag.retrieval.reranker import RerankedChunk


@dataclass
class HallucinationDetector:
    def __post_init__(self) -> None:
        self._nli_tokenizer = AutoTokenizer.from_pretrained(settings.nli_model)
        self._nli_model = AutoModelForSequenceClassification.from_pretrained(settings.nli_model)
        self._embedder = SentenceTransformer(settings.embedding_model)

    def score(self, answer: str, supporting_chunks: Iterable[RerankedChunk]) -> Tuple[float, dict]:
        texts = [c.chunk.chunk.text for c in supporting_chunks]
        if not texts:
            return 0.0, {"reason": "no_supporting_context"}

        # Similarity-based score
        ans_emb = self._embedder.encode([answer], convert_to_numpy=True, normalize_embeddings=True)[0]
        ctx_embs = self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        sims = (ctx_embs @ ans_emb).tolist()
        sim_score = max(sims)

        # NLI-based score: check if context entails answer (rough heuristic).
        from torch.nn.functional import softmax
        import torch

        pairs = [(t, answer) for t in texts]
        batch = self._nli_tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self._nli_model(**batch).logits
            probs = softmax(logits, dim=-1)
        # Many NLI heads: [contradiction, neutral, entailment]
        entail_scores = probs[:, -1].cpu().numpy()
        nli_score = float(entail_scores.max())

        # Combine
        confidence = float(0.5 * sim_score + 0.5 * nli_score)
        details = {"similarity": float(sim_score), "nli": float(nli_score)}
        return confidence, details

