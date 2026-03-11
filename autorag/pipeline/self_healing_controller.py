from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from autorag.backend.schemas import SourceChunk
from autorag.pipeline.context_builder import ContextBuilder
from autorag.pipeline.generator import AnswerGenerator
from autorag.pipeline.hallucination_detector import HallucinationDetector
from autorag.pipeline.query_rewriter import QueryRewriter
from autorag.retrieval.hybrid_retriever import HybridRetriever
from autorag.retrieval.reranker import CrossEncoderReranker


@dataclass
class SelfHealingRagController:
    retriever: HybridRetriever
    index_dir: Path
    top_k: int
    rerank_k: int
    min_confidence: float
    max_retries: int

    def __post_init__(self) -> None:
        self._query_rewriter = QueryRewriter()
        self._reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._context_builder = ContextBuilder(max_tokens=2500)
        self._generator = AnswerGenerator()
        self._hallucination = HallucinationDetector()

    def run(self, question: str) -> Dict:
        queries_used: List[str] = []
        best_answer: str = ""
        best_conf: float = 0.0
        best_sources: List[SourceChunk] = []

        initial_queries = [question]
        initial_queries.extend(self._query_rewriter.rewrite(question))

        def _try_once(qs: List[str]) -> tuple[str, float, List[SourceChunk]]:
            nonlocal queries_used
            queries_used.extend(qs)
            # Simple strategy: use the first rewritten query for retrieval; could loop over all.
            q = qs[0]
            retrieved = self.retriever.retrieve(q)
            reranked = self._reranker.rerank(q, retrieved, top_k=self.rerank_k)
            context, selected = self._context_builder.build(reranked, top_k=self.top_k)
            answer = self._generator.generate(question, context)
            conf, _details = self._hallucination.score(answer, selected)

            sources: List[SourceChunk] = []
            for rc in selected:
                c = rc.chunk.chunk
                sources.append(
                    SourceChunk(
                        doc_id=c.doc_id,
                        chunk_id=c.chunk_id,
                        score=float(rc.score),
                        text=c.text,
                        metadata=c.metadata,
                    )
                )
            return answer, conf, sources

        # First pass
        answer, conf, sources = _try_once(initial_queries)
        best_answer, best_conf, best_sources = answer, conf, sources

        retries = 0
        while conf < self.min_confidence and retries < self.max_retries:
            retries += 1
            reformulated_queries = self._query_rewriter.rewrite(question + f" (attempt {retries+1})")
            if not reformulated_queries:
                break
            answer, conf, sources = _try_once(reformulated_queries)
            if conf > best_conf:
                best_answer, best_conf, best_sources = answer, conf, sources

        return {
            "answer": best_answer,
            "confidence": float(best_conf),
            "retries": retries,
            "queries_used": queries_used,
            "sources": best_sources,
        }

