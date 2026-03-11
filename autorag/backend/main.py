from __future__ import annotations

import time
from pathlib import Path

import orjson
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import ORJSONResponse

from autorag.backend.config import settings
from autorag.backend.schemas import AskRequest, AskResponse, HealthResponse
from autorag.ingestion.document_loader import load_documents_from_upload
from autorag.ingestion.embedding_pipeline import build_or_update_indexes
from autorag.pipeline.self_healing_controller import SelfHealingRagController
from autorag.retrieval.hybrid_retriever import HybridRetriever


def _ensure_dirs() -> None:
    for d in (settings.data_dir, settings.index_dir, settings.log_dir):
        Path(d).mkdir(parents=True, exist_ok=True)


_ensure_dirs()

app = FastAPI(title="AutoRAG - Self-Healing Knowledge Assistant", default_response_class=ORJSONResponse)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:
    docs = await load_documents_from_upload(file, settings.data_dir)
    build_or_update_indexes(
        docs=docs,
        data_dir=settings.data_dir,
        index_dir=settings.index_dir,
        embedding_model_name=settings.embedding_model,
        chunk_min_tokens=settings.chunk_min_tokens,
        chunk_max_tokens=settings.chunk_max_tokens,
    )
    return {"ingested_documents": len(docs)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    t0 = time.time()
    retriever = HybridRetriever.from_index_dir(settings.index_dir, settings.embedding_model, settings.bm25_k, settings.vector_k)
    controller = SelfHealingRagController(
        retriever=retriever,
        index_dir=settings.index_dir,
        top_k=settings.top_k,
        rerank_k=settings.rerank_k,
        min_confidence=settings.min_confidence,
        max_retries=settings.max_retries,
    )
    result = controller.run(req.question)
    latency_ms = int((time.time() - t0) * 1000)
    return AskResponse(**result, latency_ms=latency_ms)


@app.get("/")
def root() -> ORJSONResponse:
    return ORJSONResponse(
        content=orjson.loads(
            orjson.dumps(
                {
                    "service": "autorag",
                    "endpoints": ["/health", "/ingest", "/ask"],
                }
            )
        )
    )

