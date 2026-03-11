## AutoRAG – Self-Healing Knowledge Assistant

**AutoRAG** is a production-grade, modular Retrieval-Augmented Generation (RAG) system that detects hallucinations and automatically self-heals retrieval via query reformulation and re-retrieval.

### Architecture (High-Level)

User → Query Rewriter → Hybrid Retrieval (FAISS + BM25) → Cross-Encoder Reranker → Context Builder → LLM Generator → Hallucination Detector (NLI + similarity) → Self-Healing Controller (reformulate + re-retrieve) → Answer + Confidence + Sources

### Running with Docker

- **Build & start API + Redis** (from repository root):

```bash
cd docker
docker compose up --build
```

- API will be available at `http://localhost:8000`
  - `GET /health` – health check
  - `POST /ingest` – upload a document (file form field `file`)
  - `POST /ask` – JSON `{"question": "Your question"}` → returns answer, confidence, retries, and sources.

