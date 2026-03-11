FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*

COPY autorag/pyproject.toml /app/pyproject.toml
COPY autorag /app/autorag

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[all]" || pip install --no-cache-dir -e .

ENV AUTORAG_INDEX_DIR=/app/indexes \
    AUTORAG_DATA_DIR=/app/data \
    AUTORAG_LOG_DIR=/app/logs

EXPOSE 8000

CMD ["uvicorn", "autorag.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

