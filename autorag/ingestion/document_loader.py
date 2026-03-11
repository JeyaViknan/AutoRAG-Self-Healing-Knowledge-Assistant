from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import UploadFile
from pypdf import PdfReader

from autorag.ingestion.models import Document


def _stable_id(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n\n".join(pages).strip()


async def load_documents_from_upload(file: UploadFile, data_dir: Path) -> list[Document]:
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    suffix = Path(file.filename or "upload").suffix.lower()
    safe_name = (file.filename or "upload").replace("/", "_")
    out_path = data_dir / safe_name
    out_path.write_bytes(raw)

    if suffix == ".pdf":
        text = _read_pdf(out_path)
    else:
        text = raw.decode("utf-8", errors="ignore")

    doc_id = _stable_id(safe_name, str(len(raw)))
    return [
        Document(
            doc_id=doc_id,
            text=text,
            metadata={"filename": safe_name, "path": str(out_path), "content_type": file.content_type or "unknown"},
        )
    ]

