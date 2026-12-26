"""知识库管理与 RAG 检索问答接口（Phase 2）。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.rag.ingestion import KBIngestionPipeline
from app.rag.service import RAGService
from app.schemas import AccessLevel, PRESET_USERS, UserRole

router = APIRouter(prefix="/api", tags=["kb-and-rag"])


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    role: UserRole = Field(default=UserRole.STORE_MANAGER)
    include_history_versions: bool = Field(default=False)
    mode: Literal["hybrid", "baseline"] = Field(default="hybrid")
    enable_rewrite: bool = Field(default=True)


@router.get("/kb/documents")
def list_kb_documents() -> dict:
    pipeline = KBIngestionPipeline()
    docs = pipeline.list_documents()
    return {"total": len(docs), "documents": docs}


@router.post("/kb/rebuild")
def rebuild_knowledge_base() -> dict:
    pipeline = KBIngestionPipeline()
    summary = pipeline.ingest_directory(recreate=True)
    return {
        "status": "ok",
        "files_ingested": len(summary),
        "total_chunks": sum(item["chunks"] for item in summary),
        "details": summary,
    }


@router.post("/kb/upload")
async def upload_kb_document(
    file: UploadFile = File(...),
    doc_id: Optional[str] = Form(default=None),
    title: Optional[str] = Form(default=None),
    version: str = Form(default="2026.v3"),
    effective_date: str = Form(default="2026-12-26"),
    access_level: AccessLevel = Form(default=AccessLevel.L1_PUBLIC),
    is_latest: bool = Form(default=True),
) -> dict:
    """上传新文档或同 doc_id 新版本（自动将旧版本标为 is_latest=false）。"""
    if not file.filename or not file.filename.lower().endswith((".md", ".pdf")):
        raise HTTPException(status_code=400, detail="仅支持上传 .md 或 .pdf 格式文档。")

    suffix = Path(file.filename).suffix.lower()
    raw_bytes = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        pipeline = KBIngestionPipeline()
        result = pipeline.ingest_file(
            tmp_path,
            override_meta={
                "doc_id": doc_id,
                "title": title or Path(file.filename).stem,
                "version": version,
                "effective_date": effective_date,
                "access_level": access_level.value,
                "is_latest": is_latest,
            },
        )
        result["file"] = file.filename
        return {"status": "ok", "result": result}
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@router.post("/rag/query")
def rag_query(req: RAGQueryRequest) -> dict:
    user = PRESET_USERS[req.role]
    svc = RAGService()
    res = svc.answer(
        query=req.query,
        user=user,
        include_history_versions=req.include_history_versions,
        mode=req.mode,
        enable_rewrite=req.enable_rewrite,
    )
    return {
        "user": user.model_dump(),
        "answer": res.answer,
        "refused": res.refused,
        "effective_query": res.retrieval.effective_query,
        "rewritten": res.retrieval.rewritten,
        "top_score": res.retrieval.top_score,
        "citations": res.citations,
        "total_tokens": res.total_tokens,
        "traces": [t.model_dump() for t in res.retrieval.traces],
    }
