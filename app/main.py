"""FastAPI 应用入口（健康检查 + 知识库管理 + RAG 接口）。"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, text

from app.api.routes import router as api_router
from app.config import get_settings
from app.rag.ingestion import get_qdrant_client

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(api_router)


@app.get("/api/health")
def health_check() -> dict:
    pg_ok = False
    pg_detail = ""
    try:
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        with engine.connect() as conn:
            pg_version = conn.execute(text("SELECT version();")).scalar_one()
            pg_ok = True
            pg_detail = str(pg_version).split(",")[0]
    except Exception as exc:
        pg_detail = str(exc)

    qdrant_ok = False
    qdrant_collections: list[str] = []
    qdrant_detail = ""
    try:
        client = get_qdrant_client(settings)
        qdrant_collections = [c.name for c in client.get_collections().collections]
        qdrant_ok = True
        qdrant_detail = "connected"
    except Exception as exc:
        qdrant_detail = str(exc)

    return {
        "status": "ok" if (pg_ok and qdrant_ok) else "degraded",
        "app": settings.app_name,
        "env": settings.app_env,
        "postgres": {"ok": pg_ok, "detail": pg_detail},
        "qdrant": {
            "ok": qdrant_ok,
            "url": settings.qdrant_url,
            "collections": qdrant_collections,
            "detail": qdrant_detail,
        },
        "models": {
            "llm_model": settings.llm_model,
            "llm_key_configured": bool(settings.llm_api_key),
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "rerank_provider": settings.rerank_provider,
            "rerank_model": settings.rerank_model,
        },
    }
