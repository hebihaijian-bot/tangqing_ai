"""集中式配置管理，支持云端 API 与企业私有化服务一键切换。"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "雪盾智链 OpsCopilot"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    # Infrastructure (VM Docker by default)
    database_url: str = (
        "postgresql+psycopg://opscopilot:opscopilot_dev_2026@192.168.35.100:5432/opscopilot"
    )
    qdrant_url: str = "http://192.168.35.100:6333"
    qdrant_collection: str = "ops_knowledge_base"

    # LLM Gateway (DeepSeek / OpenAI-compatible)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_timeout_seconds: int = 45

    # Embedding Gateway (Decoupled)
    embedding_provider: Literal["api", "local"] = "api"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Rerank Gateway (Cross-Encoder)
    rerank_provider: Literal["api", "none"] = "api"
    rerank_api_key: str = ""
    rerank_base_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Knowledge base path & chunking config
    kb_docs_dir_path: str = Field(default="data/kb_docs", validation_alias="KB_DOCS_DIR")
    rag_chunk_max_chars: int = 340
    rag_chunk_min_warn_chars: int = 60
    rag_chunk_max_warn_chars: int = 800

    # Governance thresholds
    rag_top_k_dense: int = 12
    rag_top_k_bm25: int = 12
    rag_top_k_final: int = 4
    rag_rewrite_threshold: float = 0.45
    rag_refusal_threshold: float = 0.30
    agent_max_steps: int = 6

    @property
    def kb_docs_dir(self) -> Path:
        raw = Path(self.kb_docs_dir_path)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw)

    @property
    def storage_dir(self) -> Path:
        path = PROJECT_ROOT / "storage"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def traces_dir(self) -> Path:
        path = self.storage_dir / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
