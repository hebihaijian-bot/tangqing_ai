"""统一模型网关：解耦 DeepSeek 推理与独立 Embedding / Rerank。

设计亮点：
1. 推理走标准 OpenAI 兼容协议（默认 DeepSeek 官方 API），私有化交付仅需改 .env 的 BASE_URL。
2. Embedding 支持双模式：
   - api   : 硅基流动 / 阿里百炼 / Xinference（零本地内存占用，推荐）
   - local : FastEmbed ONNX 轻量本地模型（无需 PyTorch，约 250MB 内存）
3. Rerank 支持标准 /rerank HTTP 接口，并自带降级保护。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Optional

import httpx
from openai import OpenAI

from app.config import Settings, get_settings


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ModelGateway:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._llm_client: Optional[OpenAI] = None
        self._embed_client: Optional[OpenAI] = None
        self._local_embedder: Any = None

    @property
    def llm_client(self) -> OpenAI:
        if self._llm_client is None:
            if not self.settings.llm_api_key:
                raise RuntimeError("未配置 LLM_API_KEY，请在 .env 中填入有效 API Key。")
            self._llm_client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
            )
        return self._llm_client

    @property
    def embed_client(self) -> OpenAI:
        if self._embed_client is None:
            api_key = self.settings.embedding_api_key or self.settings.llm_api_key
            if not api_key:
                raise RuntimeError(
                    "未配置 EMBEDDING_API_KEY，请在 .env 中填入硅基流动等向量服务 Key，"
                    "或将 EMBEDDING_PROVIDER 切换为 local。"
                )
            self._embed_client = OpenAI(
                api_key=api_key,
                base_url=self.settings.embedding_base_url,
                timeout=self.settings.llm_timeout_seconds,
            )
        return self._embed_client

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": (
                self.settings.llm_temperature if temperature is None else temperature
            ),
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self.llm_client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            content=text,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        stream = self.llm_client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=(
                self.settings.llm_temperature if temperature is None else temperature
            ),
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self.settings.embedding_provider == "local":
            if self._local_embedder is None:
                try:
                    from fastembed import TextEmbedding
                except ImportError as exc:
                    raise RuntimeError(
                        "EMBEDDING_PROVIDER=local 需要安装 fastembed：pip install fastembed"
                    ) from exc
                self._local_embedder = TextEmbedding(
                    model_name=self.settings.embedding_model or "BAAI/bge-small-zh-v1.5"
                )
            return [vec.tolist() for vec in self._local_embedder.embed(texts)]

        # API mode (batches of 32 for stability)
        vectors: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.embed_client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            vectors.extend([item.embedding for item in resp.data])
        return vectors

    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[tuple[int, float]]:
        """返回 [(原始索引, 相关性得分)] 列表，按得分降序排列。"""
        if not documents:
            return []

        if self.settings.rerank_provider == "none":
            return [(idx, round(1.0 / (idx + 1), 4)) for idx in range(min(top_n, len(documents)))]

        api_key = self.settings.rerank_api_key or self.settings.embedding_api_key
        if not api_key:
            # 无 Rerank Key 时优雅降级为原序
            return [(idx, round(1.0 / (idx + 1), 4)) for idx in range(min(top_n, len(documents)))]

        payload = {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            resp = client.post(self.settings.rerank_base_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        results = data.get("results", [])
        ranked: list[tuple[int, float]] = []
        for item in results:
            ranked.append((int(item["index"]), float(item["relevance_score"])))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


_gateway: Optional[ModelGateway] = None


def get_model_gateway() -> ModelGateway:
    global _gateway
    if _gateway is None:
        _gateway = ModelGateway()
    return _gateway
