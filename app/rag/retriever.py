"""企业级混合检索引擎：RBAC & 版本硬过滤 + Dense/BM25 RRF 融合 + Cross-Encoder Rerank。

同时支持 mode="baseline"（纯向量 Top-K，无 BM25 / 无 Rerank）与 mode="hybrid"（完整生产模式），
便于 Phase 4 离线评测一键产出量化优化对比数据。
"""

from __future__ import annotations

import json
from typing import Literal, Optional

from qdrant_client.http import models as qmodels
from rank_bm25 import BM25Okapi

from app.config import Settings, get_settings
from app.providers.model_gateway import ModelGateway, get_model_gateway
from app.rag.ingestion import get_qdrant_client, tokenize_zh_en
from app.schemas import RetrievedChunk, UserContext


class HybridRetriever:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        gateway: Optional[ModelGateway] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or get_model_gateway()
        self.qdrant = get_qdrant_client(self.settings)
        self.bm25_path = self.settings.storage_dir / "bm25_index.json"

    def _build_qdrant_filter(
        self,
        user: UserContext,
        include_history_versions: bool = False,
    ) -> qmodels.Filter:
        """检索前元数据硬过滤（Pre-filtering）：物理隔离无权访问与过期归档文档。"""
        must: list[qmodels.Condition] = [
            qmodels.FieldCondition(
                key="access_level",
                match=qmodels.MatchAny(any=user.allowed_access_levels),
            )
        ]
        if not include_history_versions:
            must.append(
                qmodels.FieldCondition(
                    key="is_latest",
                    match=qmodels.MatchValue(value=True),
                )
            )
        return qmodels.Filter(must=must)

    def _dense_search(
        self,
        query: str,
        user: UserContext,
        top_k: int,
        include_history_versions: bool = False,
    ) -> list[RetrievedChunk]:
        if not self.qdrant.collection_exists(self.settings.qdrant_collection):
            return []

        query_vec = self.gateway.embed_texts([query])[0]
        flt = self._build_qdrant_filter(user, include_history_versions)

        resp = self.qdrant.query_points(
            collection_name=self.settings.qdrant_collection,
            query=query_vec,
            query_filter=flt,
            limit=top_k,
            with_payload=True,
        )

        chunks: list[RetrievedChunk] = []
        for hit in resp.points:
            p = hit.payload or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(p.get("chunk_id", hit.id)),
                    doc_id=str(p.get("doc_id", "")),
                    doc_title=str(p.get("doc_title", "")),
                    section=str(p.get("section", "")),
                    version=str(p.get("version", "")),
                    access_level=str(p.get("access_level", "")),
                    is_latest=bool(p.get("is_latest", True)),
                    content=str(p.get("content", "")),
                    parent_content=str(p.get("parent_content", p.get("content", ""))),
                    dense_score=round(float(hit.score), 4),
                )
            )
        return chunks

    def _bm25_search(
        self,
        query: str,
        user: UserContext,
        top_k: int,
        include_history_versions: bool = False,
    ) -> list[RetrievedChunk]:
        if not self.bm25_path.exists():
            return []

        all_records = json.loads(self.bm25_path.read_text(encoding="utf-8"))
        allowed = set(user.allowed_access_levels)

        # 严格执行与 Qdrant 完全一致的 RBAC & 版本前置过滤
        filtered = [
            rec
            for rec in all_records
            if rec["access_level"] in allowed
            and (include_history_versions or rec.get("is_latest", True))
        ]
        if not filtered:
            return []

        corpus_tokens = [rec["tokens"] for rec in filtered]
        query_tokens = tokenize_zh_en(query)
        if not query_tokens:
            return []

        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(filtered)), key=lambda i: scores[i], reverse=True
        )
        chunks: list[RetrievedChunk] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score <= 0:
                continue
            rec = filtered[idx]
            chunks.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    doc_id=rec["doc_id"],
                    doc_title=rec["doc_title"],
                    section=rec["section"],
                    version=rec["version"],
                    access_level=rec["access_level"],
                    is_latest=bool(rec.get("is_latest", True)),
                    content=rec["content"],
                    parent_content=rec.get("parent_content", rec["content"]),
                    bm25_score=round(score, 4),
                )
            )
        return chunks

    @staticmethod
    def _rrf_fuse(
        dense_hits: list[RetrievedChunk],
        bm25_hits: list[RetrievedChunk],
        k: int = 60,
        limit: int = 15,
    ) -> list[RetrievedChunk]:
        """Reciprocal Rank Fusion（RRF）融合稠密向量与 BM25 稀疏检索结果。"""
        merged: dict[str, RetrievedChunk] = {}
        rrf_scores: dict[str, float] = {}

        for rank, ch in enumerate(dense_hits, start=1):
            merged[ch.chunk_id] = ch
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (k + rank)

        for rank, ch in enumerate(bm25_hits, start=1):
            if ch.chunk_id in merged:
                merged[ch.chunk_id].bm25_score = ch.bm25_score
            else:
                merged[ch.chunk_id] = ch
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (k + rank)

        ordered_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        fused: list[RetrievedChunk] = []
        for cid in ordered_ids[:limit]:
            item = merged[cid]
            item.rrf_score = round(rrf_scores[cid], 5)
            fused.append(item)
        return fused

    def search(
        self,
        query: str,
        user: UserContext,
        include_history_versions: bool = False,
        mode: Literal["hybrid", "baseline"] = "hybrid",
        top_k_final: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        final_k = top_k_final or self.settings.rag_top_k_final

        if mode == "baseline":
            # Baseline 对照组：纯向量检索，无 BM25，无 Rerank
            return self._dense_search(
                query=query,
                user=user,
                top_k=final_k,
                include_history_versions=include_history_versions,
            )

        dense_hits = self._dense_search(
            query=query,
            user=user,
            top_k=self.settings.rag_top_k_dense,
            include_history_versions=include_history_versions,
        )
        bm25_hits = self._bm25_search(
            query=query,
            user=user,
            top_k=self.settings.rag_top_k_bm25,
            include_history_versions=include_history_versions,
        )

        fused = self._rrf_fuse(dense_hits, bm25_hits, limit=max(12, final_k * 3))
        if not fused:
            return []

        # Cross-Encoder Rerank 精排
        doc_texts = [c.content for c in fused]
        ranked_pairs = self.gateway.rerank(query=query, documents=doc_texts, top_n=final_k)
        final_chunks: list[RetrievedChunk] = []
        for orig_idx, r_score in ranked_pairs:
            ch = fused[orig_idx]
            ch.rerank_score = round(float(r_score), 4)
            final_chunks.append(ch)
        return final_chunks
